"""Long-only daily backtester for a few classic rule sets.

A signal decided at today's close is traded at that close and earns from tomorrow on
(position shifted by one bar), so no strategy can see the future. Fees are charged on
every entry and exit.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from agent.analysis import indicators

STRATEGIES = {
    "sma_cross": {"label": "Moving-average cross", "params": {"fast": 50, "slow": 200},
                  "help": "In the market while the fast average is above the slow one."},
    "rsi_reversion": {"label": "RSI mean reversion", "params": {"low": 30, "high": 70},
                      "help": "Buy when RSI drops below low, sell when it rises above high."},
    "macd": {"label": "MACD trend", "params": {},
             "help": "In the market while MACD is above its signal line."},
    "breakout": {"label": "Channel breakout", "params": {"entry": 20, "exit": 10},
                 "help": "Buy a close above the prior N-day high, sell a close below the prior M-day low."},
}


def check_params(strategy: str, p: dict) -> None:
    """Raise ValueError on parameters a strategy can't run with."""
    for k, v in p.items():
        if k not in STRATEGIES[strategy]["params"]:
            raise ValueError(f"unknown parameter {k!r}")
        if not math.isfinite(v) or not 1 <= v <= 1000:
            raise ValueError(f"{k} must be between 1 and 1000")
    if strategy == "sma_cross" and p["fast"] >= p["slow"]:
        raise ValueError("fast must be smaller than slow")
    if strategy == "rsi_reversion" and not p["low"] < p["high"] < 100:
        raise ValueError("RSI levels need low < high < 100")


def positions(df: pd.DataFrame, strategy: str, p: dict) -> pd.Series:
    """1 = long, 0 = flat, decided at each bar's close."""
    c = df["Close"]
    if strategy == "sma_cross":
        fast, slow = c.rolling(int(p["fast"])).mean(), c.rolling(int(p["slow"])).mean()
        return (fast > slow).astype(int)
    if strategy == "macd":
        hist = indicators.add(df)["macd_hist"]
        return (hist > 0).astype(int)
    if strategy == "rsi_reversion":
        r = indicators.rsi(c)
        enter, leave = r < float(p["low"]), r > float(p["high"])
    elif strategy == "breakout":
        enter = c > df["High"].rolling(int(p["entry"])).max().shift()
        leave = c < df["Low"].rolling(int(p["exit"])).min().shift()
    else:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {', '.join(STRATEGIES)}")
    # stateful: hold from an entry signal until an exit signal
    state = pd.Series(np.where(enter, 1.0, np.where(leave, 0.0, np.nan)), index=c.index)
    return state.ffill().fillna(0).astype(int)


def run(df: pd.DataFrame, strategy: str, params: dict | None = None, fee_bps: float = 10,
        periods_per_year: int = 252) -> dict:
    p = {**STRATEGIES[strategy]["params"], **(params or {})} if strategy in STRATEGIES else {}
    if strategy in STRATEGIES:
        check_params(strategy, p)
    pos = positions(df, strategy, p)
    ret = df["Close"].pct_change().fillna(0)
    held = pos.shift().fillna(0)                      # trade at close, earn from the next bar
    trades = pos.diff().abs().fillna(pos.iloc[0])     # 1 on each entry / exit
    strat = held * ret - trades * fee_bps / 10_000
    equity = (1 + strat).cumprod()
    bh = (1 + ret).cumprod()

    years = max(len(df) / periods_per_year, 1e-9)
    total = equity.iloc[-1] - 1
    dd = (equity / equity.cummax() - 1).min()
    sd = strat.std()
    sharpe = strat.mean() / sd * math.sqrt(periods_per_year) if sd > 0 else 0.0

    # round trips: entry bar -> exit bar, return compounded over the held bars
    # (measured from the equity just before entry, so both fees count)
    trips, entry = [], None
    before = lambda i: equity.iloc[i - 1] if i else 1.0  # noqa: E731
    for i, (d, chg) in enumerate(pos.diff().fillna(pos.iloc[0]).items()):
        if chg > 0:
            entry = i
        elif chg < 0 and entry is not None:
            trips.append(equity.iloc[i] / before(entry) - 1)
            entry = None
    open_trade = entry is not None
    if open_trade:
        trips.append(equity.iloc[-1] / before(entry) - 1)

    step = max(1, math.ceil(len(df) / 400))
    idx = list(range(0, len(df), step)) + ([len(df) - 1] if (len(df) - 1) % step else [])
    pct = lambda x: round(float(x) * 100, 2)  # noqa: E731
    return {
        "strategy": strategy, "label": STRATEGIES[strategy]["label"], "params": p, "fee_bps": fee_bps,
        "start": df.index[0].strftime("%Y-%m-%d"), "end": df.index[-1].strftime("%Y-%m-%d"), "bars": len(df),
        "total_return": pct(total), "buy_hold_return": pct(bh.iloc[-1] - 1),
        "cagr": pct((1 + total) ** (1 / years) - 1) if total > -1 else -100.0,
        "max_drawdown": pct(dd), "buy_hold_max_drawdown": pct((bh / bh.cummax() - 1).min()),
        "sharpe": round(float(sharpe), 2), "trades": len(trips), "open_trade": open_trade,
        "win_rate": pct(sum(t > 0 for t in trips) / len(trips)) if trips else None,
        "exposure": pct(held.mean()),
        "curve": {"dates": [df.index[i].strftime("%Y-%m-%d") for i in idx],
                  "strategy": [round(float(equity.iloc[i]), 4) for i in idx],
                  "buy_hold": [round(float(bh.iloc[i]), 4) for i in idx]},
    }
