"""Technical indicators in plain pandas (no TA library), plus a per-ticker summary."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's RSI."""
    d = close.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(loss != 0, 100.0).where(gain.notna())


def add(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of OHLCV with indicator columns added."""
    df = df.copy()
    c = df["Close"]
    for n in (20, 50, 200):
        df[f"sma{n}"] = c.rolling(n).mean()
    df["ema20"] = c.ewm(span=20, adjust=False).mean()
    df["rsi"] = rsi(c)
    fast, slow = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    df["macd"] = fast - slow
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    sd = c.rolling(20).std()
    df["bb_up"], df["bb_low"] = df["sma20"] + 2 * sd, df["sma20"] - 2 * sd
    prev = c.shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(), (df["Low"] - prev).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    # yesterday's 20-day average, so today's spike doesn't dilute its own baseline
    df["vol20"] = df["Volume"].rolling(20).mean().shift()
    return df


def _num(x) -> float | None:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else round(x, 4)


def _ret(c: pd.Series, n: int) -> float | None:
    return _num((c.iloc[-1] / c.iloc[-1 - n] - 1) * 100) if len(c) > n else None


def summarize(df: pd.DataFrame, periods_per_year: int = 252) -> dict:
    """Latest values and derived facts for one ticker. `df` must come from add()."""
    c, last = df["Close"], df.iloc[-1]
    prev_close = c.iloc[-2] if len(c) > 1 else c.iloc[-1]
    year = df.tail(periods_per_year)
    price, sma50, sma200 = last["Close"], last["sma50"], last["sma200"]

    if pd.notna(sma50) and pd.notna(sma200):
        trend = "uptrend" if price > sma50 > sma200 else "downtrend" if price < sma50 < sma200 else "sideways"
    elif pd.notna(sma50):
        trend = "uptrend" if price > sma50 else "downtrend"
    else:
        trend = "unknown"

    vol_ratio = last["Volume"] / last["vol20"] if last["vol20"] and pd.notna(last["vol20"]) else None
    daily = c.pct_change().tail(60).dropna()
    return {
        "date": df.index[-1].strftime("%Y-%m-%d"),
        "price": _num(price),
        "prev_close": _num(prev_close),
        "change_pct": _num((price / prev_close - 1) * 100),
        "ret_5d": _ret(c, 5), "ret_20d": _ret(c, 20), "ret_60d": _ret(c, 60),
        "ret_1y": _ret(c, min(periods_per_year, len(c) - 1)) if len(c) > 30 else None,
        "rsi": _num(last["rsi"]),
        "macd": _num(last["macd"]), "macd_signal": _num(last["macd_signal"]), "macd_hist": _num(last["macd_hist"]),
        "sma20": _num(last["sma20"]), "sma50": _num(sma50), "sma200": _num(sma200),
        "bb_up": _num(last["bb_up"]), "bb_low": _num(last["bb_low"]),
        "atr_pct": _num(last["atr"] / price * 100) if pd.notna(last["atr"]) else None,
        "volatility": _num(daily.std() * math.sqrt(periods_per_year) * 100) if len(daily) > 10 else None,
        "vol_ratio": _num(vol_ratio),
        "high_52w": _num(year["High"].max()), "low_52w": _num(year["Low"].min()),
        "pct_from_high": _num((price / year["High"].max() - 1) * 100),
        "support": _num(df["Low"].tail(20).min()), "resistance": _num(df["High"].tail(20).max()),
        "trend": trend,
    }


def chart_series(df: pd.DataFrame, n: int = 260) -> dict:
    """Last n bars for the dashboard chart (JSON-friendly; gaps are null)."""
    t = df.tail(n)
    col = lambda k: [_num(v) for v in t[k]]  # noqa: E731
    return {"dates": [d.strftime("%Y-%m-%d") for d in t.index], "close": col("Close"),
            "sma50": col("sma50"), "sma200": col("sma200"), "rsi": col("rsi"), "volume": col("Volume")}
