"""Scores and alert rules. All rule-based and explainable: every point has a reason.

Scores run from -100 (strongly bearish) to +100 (strongly bullish). The LLM never sets a
score; it only reads news and writes the report around these numbers.
"""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd


def _clip(x: float) -> int:
    return int(round(max(-100, min(100, x))))


def label(score: float | None) -> str:
    if score is None:
        return "n/a"
    return ("Strong bullish" if score >= 40 else "Bullish" if score >= 15 else
            "Neutral" if score > -15 else "Bearish" if score > -40 else "Strong bearish")


# ---------------------------------------------------------------- technical
def technical_score(s: dict) -> tuple[int, list[str]]:
    """Score a summary from indicators.summarize(). Returns (score, reasons)."""
    pts, why = 0.0, []

    def add(p, reason):
        nonlocal pts
        pts += p
        why.append(f"{'+' if p > 0 else ''}{p:g} {reason}")

    price, sma50, sma200 = s.get("price"), s.get("sma50"), s.get("sma200")
    if price and sma50:
        add(15, "price above 50-day average") if price > sma50 else add(-15, "price below 50-day average")
    if sma50 and sma200:
        add(15, "50-day above 200-day (golden-cross regime)") if sma50 > sma200 else add(-15, "50-day below 200-day")
    if price and sma200:
        add(10, "price above 200-day average") if price > sma200 else add(-10, "price below 200-day average")
    if s.get("macd_hist") is not None:
        add(15, "MACD above signal") if s["macd_hist"] > 0 else add(-15, "MACD below signal")
    r = s.get("rsi")
    if r is not None:
        if r < 30:
            add(10, f"RSI {r:.0f} oversold (bounce potential)")
        elif r > 70:
            add(-10, f"RSI {r:.0f} overbought (pullback risk)")
        elif r >= 50:
            add(5, f"RSI {r:.0f} positive momentum")
        else:
            add(-5, f"RSI {r:.0f} weak momentum")
    if s.get("ret_20d") is not None:
        add(10, f"{s['ret_20d']:+.1f}% over 20 days") if s["ret_20d"] > 0 else add(-10, f"{s['ret_20d']:+.1f}% over 20 days")
    if s.get("vol_ratio") and s["vol_ratio"] >= 1.5 and s.get("change_pct") is not None:
        if s["change_pct"] > 0:
            add(10, f"up on {s['vol_ratio']:.1f}x volume")
        else:
            add(-10, f"down on {s['vol_ratio']:.1f}x volume")
    return _clip(pts / 85 * 100), why


# ---------------------------------------------------------------- fundamentals
FUNDAMENTAL_KEYS = {
    "trailingPE": "P/E", "forwardPE": "Forward P/E", "priceToBook": "P/B", "returnOnEquity": "ROE",
    "debtToEquity": "Debt/Equity", "revenueGrowth": "Revenue growth", "earningsGrowth": "Earnings growth",
    "profitMargins": "Profit margin", "marketCap": "Market cap", "dividendYield": "Dividend yield",
    "sector": "Sector", "industry": "Industry", "nextEarnings": "Next earnings",
}


def fundamentals(info: dict) -> dict:
    return {k: info.get(k) for k in FUNDAMENTAL_KEYS if info.get(k) is not None}


def fundamental_score(f: dict) -> tuple[int | None, list[str]]:
    if not f:
        return None, []
    pts, why, used = 0.0, [], 0

    def rule(key, test_good, good, test_bad, bad, fmt):
        nonlocal pts, used
        v = f.get(key)
        if v is None:
            return
        used += 1
        if test_good(v):
            pts += good
            why.append(f"+{good} {fmt(v)}")
        elif test_bad(v):
            pts += bad
            why.append(f"{bad} {fmt(v)}")

    pct = lambda name: (lambda v: f"{name} {v * 100:.0f}%")  # noqa: E731
    rule("trailingPE", lambda v: 0 < v < 15, 15, lambda v: v <= 0 or v > 60, -20, lambda v: f"P/E {v:.1f}")
    rule("returnOnEquity", lambda v: v > 0.15, 20, lambda v: v < 0.05, -15, pct("ROE"))
    rule("debtToEquity", lambda v: v < 50, 15, lambda v: v > 150, -20, lambda v: f"debt/equity {v:.0f}%")
    rule("revenueGrowth", lambda v: v > 0.10, 20, lambda v: v < 0, -20, pct("revenue growth"))
    rule("earningsGrowth", lambda v: v > 0.10, 15, lambda v: v < 0, -15, pct("earnings growth"))
    rule("profitMargins", lambda v: v > 0.15, 15, lambda v: v < 0, -20, pct("profit margin"))
    if used < 2:
        return None, why
    return _clip(pts / 100 * 100), why


# ---------------------------------------------------------------- combined
def combined_score(tech: int | None, sentiment: float | None, fund: int | None, weights: dict) -> int | None:
    parts = {"technical": tech, "sentiment": None if sentiment is None else sentiment * 100, "fundamentals": fund}
    used = {k: v for k, v in parts.items() if v is not None and weights.get(k)}
    if not used:
        return None
    total_w = sum(weights[k] for k in used)
    return _clip(sum(v * weights[k] for k, v in used.items()) / total_w)


# ---------------------------------------------------------------- alerts
def _alert(symbol, kind, bar_date, severity, message, price):
    return {"symbol": symbol, "kind": kind, "bar_date": bar_date, "severity": severity,
            "message": message, "price": price}


def detect_alerts(symbol: str, df: pd.DataFrame, cls: str, rules: dict) -> list[dict]:
    """Rules that fire on the latest bar. `df` must come from indicators.add()."""
    if len(df) < 3:
        return []
    cur, prev = df.iloc[-1], df.iloc[-2]
    day, price = df.index[-1].strftime("%Y-%m-%d"), round(float(cur["Close"]), 4)
    out = []
    a = lambda kind, sev, msg: out.append(_alert(symbol, kind, day, sev, msg, price))  # noqa: E731

    lo, hi = rules.get("rsi_low", 30), rules.get("rsi_high", 70)
    if pd.notna(cur["rsi"]) and pd.notna(prev["rsi"]):
        if cur["rsi"] < lo <= prev["rsi"]:
            a("rsi_oversold", "bullish", f"RSI fell to {cur['rsi']:.0f}, below {lo}: oversold")
        if cur["rsi"] > hi >= prev["rsi"]:
            a("rsi_overbought", "bearish", f"RSI rose to {cur['rsi']:.0f}, above {hi}: overbought")

    if pd.notna(cur["macd_hist"]) and pd.notna(prev["macd_hist"]):
        if prev["macd_hist"] <= 0 < cur["macd_hist"]:
            a("macd_cross_up", "bullish", "MACD crossed above its signal line")
        if prev["macd_hist"] >= 0 > cur["macd_hist"]:
            a("macd_cross_down", "bearish", "MACD crossed below its signal line")

    if all(pd.notna(x) for x in (cur["sma50"], cur["sma200"], prev["sma50"], prev["sma200"])):
        if prev["sma50"] <= prev["sma200"] and cur["sma50"] > cur["sma200"]:
            a("golden_cross", "bullish", "Golden cross: 50-day average crossed above the 200-day")
        if prev["sma50"] >= prev["sma200"] and cur["sma50"] < cur["sma200"]:
            a("death_cross", "bearish", "Death cross: 50-day average crossed below the 200-day")

    prior = df.iloc[-253:-1]
    if len(prior) >= 120:
        if cur["Close"] > prior["High"].max():
            a("high_52w", "bullish", f"New 52-week high above {prior['High'].max():,.2f}")
        if cur["Close"] < prior["Low"].min():
            a("low_52w", "bearish", f"New 52-week low below {prior['Low'].min():,.2f}")

    if pd.notna(cur["bb_up"]):
        if cur["Close"] > cur["bb_up"] and prev["Close"] <= prev["bb_up"]:
            a("bb_break_up", "info", "Closed above the upper Bollinger band (stretched)")
        if cur["Close"] < cur["bb_low"] and prev["Close"] >= prev["bb_low"]:
            a("bb_break_down", "info", "Closed below the lower Bollinger band (stretched)")

    spike = rules.get("volume_spike", 2.0)
    if pd.notna(cur["vol20"]) and cur["vol20"] > 0 and cur["Volume"] >= spike * cur["vol20"]:
        ratio = cur["Volume"] / cur["vol20"]
        sev = "bullish" if cur["Close"] >= prev["Close"] else "bearish"
        a("volume_spike", sev, f"Volume {ratio:.1f}x its 20-day average")

    move = (cur["Close"] / prev["Close"] - 1) * 100
    limit = (rules.get("big_move_pct") or {}).get(cls, 3.0)
    if abs(move) >= limit:
        a("big_move", "bullish" if move > 0 else "bearish", f"Moved {move:+.1f}% in one day")
    return out


def event_alerts(symbol: str, bar_date: str, price: float | None, fund: dict, sentiment: dict | None,
                 rules: dict, today: date | None = None) -> list[dict]:
    """Alerts from the daily run: upcoming earnings and strongly negative news."""
    out, today = [], today or date.today()
    ne = fund.get("nextEarnings")
    if ne:
        try:
            days = (datetime.fromisoformat(str(ne)[:10]).date() - today).days
        except ValueError:
            days = None
        if days is not None and 0 <= days <= rules.get("earnings_within_days", 7):
            out.append(_alert(symbol, "earnings_soon", bar_date, "info",
                              f"Earnings in {days} day{'s' if days != 1 else ''} ({str(ne)[:10]})", price))
    if sentiment and sentiment.get("score") is not None and sentiment["score"] <= rules.get("negative_sentiment", -0.5):
        out.append(_alert(symbol, "negative_news", bar_date, "bearish",
                          f"News sentiment {sentiment['score']:+.2f}: {sentiment.get('summary', '')}"[:300], price))
    return out
