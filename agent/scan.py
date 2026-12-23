"""Technical analysis of one ticker, and the intraday alert scan.

The scan is cheap (prices only, no LLM): it refreshes every ticker's price and technical
score, keeps the last daily report's news and fundamentals, and stores new alerts.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from agent import store
from agent.analysis import data, indicators, signals
from agent.config import alert_rules, settings, weights

log = logging.getLogger("agent.scan")


def periods_per_year(cls: str) -> int:
    return 365 if cls == "crypto" else 252


def technicals(symbol: str, cls: str, history_fn=data.history, period: str | None = None) -> tuple[dict | None, list[dict]]:
    """(technical analysis incl. chart, alerts on the latest bar), or (None, []) if no data."""
    df = history_fn(symbol, period or settings.history_period)
    if df is None or len(df) < 30:
        log.warning("%s: not enough price history, skipped", symbol)
        return None, []
    df = indicators.add(df)
    summary = indicators.summarize(df, periods_per_year(cls))
    score, reasons = signals.technical_score(summary)
    tech = {**summary, "score": score, "reasons": reasons, "chart": indicators.chart_series(df)}
    return tech, signals.detect_alerts(symbol, df, cls, alert_rules())


def rescore(a: dict) -> dict:
    """Recompute the combined score and label of a stored analysis."""
    a["score"] = signals.combined_score(a["tech"]["score"], (a.get("sentiment") or {}).get("score"),
                                        (a.get("fund") or {}).get("score"), weights())
    a["label"] = signals.label(a["score"])
    return a


def scan(history_fn=data.history) -> list[dict]:
    """Refresh prices + technicals for the watchlist and return the alerts that are new."""
    found, refreshed = [], 0
    stored = store.all_analyses()
    symbols = store.symbols()
    classes = [(stored.get(s) or {}).get("class") or data.asset_class(s) for s in symbols]
    with ThreadPoolExecutor(5) as pool:  # downloads dominate; the database is written below, in order
        results = list(pool.map(lambda s, c: technicals(s, c, history_fn), symbols, classes))
    for symbol, cls, (tech, alerts) in zip(symbols, classes, results):
        prev = stored.get(symbol) or {}
        if tech is None:
            continue
        if prev:
            prev.pop("updated_at", None)
            a = rescore({**prev, "tech": tech})
        else:
            a = rescore({"symbol": symbol, "name": symbol, "class": cls, "currency": "", "tech": tech,
                         "fund": None, "sentiment": None, "news": []})
        store.save_analysis(symbol, a)
        found += alerts
        refreshed += 1
    new = store.add_alerts(found)
    if refreshed:  # don't claim a fresh scan when every download failed
        store.set_kv("last_scan", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    for x in new:
        log.info("🔔 %s %s: %s", x["symbol"], x["kind"], x["message"])
    log.info("Scan done: %d tickers, %d new alert(s)", refreshed, len(new))
    return new

