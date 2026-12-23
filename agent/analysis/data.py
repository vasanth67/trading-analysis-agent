"""Market data from Yahoo Finance (free, no key): prices, company info and news.

One source covers NSE (.NS), BSE (.BO), US stocks, indices (^NSEI), crypto (BTC-USD),
forex (USDINR=X) and commodity futures (GC=F). Every call fails soft: a dead ticker or
network error is logged and returns empty data, so one bad symbol never stops a run.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus
from xml.etree import ElementTree

import httpx
import pandas as pd

log = logging.getLogger("agent.data")

# quoteType -> asset class used for thresholds, annualisation and which analyses apply
_CLASSES = {"EQUITY": "equity", "ETF": "equity", "MUTUALFUND": "equity", "INDEX": "index",
            "CRYPTOCURRENCY": "crypto", "CURRENCY": "fx_commodities", "FUTURE": "fx_commodities"}


def asset_class(symbol: str, quote_type: str | None = None) -> str:
    if quote_type and quote_type.upper() in _CLASSES:
        return _CLASSES[quote_type.upper()]
    s = symbol.upper()
    if s.startswith("^"):
        return "index"
    if s.endswith("=X") or s.endswith("=F"):
        return "fx_commodities"
    if s.endswith(("-USD", "-USDT", "-INR", "-EUR")):
        return "crypto"
    return "equity"


def history(symbol: str, period: str = "2y") -> pd.DataFrame:
    """Daily OHLCV, oldest first. Empty frame if the symbol has no data."""
    import yfinance as yf

    try:
        df = yf.Ticker(symbol).history(period=period, interval="1d", auto_adjust=True)
    except Exception as e:
        log.warning("%s: price history failed: %s", symbol, e)
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df[~df.index.duplicated(keep="last")]


def info(symbol: str) -> dict:
    """Company / instrument info plus the next earnings date (equities only)."""
    import yfinance as yf

    t = yf.Ticker(symbol)
    try:
        data = dict(t.info or {})
    except Exception as e:
        log.warning("%s: info failed: %s", symbol, e)
        return {}
    if asset_class(symbol, data.get("quoteType")) == "equity":
        try:
            cal = t.calendar or {}
            dates = cal.get("Earnings Date") or []
            if dates:
                data["nextEarnings"] = str(dates[0])
        except Exception:
            pass
    return data


def _yahoo_news(symbol: str) -> list[dict]:
    import yfinance as yf

    out = []
    try:
        items = yf.Ticker(symbol).news or []
    except Exception as e:
        log.warning("%s: Yahoo news failed: %s", symbol, e)
        return []
    for it in items:
        c = it.get("content", it)
        title = c.get("title")
        if not title:
            continue
        url = (c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url") or c.get("link")
        out.append({"title": title, "summary": (c.get("summary") or "")[:300], "url": url,
                    "source": (c.get("provider") or {}).get("displayName") or c.get("publisher") or "Yahoo",
                    "published": c.get("pubDate") or ""})
    return out


def _google_news(query: str) -> list[dict]:
    """Google News RSS search: free, no key, good coverage of Indian markets."""
    url = f"https://news.google.com/rss/search?q={quote_plus(query)}+when:7d&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        r = httpx.get(url, timeout=15, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        root = ElementTree.fromstring(r.content)
    except Exception as e:
        log.warning("Google News '%s' failed: %s", query, e)
        return []
    out = []
    for item in root.iter("item"):
        title = item.findtext("title") or ""
        source = item.findtext("source") or "Google News"
        pub = item.findtext("pubDate") or ""
        try:
            pub = parsedate_to_datetime(pub).astimezone(timezone.utc).isoformat()
        except Exception:
            pass
        out.append({"title": title.removesuffix(f" - {source}"), "summary": "", "url": item.findtext("link"),
                    "source": source, "published": pub})
    return out


def news(symbol: str, name: str | None = None, limit: int = 8) -> list[dict]:
    """Recent headlines, newest first, de-duplicated by title."""
    items = _yahoo_news(symbol)
    if name:
        items += _google_news(f'"{name}"' if " " in name else name)
    seen, out = set(), []
    for it in sorted(items, key=lambda x: x["published"] or "", reverse=True):
        key = it["title"].lower()[:80]
        if key not in seen:
            seen.add(key)
            out.append(it)
    return out[:limit]


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")
