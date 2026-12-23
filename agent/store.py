"""SQLite store: watchlist, per-ticker analyses, daily reports and alerts."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager

from agent.config import load_config, settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS watchlist (
    symbol      TEXT PRIMARY KEY,
    grp         TEXT NOT NULL DEFAULT 'custom',
    added_at    TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS analyses (          -- latest full analysis per ticker
    symbol      TEXT PRIMARY KEY,
    updated_at  TEXT DEFAULT CURRENT_TIMESTAMP,
    data        TEXT NOT NULL                  -- JSON
);
CREATE TABLE IF NOT EXISTS reports (
    day         TEXT PRIMARY KEY,              -- YYYY-MM-DD
    created_at  TEXT DEFAULT CURRENT_TIMESTAMP,
    overview    TEXT NOT NULL,
    data        TEXT NOT NULL                  -- JSON: rows + per-ticker notes
);
CREATE TABLE IF NOT EXISTS alerts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol      TEXT NOT NULL,
    kind        TEXT NOT NULL,
    bar_date    TEXT NOT NULL,                 -- the trading day it fired for
    severity    TEXT NOT NULL,                 -- bullish | bearish | info
    message     TEXT NOT NULL,
    price       REAL,
    created_at  TEXT DEFAULT CURRENT_TIMESTAMP,
    seen        INTEGER NOT NULL DEFAULT 0,
    UNIQUE (symbol, kind, bar_date)
);
CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT);
"""


@contextmanager
def db():
    conn = sqlite3.connect(settings.db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------- watchlist
def watchlist() -> list[dict]:
    with db() as c:
        if c.execute("SELECT v FROM kv WHERE k = 'seeded'").fetchone() is None:
            for grp, symbols in load_config()["watchlist"].items():
                for s in symbols:
                    c.execute("INSERT OR IGNORE INTO watchlist (symbol, grp) VALUES (?, ?)", (s, grp))
            c.execute("INSERT INTO kv VALUES ('seeded', '1')")
        return [dict(r) for r in c.execute("SELECT symbol, grp FROM watchlist ORDER BY grp, added_at, symbol")]


def symbols() -> list[str]:
    return [w["symbol"] for w in watchlist()]


def add_symbol(symbol: str, grp: str = "custom") -> None:
    watchlist()  # seed first, so the YAML list isn't skipped later
    with db() as c:
        c.execute("INSERT OR IGNORE INTO watchlist (symbol, grp) VALUES (?, ?)", (symbol, grp))


def remove_symbol(symbol: str) -> bool:
    watchlist()
    with db() as c:
        c.execute("DELETE FROM analyses WHERE symbol = ?", (symbol,))
        return c.execute("DELETE FROM watchlist WHERE symbol = ?", (symbol,)).rowcount > 0


# ---------------------------------------------------------------- analyses
def save_analysis(symbol: str, data: dict) -> None:
    with db() as c:
        c.execute("INSERT OR REPLACE INTO analyses (symbol, updated_at, data) VALUES (?, CURRENT_TIMESTAMP, ?)",
                  (symbol, json.dumps(data, default=str)))


def get_analysis(symbol: str) -> dict | None:
    with db() as c:
        r = c.execute("SELECT data, updated_at FROM analyses WHERE symbol = ?", (symbol,)).fetchone()
    return {**json.loads(r["data"]), "updated_at": r["updated_at"]} if r else None


def all_analyses() -> dict[str, dict]:
    with db() as c:
        rows = c.execute("SELECT symbol, data, updated_at FROM analyses").fetchall()
    return {r["symbol"]: {**json.loads(r["data"]), "updated_at": r["updated_at"]} for r in rows}


# ---------------------------------------------------------------- reports
def save_report(day: str, overview: str, data: dict) -> None:
    with db() as c:
        c.execute("INSERT OR REPLACE INTO reports (day, created_at, overview, data) VALUES (?, CURRENT_TIMESTAMP, ?, ?)",
                  (day, overview, json.dumps(data, default=str)))


def get_report(day: str | None = None) -> dict | None:
    with db() as c:
        q = "SELECT * FROM reports " + ("WHERE day = ?" if day else "ORDER BY day DESC LIMIT 1")
        r = c.execute(q, (day,) if day else ()).fetchone()
    return {**dict(r), "data": json.loads(r["data"])} if r else None


def report_days(limit: int = 60) -> list[str]:
    with db() as c:
        return [r["day"] for r in c.execute("SELECT day FROM reports ORDER BY day DESC LIMIT ?", (limit,))]


# ---------------------------------------------------------------- alerts
def add_alerts(alerts: list[dict]) -> list[dict]:
    """Insert alerts; returns only the new ones (same ticker, rule and day fire once)."""
    new = []
    with db() as c:
        for a in alerts:
            cur = c.execute(
                "INSERT OR IGNORE INTO alerts (symbol, kind, bar_date, severity, message, price) VALUES (?,?,?,?,?,?)",
                (a["symbol"], a["kind"], a["bar_date"], a["severity"], a["message"], a.get("price")))
            if cur.rowcount:
                new.append({**a, "id": cur.lastrowid})
    return new


def alerts(limit: int = 100, unseen_only: bool = False) -> list[dict]:
    with db() as c:
        q = "SELECT * FROM alerts " + ("WHERE seen = 0 " if unseen_only else "") + "ORDER BY id DESC LIMIT ?"
        return [dict(r) for r in c.execute(q, (limit,))]


def unseen_count() -> int:
    with db() as c:
        return c.execute("SELECT COUNT(*) FROM alerts WHERE seen = 0").fetchone()[0]


def mark_seen(ids: list[int] | None = None) -> None:
    with db() as c:
        if ids is None:
            c.execute("UPDATE alerts SET seen = 1")
        else:
            c.executemany("UPDATE alerts SET seen = 1 WHERE id = ?", [(i,) for i in ids])


# ---------------------------------------------------------------- kv
def get_kv(k: str, default: str | None = None) -> str | None:
    with db() as c:
        r = c.execute("SELECT v FROM kv WHERE k = ?", (k,)).fetchone()
    return r["v"] if r else default


def set_kv(k: str, v: str) -> None:
    with db() as c:
        c.execute("INSERT OR REPLACE INTO kv VALUES (?, ?)", (k, v))
