"""Local dashboard:  python -m agent.cli web  ->  http://127.0.0.1:8090

Shows the watchlist, alerts, the daily report, per-ticker charts and a backtester. It
also runs the schedule: the daily report at REPORT_TIME (or on start if today's is
missing) and an alert scan every ALERT_INTERVAL_MIN minutes. Long steps run as one
background job at a time; the page polls /api/state.
"""

from __future__ import annotations

import logging
import socket
import threading
import time
import uuid
from contextlib import asynccontextmanager
from collections import deque
from datetime import date, datetime
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from agent import store
from agent.config import settings

log = logging.getLogger("agent.web")
STATIC = Path(__file__).parent / "static"



# ---------------------------------------------------------------- live log
class _LogBuffer(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.lines: deque[dict] = deque(maxlen=300)
        self.seq = 0

    def emit(self, record):
        if record.name.startswith(("httpx", "httpcore", "uvicorn", "yfinance", "peewee")):
            return
        self.seq += 1
        self.lines.append({"seq": self.seq, "t": time.strftime("%H:%M:%S", time.localtime(record.created)),
                           "level": record.levelname, "src": record.name.removeprefix("agent."),
                           "msg": record.getMessage()[:500]})


LOGS = _LogBuffer()
logging.getLogger().addHandler(LOGS)
logging.getLogger().setLevel(logging.INFO)
for _noisy in ("httpx", "yfinance", "peewee"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)


# ---------------------------------------------------------------- background jobs
_job_lock = threading.Lock()
JOB: dict | None = None


def _ollama_up() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 11434), timeout=1):
            return True
    except OSError:
        return False


def start_job(kind: str, label: str, fn) -> dict:
    global JOB
    with _job_lock:
        if JOB and JOB["status"] == "running":
            raise HTTPException(409, f"Busy: {JOB['label']}")
        JOB = {"id": uuid.uuid4().hex[:8], "kind": kind, "label": label, "status": "running",
               "started": time.time(), "finished": None, "error": None}
        job = JOB

    def run():
        log.info("▶ %s", label)
        try:
            fn()
            job["status"] = "done"
            log.info("✔ %s (%.0fs)", label, time.time() - job["started"])
        except Exception as e:  # shown in the dashboard
            log.exception("✖ %s failed", label)
            job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"[:400]
        job["finished"] = time.time()

    threading.Thread(target=run, daemon=True).start()
    return job


def _busy() -> bool:
    return bool(JOB and JOB["status"] == "running")


def _run_report(fresh: bool = False):
    from agent.daily_graph import run_daily
    run_daily(fresh=fresh)


def _run_scan():
    from agent.scan import scan
    scan()


# ---------------------------------------------------------------- hosted (read-only) mode
HOSTED_REFRESH_S = 15 * 60
_fresh_lock = threading.Lock()
_fresh_at = 0.0


def _ensure_fresh() -> None:
    """Hosted has no scheduler: the first request after 15 min refreshes the prices itself."""
    global _fresh_at
    if not settings.hosted:
        return
    with _fresh_lock:
        if time.time() - _fresh_at < HOSTED_REFRESH_S:
            return
        try:
            _run_scan()
        except Exception:
            log.exception("live refresh failed; showing the saved data")
        _fresh_at = time.time()  # also after a failure, so visitors don't hammer Yahoo


def _local_only() -> None:
    if settings.hosted:
        raise HTTPException(403, "The public demo is read-only. Run the agent locally for this.")


LOCAL_ONLY = [Depends(_local_only)]


# ---------------------------------------------------------------- scheduler
SCHED = {"next_scan": None}


def _scheduler():
    """Every 30 s: run today's report once it's due, and the alert scan on its interval."""
    last_scan = 0.0
    while True:
        try:
            now = datetime.now()
            due = now.strftime("%H:%M") >= settings.report_time
            if due and not store.get_report(date.today().isoformat()) and not _busy() \
                    and store.get_kv("report_failed") != date.today().isoformat():
                try:
                    start_job("report", f"Daily report {date.today()}", _scheduled_report)
                except HTTPException:
                    pass
            iv = settings.alert_interval_min * 60
            if iv and time.time() - last_scan >= iv and not _busy():
                try:
                    start_job("scan", "Alert scan", _run_scan)
                    last_scan = time.time()
                except HTTPException:
                    pass
            SCHED["next_scan"] = (last_scan + iv) if iv else None
        except Exception:
            log.exception("scheduler tick failed")
        time.sleep(30)


def _scheduled_report():
    try:
        _run_report()
    except Exception:
        # don't retry every 30 s; the Run button (or tomorrow) tries again and resumes
        store.set_kv("report_failed", date.today().isoformat())
        raise


@asynccontextmanager
async def _lifespan(_app):
    if settings.scheduler:
        threading.Thread(target=_scheduler, daemon=True).start()
        log.info("Scheduler on: report at %s, alert scan every %s min",
                 settings.report_time, settings.alert_interval_min or "∞ (off)")
    yield


app = FastAPI(title="Trading Analysis Agent", docs_url="/api/docs", lifespan=_lifespan)


# ---------------------------------------------------------------- pages
@app.get("/")
def index():
    # Not FileResponse: its ETag is mtime + size, and Vercel gives every file the same mtime,
    # so a same-size edit would look unchanged and browsers would keep the old page.
    return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"), headers={"Cache-Control": "no-cache"})


@app.get("/api/state")
def state(since: int = 0):
    rep = store.get_report()
    return {
        "hosted": settings.hosted,
        "job": JOB,
        "llm": {"provider": settings.llm_provider,
                "model": settings.gemini_model if settings.llm_provider == "gemini" else settings.ollama_model,
                "up": settings.llm_provider == "gemini" or (not settings.hosted and _ollama_up())},
        "schedule": {"on": settings.scheduler, "report_time": settings.report_time,
                     "scan_every_min": settings.alert_interval_min, "next_scan": SCHED["next_scan"],
                     "last_scan": store.get_kv("last_scan")},
        "report_day": rep["day"] if rep else None,
        "unseen": store.unseen_count(),
        "logs": [] if settings.hosted else [x for x in LOGS.lines if x["seq"] > since],
    }


@app.get("/api/watchlist")
def watchlist():
    _ensure_fresh()
    analyses = store.all_analyses()
    rows = []
    for w in store.watchlist():
        a = analyses.get(w["symbol"])
        if not a:
            rows.append({"symbol": w["symbol"], "group": w["grp"], "pending": True})
            continue
        t = a["tech"]
        rows.append({"symbol": w["symbol"], "group": w["grp"], "name": a.get("name"), "class": a.get("class"),
                     "currency": a.get("currency"), "price": t["price"], "change_pct": t["change_pct"],
                     "ret_20d": t["ret_20d"], "rsi": t["rsi"], "trend": t["trend"], "score": a.get("score"),
                     "label": a.get("label"), "tech_score": t["score"],
                     "sentiment": (a.get("sentiment") or {}).get("score"),
                     "fund_score": (a.get("fund") or {}).get("score"),
                     "spark": t["chart"]["close"][-60:], "updated_at": a.get("updated_at")})
    return rows


class AddTicker(BaseModel):
    symbol: str = Field(min_length=1, max_length=20, pattern=r"^[A-Za-z0-9.\-^=&]+$")
    group: str = Field(default="custom", max_length=30)


@app.post("/api/watchlist", dependencies=LOCAL_ONLY)
def add_ticker(body: AddTicker):
    from agent.analysis import data

    sym = body.symbol.strip().upper()
    if data.history(sym, "1mo").empty:
        raise HTTPException(404, f"No price data for {sym} on Yahoo Finance. NSE needs .NS (TCS.NS), "
                                 "BSE .BO, crypto -USD (BTC-USD), forex =X (USDINR=X).")
    store.add_symbol(sym, body.group.strip() or "custom")
    return {"ok": True, "symbol": sym}


@app.delete("/api/watchlist/{symbol}", dependencies=LOCAL_ONLY)
def remove_ticker(symbol: str):
    if not store.remove_symbol(symbol):
        raise HTTPException(404, "not on the watchlist")
    return {"ok": True}


@app.get("/api/ticker/{symbol}")
def ticker(symbol: str):
    _ensure_fresh()
    a = store.get_analysis(symbol)
    if not a:
        raise HTTPException(404, "No analysis yet: run a scan or the daily report")
    return a


@app.get("/api/report")
def report(day: str | None = None):
    r = store.get_report(day)
    return {"report": r, "days": store.report_days()}


@app.get("/api/alerts")
def alerts(limit: int = 100):
    _ensure_fresh()
    return store.alerts(max(1, min(limit, 500)))


class Seen(BaseModel):
    ids: list[int] | None = None


@app.post("/api/alerts/seen", dependencies=LOCAL_ONLY)
def seen(body: Seen):
    store.mark_seen(body.ids)
    return {"ok": True}


class RunReport(BaseModel):
    fresh: bool = False


@app.post("/api/run/report", dependencies=LOCAL_ONLY)
def run_report(body: RunReport):
    return start_job("report", "Daily report" + (" (fresh)" if body.fresh else ""), lambda: _run_report(body.fresh))


@app.post("/api/run/scan", dependencies=LOCAL_ONLY)
def run_scan():
    return start_job("scan", "Alert scan", _run_scan)


class BacktestReq(BaseModel):
    symbol: str = Field(min_length=1, max_length=20, pattern=r"^[A-Za-z0-9.\-^=&]+$")
    strategy: str = "sma_cross"
    params: dict[str, float] = {}
    period: str = Field(default="5y", pattern=r"^(1y|2y|5y|10y|max)$")
    fee_bps: float = Field(default=10, ge=0, le=500)


@app.get("/api/strategies")
def strategies():
    from agent.analysis.backtest import STRATEGIES
    return STRATEGIES


@app.post("/api/backtest")
def run_backtest(body: BacktestReq):
    from agent.analysis import backtest, data
    from agent.scan import periods_per_year

    if body.strategy not in backtest.STRATEGIES:
        raise HTTPException(400, "unknown strategy")
    symbol = body.symbol.upper()
    try:
        backtest.check_params(body.strategy, {**backtest.STRATEGIES[body.strategy]["params"], **body.params})
    except ValueError as e:
        raise HTTPException(400, str(e))
    df = data.history(symbol, body.period)
    if len(df) < 60:
        raise HTTPException(404, f"Not enough price history for {body.symbol}")
    return backtest.run(df, body.strategy, body.params, body.fee_bps,
                        periods_per_year(data.asset_class(symbol)))
