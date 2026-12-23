from datetime import date

import numpy as np
import pytest
from fastapi.testclient import TestClient

from agent import store
from agent.daily_graph import Deps, Report, TickerNote, run_daily

SERIES = {
    "UP.NS": np.linspace(100, 300, 400),
    "DOWN": np.linspace(300, 100, 400),
    "BTC-USD": np.linspace(100, 150, 400),
}
INFO = {
    "UP.NS": {"quoteType": "EQUITY", "longName": "Up Industries", "currency": "INR", "trailingPE": 12,
              "returnOnEquity": 0.2, "revenueGrowth": 0.15, "nextEarnings": "2026-12-20"},
    "DOWN": {"quoteType": "EQUITY", "shortName": "Down Corp", "currency": "USD", "returnOnEquity": 0.01,
             "revenueGrowth": -0.2},
    "BTC-USD": {"quoteType": "CRYPTOCURRENCY", "shortName": "Bitcoin USD", "currency": "USD"},
}


class FakeReportLLM:
    def __init__(self):
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return Report(overview="Mixed day.", notes=[TickerNote(symbol="UP.NS", note="Strong trend.")],
                      watch=["UP.NS near highs"])


class BrokenLLM:
    def invoke(self, prompt):
        raise ConnectionError("ollama down")


def make_deps(prices, calls, **over):
    def history(s, period):
        calls.append(("history", s))
        return prices(SERIES[s])

    def news(s, name, limit):
        calls.append(("news", s, name))
        return [{"title": f"{s} headline", "summary": "", "url": "https://x", "source": "T", "published": ""}]

    def sentiment(s, name, items):
        return {"score": -0.8 if s == "DOWN" else 0.4, "summary": f"{name} news", "n": 1}

    d = dict(history=history, info=lambda s: INFO[s], news=news, sentiment=sentiment,
             report_llm=FakeReportLLM(), today=lambda: date(2026, 12, 18))
    d.update(over)
    return Deps(**d)


@pytest.fixture
def watch():
    store.watchlist()
    for s in store.symbols():
        store.remove_symbol(s)
    for s in SERIES:
        store.add_symbol(s, "test")


def test_full_run(prices, watch):
    calls = []
    deps = make_deps(prices, calls)
    run_daily(deps)
    r = store.get_report("2026-12-18")
    rows = r["data"]["rows"]
    assert r["overview"] == "Mixed day."
    assert rows["UP.NS"]["label"].endswith("ullish") and rows["DOWN"]["label"].endswith("earish")
    assert rows["UP.NS"]["note"] == "Strong trend."
    assert "Bearish" in rows["DOWN"]["note"] or "bearish" in rows["DOWN"]["note"]  # rule-based fallback note
    assert rows["BTC-USD"]["fund"] is None and rows["UP.NS"]["fund"]["score"] is not None
    # FX/commodity names aren't searched on Google News; companies are
    assert ("news", "UP.NS", "Up Industries") in calls
    kinds = {(a["symbol"], a["kind"]) for a in store.alerts()}
    assert ("UP.NS", "earnings_soon") in kinds and ("DOWN", "negative_news") in kinds
    assert "chart" in store.get_analysis("UP.NS")["tech"]
    assert "Up Industries" in deps.report_llm.prompts[0]


def test_llm_down_writes_rule_based_report(prices, watch):
    run_daily(make_deps(prices, [], report_llm=BrokenLLM()))
    r = store.get_report()
    assert "rule-based" in r["overview"]
    assert all(row["note"] for row in r["data"]["rows"].values())


def test_resumes_after_failure_without_refetching(prices, watch):
    calls = []

    def bad_news(s, name, limit):
        raise RuntimeError("network down")

    with pytest.raises(RuntimeError):
        run_daily(make_deps(prices, calls, news=bad_news))
    first = len([c for c in calls if c[0] == "history"])
    assert first == 3 and store.get_report() is None
    run_daily(make_deps(prices, calls))
    assert len([c for c in calls if c[0] == "history"]) == first  # resumed at news, prices not refetched
    assert store.get_report("2026-12-18")


def test_alerts_fire_once_per_day(prices, watch):
    run_daily(make_deps(prices, []))
    n = len(store.alerts())
    run_daily(make_deps(prices, []), fresh=True)
    assert len(store.alerts()) == n


def test_scan_without_report(prices, watch):
    from agent.scan import scan

    scan(lambda s, period: prices(SERIES[s]))
    a = store.get_analysis("DOWN")
    assert a["score"] == a["tech"]["score"]  # technicals only until the report adds news + fundamentals


def test_web_api(prices, watch, monkeypatch):
    from agent.web.server import app

    run_daily(make_deps(prices, []))
    c = TestClient(app)
    wl = c.get("/api/watchlist").json()
    assert {r["symbol"] for r in wl} == set(SERIES) and all(len(r["spark"]) == 60 for r in wl)
    assert c.get("/api/ticker/UP.NS").json()["note"] == "Strong trend."
    assert c.get("/api/ticker/NOPE").status_code == 404
    assert c.get("/api/report").json()["report"]["day"] == "2026-12-18"
    assert c.get("/api/state").json()["unseen"] > 0
    assert c.post("/api/alerts/seen", json={}).status_code == 200
    assert c.get("/api/state").json()["unseen"] == 0
    assert c.post("/api/watchlist", json={"symbol": "bad symbol!"}).status_code == 422
    assert c.delete("/api/watchlist/DOWN").status_code == 200
    assert "DOWN" not in store.symbols()

    import agent.analysis.data as data
    monkeypatch.setattr(data, "history", lambda s, p: prices(np.linspace(100, 200, 400)))
    r = c.post("/api/backtest", json={"symbol": "UP.NS", "strategy": "sma_cross", "params": {"fast": 10, "slow": 30}})
    assert r.status_code == 200 and r.json()["trades"] >= 1
    assert c.post("/api/backtest", json={"symbol": "UP.NS", "strategy": "nope"}).status_code == 400


def test_hosted_mode_is_read_only_and_refreshes_itself(prices, watch, monkeypatch):
    import dataclasses

    from agent.web import server

    run_daily(make_deps(prices, []))
    scans = []
    monkeypatch.setattr(server, "settings", dataclasses.replace(server.settings, hosted=True))
    monkeypatch.setattr(server, "_run_scan", lambda: scans.append(1))
    monkeypatch.setattr(server, "_fresh_at", 0.0)
    c = TestClient(server.app)
    assert len(c.get("/api/watchlist").json()) == 3
    c.get("/api/alerts")
    assert scans == [1]  # refreshed once, then cached
    assert c.get("/api/state").json()["hosted"] is True
    for r in (c.post("/api/watchlist", json={"symbol": "TCS.NS"}), c.delete("/api/watchlist/DOWN"),
              c.post("/api/run/report", json={}), c.post("/api/run/scan"), c.post("/api/alerts/seen", json={})):
        assert r.status_code == 403


def test_finished_report_is_not_rerun_unless_fresh(prices, watch):
    calls = []
    run_daily(make_deps(prices, calls))
    n = len(calls)
    run_daily(make_deps(prices, calls))
    assert len(calls) == n
    run_daily(make_deps(prices, calls), fresh=True)
    assert len(calls) == 2 * n


def test_backtest_rejects_bad_params():
    from agent.web.server import app

    c = TestClient(app)
    for params in ({"fast": 0}, {"fast": 300}, {"fast": -5}, {"bogus": 3}):
        assert c.post("/api/backtest", json={"symbol": "X", "params": params}).status_code == 400
