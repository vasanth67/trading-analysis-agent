"""Daily analysis graph (LangGraph), checkpointed in SQLite.

    fetch_info -> technicals -> news_sentiment -> score_and_alert -> write_report -> save

Each node's output is checkpointed, so if Ollama is down at write_report the next run
resumes there instead of downloading every price and reading every headline again.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Callable, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from agent import store
from agent.analysis import data, sentiment, signals
from agent.config import alert_rules, settings
from agent.scan import rescore, technicals

log = logging.getLogger("agent.daily")

DISCLAIMER = "Automated analysis for research only. Not investment advice."


class State(TypedDict, total=False):
    day: str
    symbols: list[str]
    groups: dict[str, str]
    info: dict[str, dict]
    tech: dict[str, dict]
    alerts: list[dict]
    news: dict[str, dict]
    rows: dict[str, dict]
    overview: str
    notes: dict[str, str]
    watch: list[str]


@dataclass
class Deps:
    """Everything that talks to the outside world; tests pass fakes."""
    history: Callable = data.history
    info: Callable = data.info
    news: Callable = data.news
    sentiment: Callable = sentiment.analyze
    report_llm: Any = None  # None -> the configured LLM
    today: Callable[[], date] = field(default=date.today)


# ---------------------------------------------------------------- report schema
class TickerNote(BaseModel):
    symbol: str
    note: str = Field(description="2 sentences: what the numbers and news say, and the level to watch")


class Report(BaseModel):
    overview: str = Field(description="4-6 sentences on the whole watchlist: market mood, leaders, laggards, risks")
    notes: list[TickerNote]
    watch: list[str] = Field(description="3-5 full sentences, each naming a ticker and the level or event to watch today")


REPORT_PROMPT = """You are a careful markets analyst writing a short pre-market brief for {day}.
Use ONLY the numbers and news below. Don't invent prices, levels or events. Describe signals
and levels (support, resistance, RSI, trend); do not tell the reader to buy or sell.
Quote prices in each ticker's own currency code as given.

Write every note as two plain English sentences, never a copy of the data line. Example note:
"Trading at 2,510.60 INR in an uptrend with RSI 47 and a bullish score of 51, helped by a large new order. Watch resistance at 2,743.00; support sits at 2,401.00."
Start the overview with the market mood itself, not a description of this task.
Each "watch" item is a full sentence naming a ticker and a level or event.

Scores run from -100 (strongly bearish) to +100 (strongly bullish).

{table}

New alerts:
{alerts}
"""


def _fmt(v, nd=2, suffix=""):
    return "n/a" if v is None else f"{v:,.{nd}f}{suffix}"


def _table(rows: dict[str, dict]) -> str:
    out = []
    for s, r in rows.items():
        t = r["tech"]
        sent = r.get("sentiment") or {}
        line = (f"{s} ({r['name']}, {r['class']}): {r['label']} score {r['score']} | price {_fmt(t['price'])} {r['currency']} "
                f"{_fmt(t['change_pct'], 1, '%')} today, {_fmt(t['ret_20d'], 1, '%')} 20d | trend {t['trend']} | "
                f"RSI {_fmt(t['rsi'], 0)} | support {_fmt(t['support'])} resistance {_fmt(t['resistance'])} | "
                f"52w high {_fmt(t['high_52w'])} ({_fmt(t['pct_from_high'], 1, '%')})")
        if r.get("fund") and r["fund"].get("score") is not None:
            line += f" | fundamentals {r['fund']['score']}"
        if sent.get("summary"):
            line += f" | news {_fmt(sent.get('score'))}: {sent['summary']}"
        out.append(line)
    return "\n".join(out)


def _fallback_note(r: dict) -> str:
    t = r["tech"]
    return (f"{r['label']} ({r['score']}): {t['trend']}, RSI {_fmt(t['rsi'], 0)}, "
            f"{_fmt(t['ret_20d'], 1, '%')} over 20 days. Support {_fmt(t['support'])}, resistance {_fmt(t['resistance'])}.")


# ---------------------------------------------------------------- graph
def build_graph(checkpointer, deps: Deps):
    rules = alert_rules()

    def fetch_info(state: State) -> State:
        info = {}
        for s in state["symbols"]:
            i = deps.info(s) or {}
            cls = data.asset_class(s, i.get("quoteType"))
            info[s] = {"name": i.get("longName") or i.get("shortName") or s, "class": cls,
                       "currency": i.get("currency") or "",
                       "fund": signals.fundamentals(i) if cls == "equity" else {}}
        log.info("Info for %d tickers", len(info))
        return {"info": info}

    def technical(state: State) -> State:
        tech, alerts = {}, []
        for s in state["symbols"]:
            t, a = technicals(s, state["info"][s]["class"], deps.history)
            if t:
                tech[s], alerts = t, alerts + a
        log.info("Technicals for %d/%d tickers, %d signal(s)", len(tech), len(state["symbols"]), len(alerts))
        return {"tech": tech, "alerts": alerts}

    def news_sentiment(state: State) -> State:
        out = {}
        for s in state["tech"]:
            i = state["info"][s]
            # Google News search by name works for companies, coins and indices, not "GC=F"
            name = i["name"] if i["class"] != "fx_commodities" and i["name"] != s else None
            items = deps.news(s, name, settings.news_per_ticker)
            out[s] = {"items": items, "sentiment": deps.sentiment(s, i["name"], items)}
        log.info("News read for %d tickers", len(out))
        return {"news": out}

    def score_and_alert(state: State) -> State:
        rows = {}
        today = deps.today()
        events = []
        for s, t in state["tech"].items():
            i, n = state["info"][s], state["news"].get(s, {})
            fscore, freasons = signals.fundamental_score(i["fund"])
            row = rescore({"symbol": s, "name": i["name"], "class": i["class"], "currency": i["currency"],
                           "group": state["groups"].get(s, ""), "tech": t,
                           "fund": {**i["fund"], "score": fscore, "reasons": freasons} if i["fund"] else None,
                           "sentiment": n.get("sentiment"), "news": n.get("items", [])})
            rows[s] = row
            events += signals.event_alerts(s, t["date"], t["price"], i["fund"], n.get("sentiment"), rules, today)
            store.save_analysis(s, row)
        new = store.add_alerts(state["alerts"] + events)
        log.info("Scored %d tickers, %d new alert(s)", len(rows), len(new))
        return {"rows": rows, "alerts": new}

    def write_report(state: State) -> State:
        rows = state["rows"]
        alerts = "\n".join(f"- {a['symbol']}: {a['message']}" for a in state["alerts"]) or "none"
        try:
            llm = deps.report_llm
            if llm is None:
                from agent.llm import structured
                llm = structured(Report)
            rep: Report = llm.invoke(REPORT_PROMPT.format(day=state["day"], table=_table(rows), alerts=alerts))
            notes = {n.symbol: sentiment.clean(n.note) for n in rep.notes if n.symbol in rows}
            overview, watch = rep.overview, rep.watch[:5]  # small models overshoot "3-5"
        except Exception as e:
            log.warning("LLM report skipped (%s: %s); writing the rule-based brief", type(e).__name__, str(e)[:120])
            ranked = sorted(rows.values(), key=lambda r: r["score"] or 0)
            overview = (f"{len(rows)} tickers analysed. Strongest: "
                        + ", ".join(f"{r['symbol']} ({r['score']})" for r in ranked[::-1][:3])
                        + ". Weakest: " + ", ".join(f"{r['symbol']} ({r['score']})" for r in ranked[:3])
                        + f". {len(state['alerts'])} new alert(s). (LLM unavailable: rule-based summary.)")
            notes, watch = {}, [f"{a['symbol']}: {a['message']}" for a in state["alerts"][:5]]
        notes = {s: notes.get(s) or _fallback_note(r) for s, r in rows.items()}
        return {"overview": overview, "notes": notes, "watch": watch}

    def save(state: State) -> State:
        rows = {s: {k: v for k, v in r.items() if k != "news"} | {"note": state["notes"][s]}
                for s, r in state["rows"].items()}
        for r in rows.values():
            r["tech"] = {k: v for k, v in r["tech"].items() if k != "chart"}
        store.save_report(state["day"], state["overview"],
                          {"rows": rows, "watch": state["watch"], "alerts": state["alerts"], "disclaimer": DISCLAIMER})
        for s, note in state["notes"].items():
            a = store.get_analysis(s)
            if a:
                a.pop("updated_at", None)
                store.save_analysis(s, {**a, "note": note})
        log.info("Report for %s saved", state["day"])
        return {}

    g = StateGraph(State)
    for name, fn in [("fetch_info", fetch_info), ("technicals", technical), ("news_sentiment", news_sentiment),
                     ("score_and_alert", score_and_alert), ("write_report", write_report), ("save", save)]:
        g.add_node(name, fn)
    g.add_edge(START, "fetch_info")
    g.add_edge("fetch_info", "technicals")
    g.add_edge("technicals", "news_sentiment")
    g.add_edge("news_sentiment", "score_and_alert")
    g.add_edge("score_and_alert", "write_report")
    g.add_edge("write_report", "save")
    g.add_edge("save", END)
    return g.compile(checkpointer=checkpointer)


def run_daily(deps: Deps | None = None, fresh: bool = False) -> dict:
    """Run (or resume) today's report. fresh=True starts over even if today's run finished."""
    deps = deps or Deps()
    day = deps.today().isoformat()
    conn = sqlite3.connect(settings.checkpoint_db, check_same_thread=False)
    try:
        graph = build_graph(SqliteSaver(conn), deps)
        thread = store.get_kv(f"thread:{day}") or f"daily-{day}"
        config = {"configurable": {"thread_id": thread}}
        snap = graph.get_state(config)
        if snap.next and not fresh:
            log.info("Resuming %s at %s", thread, snap.next[0])
            return graph.invoke(None, config)
        if snap.values and not fresh and store.get_report(day):
            log.info("Today's report is already done (use fresh to redo it)")
            return snap.values
        if snap.values:  # finished (or abandoned) before: new thread for a fresh run
            thread = f"daily-{day}-{datetime.now():%H%M%S}"
            store.set_kv(f"thread:{day}", thread)
            config = {"configurable": {"thread_id": thread}}
        wl = store.watchlist()
        return graph.invoke({"day": day, "symbols": [w["symbol"] for w in wl],
                             "groups": {w["symbol"]: w["grp"] for w in wl}}, config)
    finally:
        conn.close()
