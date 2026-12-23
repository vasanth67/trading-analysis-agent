"""Command line entry point:  python -m agent.cli <command>"""

from __future__ import annotations

import argparse
import json
import logging

from agent import store


def cmd_report(args):
    from agent.daily_graph import run_daily

    run_daily(fresh=args.fresh)
    r = store.get_report()
    print(f"\n=== {r['day']} ===\n{r['overview']}\n")
    for s, row in sorted(r["data"]["rows"].items(), key=lambda x: -(x[1]["score"] or 0)):
        print(f"{row['score'] if row['score'] is not None else 'n/a':>5}  {s:12s} {row['label']:15s} {row['note']}")
    if r["data"]["watch"]:
        print("\nWatch:\n" + "\n".join(f"  - {w}" for w in r["data"]["watch"]))
    print(f"\n{r['data']['disclaimer']}")


def cmd_scan(args):
    from agent.scan import scan

    for a in scan():
        print(f"[{a['severity']:7s}] {a['symbol']:12s} {a['message']}")


def cmd_alerts(args):
    for a in store.alerts(args.limit, unseen_only=args.unseen):
        print(f"{a['created_at']}  {'•' if not a['seen'] else ' '} [{a['severity']:7s}] {a['symbol']:12s} {a['message']}")
    if args.read:
        store.mark_seen()


def cmd_watch(args):
    if args.action == "add":
        from agent.analysis import data

        for s in args.symbols:
            if data.history(s, "1mo").empty:
                print(f"{s}: no price data on Yahoo Finance, not added")
                continue
            store.add_symbol(s, args.group)
            print(f"added {s}")
    elif args.action == "remove":
        for s in args.symbols:
            print(f"{'removed' if store.remove_symbol(s) else 'not on the list:'} {s}")
    for w in store.watchlist():
        print(f"  {w['grp']:16s} {w['symbol']}")


def cmd_backtest(args):
    from agent.analysis import backtest, data
    from agent.scan import periods_per_year

    df = data.history(args.symbol, args.period)
    if df.empty:
        raise SystemExit(f"No price data for {args.symbol}")
    params = json.loads(args.params) if args.params else {}
    r = backtest.run(df, args.strategy, params, args.fee_bps, periods_per_year(data.asset_class(args.symbol)))
    print(f"{args.symbol} · {r['label']} {r['params']} · {r['start']} → {r['end']} ({r['bars']} bars, fee {r['fee_bps']} bps)")
    for k, name in [("total_return", "Total return %"), ("buy_hold_return", "Buy & hold %"), ("cagr", "CAGR %"),
                    ("max_drawdown", "Max drawdown %"), ("buy_hold_max_drawdown", "Buy & hold drawdown %"),
                    ("sharpe", "Sharpe"), ("trades", "Trades"), ("win_rate", "Win rate %"), ("exposure", "Time in market %")]:
        print(f"  {name:22s} {r[k]}")


def cmd_snapshot(args):
    """Copy the latest report, analyses and alerts to hosted/agent.db for the public deploy."""
    import sqlite3

    from agent.config import ROOT, settings

    if not store.get_report():
        raise SystemExit("No report yet: run `python -m agent.cli report` first.")
    out = ROOT / "hosted" / "agent.db"
    out.parent.mkdir(exist_ok=True)
    out.unlink(missing_ok=True)
    src, dst = sqlite3.connect(settings.db_path), sqlite3.connect(out)
    src.backup(dst)
    for sym, raw in dst.execute("SELECT symbol, data FROM analyses").fetchall():
        a = json.loads(raw)
        for n in a.get("news") or []:
            n.pop("summary", None)  # publish headlines + links, not the publishers' text
        dst.execute("UPDATE analyses SET data = ? WHERE symbol = ?", (json.dumps(a), sym))
    dst.execute("DELETE FROM kv WHERE k LIKE 'thread:%' OR k IN ('report_failed', 'last_scan')")
    dst.commit()
    dst.execute("VACUUM")
    dst.close()
    src.close()
    print(f"Wrote {out.relative_to(ROOT)}. Commit and deploy it to update the public site.")


def cmd_web(args):
    import uvicorn

    print(f"Dashboard: http://{args.host}:{args.port}")
    uvicorn.run("agent.web.server:app", host=args.host, port=args.port, log_level="warning")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "yfinance", "peewee"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    p = argparse.ArgumentParser(prog="agent", description="Trading analysis agent")
    sub = p.add_subparsers(required=True)

    r = sub.add_parser("report", help="run (or resume) today's full analysis + report")
    r.add_argument("--fresh", action="store_true", help="start over even if today's report exists")
    r.set_defaults(fn=cmd_report)

    sub.add_parser("scan", help="refresh prices and check alert rules (no LLM)").set_defaults(fn=cmd_scan)

    a = sub.add_parser("alerts", help="list alerts")
    a.add_argument("--limit", type=int, default=30)
    a.add_argument("--unseen", action="store_true")
    a.add_argument("--read", action="store_true", help="mark all as read")
    a.set_defaults(fn=cmd_alerts)

    w = sub.add_parser("watch", help="show, add or remove watchlist tickers (Yahoo symbols)")
    w.add_argument("action", nargs="?", choices=["list", "add", "remove"], default="list")
    w.add_argument("symbols", nargs="*")
    w.add_argument("--group", default="custom")
    w.set_defaults(fn=cmd_watch)

    b = sub.add_parser("backtest", help="backtest a strategy on one ticker")
    b.add_argument("symbol")
    b.add_argument("--strategy", default="sma_cross", choices=["sma_cross", "rsi_reversion", "macd", "breakout"])
    b.add_argument("--params", help='JSON, e.g. \'{"fast": 20, "slow": 50}\'')
    b.add_argument("--period", default="5y")
    b.add_argument("--fee-bps", type=float, default=10)
    b.set_defaults(fn=cmd_backtest)

    sub.add_parser("snapshot", help="save the latest report for the public site").set_defaults(fn=cmd_snapshot)

    v = sub.add_parser("web", help="open the dashboard (also runs the daily report + alert scans)")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8090)
    v.set_defaults(fn=cmd_web)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
