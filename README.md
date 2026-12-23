# 📈 Trading Analysis Agent

> **A market analyst that runs on a laptop, and the whole stack costs ₹0.**
> Same stack as the Faceless Channel Agent: LangGraph, SQLite, Ollama (or Gemini's free tier), FastAPI.

Every morning it pulls prices for the whole watchlist: NSE/BSE, US stocks, crypto, forex and
commodities. It computes the technicals, reads the week's news for each ticker, scores the
fundamentals and writes a short pre-market brief. During the day it re-checks every ticker
every 15 minutes and posts alerts to the dashboard: RSI extremes, MACD crosses, golden/death
crosses, 52-week breakouts, volume spikes, big moves, earnings coming up and bad news.

**Analysis only.** It never places trades and it doesn't tell you to buy or sell. It shows
signals and levels, and you make the call. Not investment advice.

## Architecture

### 1. Daily report graph (`agent/daily_graph.py`), runs at `REPORT_TIME`

```mermaid
flowchart LR
    S([schedule / Run button]) --> I[fetch_info<br/>name, asset class,<br/>fundamentals, earnings date]
    I --> T[technicals<br/>RSI, MACD, SMA 50/200,<br/>Bollinger, ATR, levels]
    T --> N[news_sentiment<br/>Yahoo + Google News RSS<br/>LLM rates headlines]
    N --> SC[score_and_alert<br/>combined score,<br/>alerts → SQLite]
    SC --> R[write_report<br/>LLM brief from the numbers<br/>rule-based if LLM is down]
    R --> SV[(save report)]
```

Every node is checkpointed in `data/checkpoints.db`. If the network drops while reading news,
the next run resumes at `news_sentiment` and doesn't download every price again.

### 2. Alert scan (`agent/scan.py`), every `ALERT_INTERVAL_MIN` minutes

Prices and technicals only, no LLM, a few seconds for the whole list. It refreshes the
dashboard and stores new alerts. An alert fires **once per ticker, rule and trading day**.

### 3. Scores: rule-based and explainable

The LLM never sets a score. Every point has a reason you can read on the dashboard.

| Part | Range | Built from |
|---|---|---|
| Technical | −100..100 | price vs 50/200-day averages, 50 vs 200 (cross regime), MACD vs signal, RSI zone, 20-day return, volume confirmation |
| Sentiment | −1..1 | LLM rates each recent headline from −2 to +2; average of the relevant ones, scaled |
| Fundamentals | −100..100 | P/E, ROE, debt/equity, revenue & earnings growth, profit margin (equities only) |
| **Combined** | −100..100 | weighted 60 / 20 / 20 (`config/watchlist.yaml`); missing parts are left out and the rest re-weighted |

Labels: ≥ 40 Strong bullish · ≥ 15 Bullish · Neutral · ≤ −15 Bearish · ≤ −40 Strong bearish.
RSI is read contrarian (oversold adds, overbought subtracts), so a stock in a steep trend
scores a bit softer than its trend alone.

### 4. Backtester (`agent/analysis/backtest.py`)

Long-only daily backtests of four rule sets: moving-average cross, RSI mean reversion, MACD
trend, channel breakout. A signal at today's close earns from tomorrow, so nothing peeks
ahead. Fees are charged on every entry and exit. Reports return, CAGR, max drawdown, Sharpe,
trades, win rate and time in market, all next to buy & hold.

## Design decisions

| Decision | Why |
|---|---|
| **Same stack as faceless-agent** | LangGraph checkpoints make a 7-minute run with a local LLM resumable; SQLite is one file; FastAPI + one HTML page is the whole dashboard. |
| **yfinance as the only price source** | One free, keyless source for `.NS`, `.BO`, US tickers, `^NSEI`, `BTC-USD`, `USDINR=X` and `GC=F`. Prices can be delayed ~15 min. |
| **Indicators in plain pandas** | Ten short formulas, unit-tested; no TA library to install. |
| **LLM writes words, code computes numbers** | A 7B model can't be trusted with arithmetic. It only reads headlines and writes the brief around the computed table. |
| **Everything fails soft** | A dead ticker, a news feed error or Ollama being down is logged and skipped; the report still comes out (rule-based if needed). |
| **Scheduler inside the dashboard** | Alerts are shown on the dashboard, so the dashboard process runs the schedule. Cron works too (below). |

## Setup

```bash
git clone https://github.com/vasanth67/trading-analysis-agent.git
cd trading-analysis-agent
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-local.txt
cp .env.example .env            # optional: everything works with the defaults
ollama pull qwen2.5:7b          # the same model faceless-agent uses
python -m agent.cli web         # http://127.0.0.1:8090
```

## Commands

```bash
python -m agent.cli web                         # dashboard + schedule
python -m agent.cli report [--fresh]            # run (or resume) today's report; --fresh redoes it
python -m agent.cli scan                        # one alert scan
python -m agent.cli alerts [--unseen] [--read]
python -m agent.cli watch add TCS.NS ITC.NS --group india
python -m agent.cli watch remove ^GSPC
python -m agent.cli backtest RELIANCE.NS --strategy rsi_reversion --params '{"low": 25, "high": 75}' --period 10y
```

Without the dashboard running, schedule with cron instead (`SCHEDULER=off` in `.env`):

```cron
30 8 * * 1-5   cd /path/to/trading-agent && .venv/bin/python -m agent.cli report >> data/cron.log 2>&1
*/15 9-16 * * 1-5 cd /path/to/trading-agent && .venv/bin/python -m agent.cli scan >> data/cron.log 2>&1
```

## Public deployment (Vercel)

The hosted site is a **read-only** version of the same dashboard (`api/index.py`):

| | Local | Vercel |
|---|---|---|
| Prices, technicals, alerts, backtests | live | live, refreshed at most every 15 min |
| Report, news sentiment, fundamentals | generated on schedule | the last published snapshot |
| Edit watchlist, run reports | yes | no |

Vercel has no Ollama, no long-running process and no permanent disk, so the report is
written locally and published as a snapshot:

```bash
python -m agent.cli report      # write today's report
python -m agent.cli snapshot    # save it to hosted/agent.db
git add hosted && git commit -m "Update report" && git push
vercel deploy --prod
```

`requirements.txt` holds only what the hosted site needs; `requirements-local.txt` adds
LangGraph, the LLM clients and pytest.

## Testing

```bash
pytest
```

Runs offline (synthetic prices, fake news and LLM): RSI against Wilder's formula, trend and
score direction, each alert rule firing only on its crossing bar, crypto's wider big-move
threshold, fundamentals and combined-score re-weighting, backtests (no look-ahead, fees, open
trades), the whole graph, the rule-based fallback when the LLM is down, **resuming after a
failure without re-downloading prices**, alerts firing once per day, and the web API.

## Layout

| Path | What it does |
|---|---|
| `agent/daily_graph.py` | Daily LangGraph: info → technicals → news → score + alerts → report → save |
| `agent/scan.py` | Per-ticker technicals and the intraday alert scan |
| `agent/analysis/data.py` | Yahoo Finance prices, info, news; Google News RSS |
| `agent/analysis/indicators.py` | RSI, MACD, SMAs, Bollinger, ATR, levels, chart series |
| `agent/analysis/signals.py` | Scores, labels and alert rules |
| `agent/analysis/sentiment.py` | LLM headline sentiment |
| `agent/analysis/backtest.py` | Strategies and backtest metrics |
| `agent/web/` | Dashboard (FastAPI + one HTML page) and the scheduler |
| `api/index.py`, `vercel.json`, `hosted/` | Vercel entry point, config and the published snapshot |
| `config/watchlist.yaml` | Seed watchlist, alert thresholds, score weights |
