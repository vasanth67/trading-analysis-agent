import numpy as np

from agent.analysis import indicators, signals
from agent.config import alert_rules


def test_rsi_extremes(prices):
    up = indicators.add(prices(np.linspace(100, 200, 60)))
    down = indicators.add(prices(np.linspace(200, 100, 60)))
    assert up["rsi"].iloc[-1] == 100
    assert down["rsi"].iloc[-1] < 1


def test_rsi_matches_wilder_reference(prices):
    # alternating +1/-1 moves -> average gain == average loss -> RSI 50
    closes = 100 + np.tile([0, 1], 50)
    r = indicators.add(prices(closes))["rsi"].iloc[-1]
    assert 45 < r < 55


def test_summary_uptrend_scores_bullish(prices):
    df = indicators.add(prices(np.linspace(100, 300, 300) + np.sin(np.arange(300)) * 2))
    s = indicators.summarize(df)
    assert s["trend"] == "uptrend"
    assert s["sma50"] > s["sma200"]
    score, reasons = signals.technical_score(s)
    assert score >= 40 and signals.label(score).endswith("bullish")
    assert any("200-day" in r for r in reasons)


def test_summary_downtrend_scores_bearish(prices):
    df = indicators.add(prices(np.linspace(300, 100, 300) + np.sin(np.arange(300)) * 2))
    score, reasons = signals.technical_score(indicators.summarize(df))
    assert score <= -15 and "bearish" in signals.label(score).lower()
    assert any("oversold" in r for r in reasons)  # oversold RSI softens a falling trend


def test_short_history_has_no_200_day(prices):
    s = indicators.summarize(indicators.add(prices(np.linspace(100, 110, 60))))
    assert s["sma200"] is None and s["trend"] == "uptrend"


def test_alerts_golden_cross_and_52w_high(prices):
    # long decline, then a strong rally -> 50-day crosses above 200-day at some bar
    closes = np.concatenate([np.linspace(200, 100, 250), np.linspace(100, 260, 150)])
    df = indicators.add(prices(closes))
    cross_day = next(i for i in range(201, len(df)) if df["sma50"].iloc[i] > df["sma200"].iloc[i]
                     and df["sma50"].iloc[i - 1] <= df["sma200"].iloc[i - 1])
    kinds = {a["kind"] for a in signals.detect_alerts("X", df.iloc[: cross_day + 1], "equity", alert_rules())}
    assert "golden_cross" in kinds
    closes[-1] *= 1.05  # close above every prior high
    df = indicators.add(prices(closes))
    kinds_end = {a["kind"] for a in signals.detect_alerts("X", df, "equity", alert_rules())}
    assert "high_52w" in kinds_end


def test_alerts_big_move_and_volume_spike(prices):
    closes = np.full(60, 100.0)
    closes[-1] = 92  # -8 %
    vol = np.full(60, 1000.0)
    vol[-1] = 5000
    a = signals.detect_alerts("X", indicators.add(prices(closes, vol)), "equity", alert_rules())
    kinds = {x["kind"]: x for x in a}
    assert kinds["big_move"]["severity"] == "bearish"
    assert kinds["volume_spike"]["severity"] == "bearish"
    # crypto threshold is wider: a 4 % move isn't "big"
    closes[-1] = 96
    assert "big_move" not in {x["kind"] for x in signals.detect_alerts("X", indicators.add(prices(closes)), "crypto", alert_rules())}


def test_rsi_cross_fires_only_on_the_crossing_bar(prices):
    closes = np.concatenate([np.full(40, 100.0) + np.tile([0, 0.5], 20), np.linspace(100, 80, 8)])
    df = indicators.add(prices(closes))
    fired = [i for i in range(30, len(df)) if "rsi_oversold" in
             {a["kind"] for a in signals.detect_alerts("X", df.iloc[: i + 1], "equity", alert_rules())}]
    assert len(fired) == 1
