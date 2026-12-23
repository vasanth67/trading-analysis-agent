from datetime import date

from agent.analysis import signals
from agent.config import alert_rules


def test_fundamental_score_good_and_bad():
    good = {"trailingPE": 12, "returnOnEquity": 0.25, "debtToEquity": 20, "revenueGrowth": 0.2,
            "earningsGrowth": 0.3, "profitMargins": 0.2}
    bad = {"trailingPE": -5, "returnOnEquity": 0.01, "debtToEquity": 300, "revenueGrowth": -0.1,
           "earningsGrowth": -0.4, "profitMargins": -0.05}
    assert signals.fundamental_score(good)[0] == 100
    assert signals.fundamental_score(bad)[0] == -100
    assert signals.fundamental_score({"trailingPE": 12})[0] is None  # too little data
    assert signals.fundamental_score({})[0] is None


def test_combined_score_reweights_missing_parts():
    w = {"technical": 0.6, "sentiment": 0.2, "fundamentals": 0.2}
    assert signals.combined_score(50, None, None, w) == 50          # crypto: technicals only
    assert signals.combined_score(50, -0.5, None, w) == 25          # (50*.6 - 50*.2) / .8
    assert signals.combined_score(None, None, None, w) is None
    assert signals.combined_score(100, 1.0, 100, w) == 100


def test_labels():
    assert [signals.label(x) for x in (60, 20, 0, -20, -60, None)] == \
        ["Strong bullish", "Bullish", "Neutral", "Bearish", "Strong bearish", "n/a"]


def test_event_alerts_earnings_and_negative_news():
    a = signals.event_alerts("TCS.NS", "2026-12-18", 3000, {"nextEarnings": "2026-12-22"},
                             {"score": -0.7, "summary": "Guidance cut"}, alert_rules(), today=date(2026, 12, 18))
    kinds = {x["kind"]: x for x in a}
    assert "4 days" in kinds["earnings_soon"]["message"]
    assert kinds["negative_news"]["severity"] == "bearish"
    far = signals.event_alerts("X", "d", 1, {"nextEarnings": "2027-03-01"}, {"score": 0.4}, alert_rules(), today=date(2026, 12, 18))
    assert far == []


def test_sentiment_clamps_and_cleans():
    from agent.analysis.sentiment import HeadlineView, Sentiment, analyze, clean

    class FakeLLM:
        def invoke(self, prompt):
            return Sentiment(headlines=[HeadlineView(index=1, score=3, relevant=True),
                                        HeadlineView(index=2, score=-1, relevant=True),
                                        HeadlineView(index=3, score=2, relevant=False)],
                             summary="Headlines 1 and 3 point to strong demand.")

    items = [{"title": f"t{i}"} for i in range(3)]
    r = analyze("X", "X Corp", items, FakeLLM())
    assert r["score"] == 0.25 and items[0]["sentiment"] == 1.0  # 3 clamped to 2 -> 1.0; -1 -> -0.5
    assert "Headline" not in r["summary"] and r["summary"].startswith("The news")
    assert clean("Headline 7 slightly lifts SOL.") == "The news slightly lifts SOL."
    assert clean("NVDA is hit by the second headline. The fifth and sixth headlines warn. Third. Fourth.") == \
        "NVDA is hit by the news. The news warn."
