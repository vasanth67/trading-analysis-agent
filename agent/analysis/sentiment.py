"""News sentiment per ticker, read by the LLM from real headlines."""

from __future__ import annotations

import logging
import re

from pydantic import BaseModel, Field

log = logging.getLogger("agent.sentiment")


class HeadlineView(BaseModel):
    index: int = Field(description="number of the headline in the list")
    score: int = Field(description="-2 very negative, -1 negative, 0 neutral, 1 positive, 2 very positive for the asset's price")
    relevant: bool = Field(description="false if the headline is not really about this asset")


class Sentiment(BaseModel):
    headlines: list[HeadlineView]
    summary: str = Field(description="one sentence: what the news says about this asset right now, naming the events, never headline numbers")


PROMPT = """You are a markets analyst. Rate how each headline affects the price of {name} ({symbol}).
Judge only what the headline says; ignore headlines about other companies or assets (relevant=false).
Score each headline -2, -1, 0, 1 or 2. In the summary, name the events; never write "headline 1" or similar.

{lines}
"""


def analyze(symbol: str, name: str, items: list[dict], llm=None) -> dict | None:
    """Returns {score, summary, n} or None when there is no news or the LLM is unavailable."""
    if not items:
        return None
    lines = "\n".join(f"{i}. {it['title']}" + (f" — {it['summary'][:160]}" if it.get("summary") else "")
                      for i, it in enumerate(items, 1))
    try:
        if llm is None:
            from agent.llm import structured
            llm = structured(Sentiment)
        prompt = PROMPT.format(name=name, symbol=symbol, lines=lines)
        try:
            res: Sentiment = llm.invoke(prompt)
        except Exception:  # small local models sometimes break the JSON once; one retry
            res = llm.invoke(prompt)
    except Exception as e:
        log.warning("%s: sentiment skipped (LLM unavailable: %s)", symbol, type(e).__name__)
        return None
    views = [v for v in res.headlines if v.relevant and 1 <= v.index <= len(items)]
    scores = [max(-2, min(2, v.score)) / 2 for v in views]  # small models overshoot; clamp, -1..1
    for v, s in zip(views, scores):
        items[v.index - 1]["sentiment"] = round(s, 2)
    summary = clean(res.summary)
    if not views:
        return {"score": None, "summary": summary, "n": 0}
    return {"score": round(sum(scores) / len(scores), 2), "summary": summary, "n": len(views)}


_ORD = r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d+(?:st|nd|rd|th))"
_HEADLINE_REF = re.compile(
    r"\b(?:the\s+)?(?:headlines?\s+\d+(?:\s*(?:,|and|&)\s*\d+)*|" + _ORD + r"(?:\s*(?:,|and|&)\s*" + _ORD + r")*\s+headlines?)\s*",
    re.I)


def clean(text: str) -> str:
    """Drop "Headline 5 ..." references: the reader never sees the numbered list."""
    out = _HEADLINE_REF.sub("the news ", text).replace("the news the news", "the news")
    out = re.sub(r"\s+([.,;:!?])", r"\1", re.sub(r"\s{2,}", " ", out)).strip()
    sentences = [x[:1].upper() + x[1:] for x in re.split(r"(?<=[.!?])\s+", out)]
    return " ".join(sentences[:2])
