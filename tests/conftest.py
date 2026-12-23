"""Offline fixtures: a temp data dir and synthetic price series. No network, no LLM."""

import os
import sqlite3
import tempfile

os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="trading-agent-test-")
os.environ["SCHEDULER"] = "off"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from agent.config import settings  # noqa: E402


def make_prices(closes, volume=1_000_000, start="2024-01-01"):
    closes = np.asarray(closes, dtype=float)
    idx = pd.bdate_range(start, periods=len(closes))
    vol = np.full(len(closes), volume, dtype=float) if np.isscalar(volume) else np.asarray(volume, dtype=float)
    return pd.DataFrame({"Open": closes, "High": closes * 1.01, "Low": closes * 0.99, "Close": closes, "Volume": vol}, index=idx)


@pytest.fixture
def prices():
    return make_prices


@pytest.fixture(autouse=True)
def clean_db():
    for p in (settings.db_path, settings.checkpoint_db):
        if p.exists():
            p.unlink()
    yield
