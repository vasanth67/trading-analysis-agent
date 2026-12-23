"""Vercel entry point: the dashboard in read-only hosted mode.

Vercel has no Ollama, no long-running process and no persistent disk. So the last local
report ships with the code (hosted/agent.db, made by `python -m agent.cli snapshot`), is
copied to /tmp on a cold start, and prices are refreshed live on top of it.
"""

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path("/tmp/trading-agent")
DATA.mkdir(parents=True, exist_ok=True)
os.environ.update(DATA_DIR=str(DATA), HOSTED="on", SCHEDULER="off")
if not (DATA / "agent.db").exists():
    shutil.copyfile(ROOT / "hosted" / "agent.db", DATA / "agent.db")
sys.path.insert(0, str(ROOT))

import yfinance  # noqa: E402

yfinance.set_tz_cache_location(str(DATA / "yf-cache"))

from agent.web.server import app  # noqa: E402,F401
