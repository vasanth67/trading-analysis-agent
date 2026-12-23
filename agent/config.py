"""Settings loaded from .env (see .env.example) and config/watchlist.yaml."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _path(name: str, default: str) -> Path:
    p = Path(_env(name, default))
    return p if p.is_absolute() else ROOT / p


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: _path("DATA_DIR", "data"))

    # LLM
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "ollama"))
    ollama_model: str = field(default_factory=lambda: _env("OLLAMA_MODEL", "qwen2.5:7b"))
    gemini_model: str = field(default_factory=lambda: _env("GEMINI_MODEL", "gemini-2.5-flash"))

    # Schedule
    report_time: str = field(default_factory=lambda: _env("REPORT_TIME", "08:30"))
    alert_interval_min: int = field(default_factory=lambda: int(_env("ALERT_INTERVAL_MIN", "15")))
    scheduler: bool = field(default_factory=lambda: _env("SCHEDULER", "on").lower() in ("on", "1", "true"))

    # Read-only public deployment (set by api/index.py on Vercel)
    hosted: bool = field(default_factory=lambda: _env("HOSTED", "off").lower() in ("on", "1", "true"))

    # Data
    history_period: str = field(default_factory=lambda: _env("HISTORY_PERIOD", "2y"))
    news_per_ticker: int = field(default_factory=lambda: int(_env("NEWS_PER_TICKER", "8")))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "agent.db"

    @property
    def checkpoint_db(self) -> Path:
        return self.data_dir / "checkpoints.db"


settings = Settings()
settings.data_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def load_config() -> dict:
    with open(ROOT / "config" / "watchlist.yaml") as f:
        return yaml.safe_load(f)


def alert_rules() -> dict:
    return load_config()["alerts"]


def weights() -> dict:
    return load_config()["weights"]
