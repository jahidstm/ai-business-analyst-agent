"""Runtime configuration, semantic layer loading, and LLM factory."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]
SEMANTIC_LAYER_PATH = ROOT / "db" / "semantic_layer.yaml"


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=str(ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: Literal["gemini", "github"] = "gemini"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    github_token: str = ""
    github_model: str = "gpt-4o-mini"
    github_models_base_url: str = "https://models.github.ai/inference"

    db_backend: Literal["duckdb", "postgres"] = "duckdb"
    duckdb_path: str = str(ROOT / "data" / "retail_readonly.duckdb")

    query_timeout_ms: int = 5000
    max_rows: int = 200
    max_sql_retries: int = 2
    llm_temperature: float | None = None

    api_base_url: str = "http://localhost:8000"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()


def load_semantic_layer(path: Path = SEMANTIC_LAYER_PATH) -> dict[str, Any]:
    """Load and return db/semantic_layer.yaml as a dictionary."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping in semantic layer file: {path}")
    return data


def build_chat_model(settings: Settings | None = None) -> BaseChatModel:
    """Instantiate the configured chat model (Gemini Free Tier or GitHub Models)."""
    cfg = settings or get_settings()

    if cfg.llm_provider == "gemini":
        if not cfg.gemini_api_key or cfg.gemini_api_key.startswith("your_"):
            raise ValueError(
                "GEMINI_API_KEY is missing or still a placeholder in .env."
            )
        kwargs: dict[str, Any] = {
            "model": cfg.gemini_model,
            "google_api_key": cfg.gemini_api_key,
        }
        if cfg.llm_temperature is not None:
            kwargs["temperature"] = cfg.llm_temperature
        return ChatGoogleGenerativeAI(**kwargs)

    if cfg.llm_provider == "github":
        if not cfg.github_token or cfg.github_token.startswith("your_"):
            raise ValueError(
                "GITHUB_TOKEN is missing or still a placeholder in .env."
            )
        return ChatOpenAI(
            model=cfg.github_model,
            api_key=cfg.github_token,
            base_url=cfg.github_models_base_url,
            temperature=0.0 if cfg.llm_temperature is None else cfg.llm_temperature,
        )

    raise ValueError(f"Unsupported llm_provider: {cfg.llm_provider!r}")
