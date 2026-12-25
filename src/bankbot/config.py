"""Runtime settings, read from environment variables or a .env file."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BANKBOT_", env_file=".env", extra="ignore")

    # OpenAI-compatible endpoint (vLLM, Groq, OpenAI, Ollama...)
    llm_base_url: str = "http://localhost:8000/v1"
    llm_api_key: str = "EMPTY"
    llm_model: str = "bankbot-qwen2.5-1.5b"
    temperature: float = 0.0
    max_tokens: int = 512

    # Agent
    max_steps: int = 4

    # RAG
    kb_dir: Path = REPO_ROOT / "data" / "kb"
    retriever: str = "bm25"  # bm25 | dense | hybrid
    dense_model: str = "intfloat/multilingual-e5-small"
    top_k: int = 3


def get_settings() -> Settings:
    return Settings()
