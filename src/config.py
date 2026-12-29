"""Application configuration and environment settings."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths
    data_raw_dir: Path = ROOT_DIR / "data" / "raw"
    data_processed_dir: Path = ROOT_DIR / "data" / "processed"
    data_eval_dir: Path = ROOT_DIR / "data" / "eval"

    # Chunking
    chunk_strategy: Literal["fixed", "recursive", "hierarchical"] = "hierarchical"
    chunk_size: int = 600
    chunk_overlap: int = 100
    min_chunk_chars: int = 30

    # Embeddings & Vector Store
    embedding_provider: Literal["auto", "openai", "gemini", "huggingface", "local"] = "auto"
    openai_embedding_model: str = "text-embedding-3-small"
    gemini_embedding_model: str = "models/text-embedding-004"
    huggingface_embedding_model: str = "BAAI/bge-small-en-v1.5"

    index_backend: Literal["auto", "qdrant", "local"] = "auto"
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_collection: str = "agentic_crag_docs"

    # LLM & Fallback Keys
    openai_api_key: str | None = None
    google_api_key: str | None = None
    anthropic_api_key: str | None = None
    tavily_api_key: str | None = None


settings = Settings()
