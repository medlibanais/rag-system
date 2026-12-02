"""Runtime settings, read from ``RAG_*`` environment variables or a ``.env`` file."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # Vector store
    store: Literal["qdrant", "faiss"] = "qdrant"
    qdrant_url: str | None = None  # e.g. http://localhost:6333; unset = embedded on-disk Qdrant
    qdrant_api_key: str | None = None
    collection: str = "company_docs"
    data_dir: Path = Path(".rag")

    # Chunking
    chunk_size: int = Field(800, gt=0)
    chunk_overlap: int = Field(120, ge=0)

    # Models
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str | None = "Xenova/ms-marco-MiniLM-L-6-v2"  # empty string disables
    llm_model: str = "claude-opus-5-5"
    # Each user's own key. Read from ANTHROPIC_API_KEY; the CLI asks for it when unset.
    anthropic_api_key: SecretStr | None = Field(
        None, validation_alias=AliasChoices("ANTHROPIC_API_KEY", "RAG_ANTHROPIC_API_KEY")
    )
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"

    # Retrieval
    candidates: int = Field(20, gt=0)
    top_k: int = Field(5, gt=0)
    min_score: float | None = None

    @model_validator(mode="after")
    def _check(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.top_k > self.candidates:
            raise ValueError("top_k must not exceed candidates")
        if self.reranker_model == "":
            self.reranker_model = None
        return self
