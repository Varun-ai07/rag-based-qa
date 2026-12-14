"""Configuration, read from the environment (and an optional .env file).

Every setting is prefixed with ``RAGQA_``; see ``.env.example`` for the full list.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

EmbeddingProvider = Literal["ollama", "hashing"]
LlmProvider = Literal["ollama", "extractive"]
LogFormat = Literal["text", "json"]


class Settings(BaseSettings):
    """Runtime configuration.

    ``ollama`` is the real provider: it talks to a local Ollama server for both
    embeddings (``nomic-embed-text``) and generation (``llama3.2``), exactly as
    the original notebooks did. ``hashing``/``extractive`` are offline stand-ins
    used by the test suite and by the offline demo; they need no server.
    """

    model_config = SettingsConfigDict(
        env_prefix="RAGQA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Providers
    embedding_provider: EmbeddingProvider = "ollama"
    llm_provider: LlmProvider = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_embed_model: str = "nomic-embed-text"
    ollama_llm_model: str = "llama3.2"
    # Task prefixes. ``nomic-embed-text`` is trained with "search_document: " and
    # "search_query: "; measured on this repository they made no reliable
    # difference, so they are off unless set here.
    embed_document_prefix: str = ""
    embed_query_prefix: str = ""
    # Weight of BM25 in the hybrid score. 0 disables lexical retrieval.
    lexical_weight: float = Field(default=0.2, ge=0.0, le=1.0)
    # Hashing embedder (offline stub)
    hashing_dimensions: int = Field(default=2048, ge=16, le=8192)

    # Chunking
    chunk_size: int = Field(default=800, ge=100)
    chunk_overlap: int = Field(default=120, ge=0)

    # Retrieval
    top_k: int = Field(default=4, ge=1, le=50)
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    max_context_chars: int = Field(default=6000, ge=200)

    # Paths and logging
    index_dir: Path = Path("index")
    log_level: str = "WARNING"
    log_format: LogFormat = "text"

    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_below_size(cls, value: int, info: object) -> int:
        data = getattr(info, "data", {})
        chunk_size = data.get("chunk_size", 800)
        if value >= chunk_size:
            msg = f"chunk_overlap ({value}) must be smaller than chunk_size ({chunk_size})"
            raise ValueError(msg)
        return value

    @field_validator("log_level")
    @classmethod
    def _known_level(cls, value: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = value.upper()
        if upper not in allowed:
            msg = f"log_level must be one of {sorted(allowed)}, got {value!r}"
            raise ValueError(msg)
        return upper
