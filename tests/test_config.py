"""Configuration: env overrides, validation, and .env.example coverage."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from ragqa.config import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_defaults_are_the_original_stack() -> None:
    settings = Settings(_env_file=None)
    assert settings.embedding_provider == "ollama"
    assert settings.llm_provider == "ollama"
    assert settings.ollama_embed_model == "nomic-embed-text"
    assert settings.ollama_llm_model == "llama3.2"


def test_env_prefix_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGQA_TOP_K", "7")
    monkeypatch.setenv("RAGQA_EMBEDDING_PROVIDER", "hashing")
    monkeypatch.setenv("RAGQA_INDEX_DIR", "/tmp/some-index")
    settings = Settings(_env_file=None)
    assert settings.top_k == 7
    assert settings.embedding_provider == "hashing"
    assert str(settings.index_dir) == "/tmp/some-index"


def test_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size=200, chunk_overlap=200)


def test_unknown_provider_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, embedding_provider="openai")  # type: ignore[arg-type]


def test_log_level_is_normalised_and_validated() -> None:
    assert Settings(_env_file=None, log_level="info").log_level == "INFO"
    with pytest.raises(ValidationError):
        Settings(_env_file=None, log_level="loud")


def test_env_example_documents_every_setting() -> None:
    example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    documented = {
        line.split("=", 1)[0].strip().removeprefix("RAGQA_").lower()
        for line in example.splitlines()
        if line.strip() and not line.strip().startswith("#") and "=" in line
    }
    assert set(Settings.model_fields) == documented
