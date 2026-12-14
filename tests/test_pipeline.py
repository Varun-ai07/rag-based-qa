"""Pipeline: ingest, query, reopen, and the guard rails between them."""

from __future__ import annotations

from pathlib import Path

import pytest

from ragqa.config import Settings
from ragqa.pipeline import RagPipeline
from ragqa.store import EmbedderMismatchError


def test_ingest_writes_an_index(corpus: Path, settings: Settings) -> None:
    report = RagPipeline(settings).ingest(corpus, index_dir=settings.index_dir)
    assert report.documents == 3
    assert report.chunks >= 3
    assert report.embedder == "hashing:256"
    assert report.dimensions == 256
    assert set(report.sources) == {"docs/guide.md", "docs/notes.txt", "faq.md"}
    for name in ("manifest.json", "index.faiss", "chunks.jsonl"):
        assert (settings.index_dir / name).is_file()


def test_query_answers_from_the_index(corpus: Path, settings: Settings) -> None:
    pipeline = RagPipeline(settings)
    pipeline.ingest(corpus, index_dir=settings.index_dir)
    result = pipeline.query("Which port does the local model server use?")
    assert result.hits
    assert result.hits[0].chunk.source == "faq.md"
    assert "11434" in result.hits[0].chunk.text
    assert "11434" in result.answer.text
    assert result.answer.citations[0].source == "faq.md"
    assert result.to_dict()["retrieved"][0]["rank"] == 1


def test_index_can_be_reopened_in_a_new_process_shape(corpus: Path, settings: Settings) -> None:
    RagPipeline(settings).ingest(corpus, index_dir=settings.index_dir)
    reopened = RagPipeline.open(settings)
    result = reopened.query("Where are chunks stored?")
    assert result.hits[0].chunk.source == "docs/guide.md"


def test_embedder_mismatch_is_detected(corpus: Path, settings: Settings) -> None:
    RagPipeline(settings).ingest(corpus, index_dir=settings.index_dir)
    other = Settings(
        _env_file=None,
        embedding_provider="hashing",
        hashing_dimensions=128,
        index_dir=settings.index_dir,
    )
    with pytest.raises(EmbedderMismatchError, match="re-run"):
        RagPipeline.open(other)


def test_query_without_an_index_is_an_error(settings: Settings) -> None:
    pipeline = RagPipeline(settings)
    with pytest.raises(RuntimeError, match="no index"):
        pipeline.query("anything")


def test_ingest_of_nothing_is_an_error(tmp_path: Path, settings: Settings) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no supported documents"):
        RagPipeline(settings).ingest(empty, index_dir=settings.index_dir)


def test_chunk_overrides_are_honoured(corpus: Path, settings: Settings) -> None:
    report = RagPipeline(settings).ingest(
        corpus, index_dir=settings.index_dir, chunk_size=200, chunk_overlap=20
    )
    manifest = (settings.index_dir / "manifest.json").read_text()
    assert '"chunk_size": 200' in manifest
    assert '"chunk_overlap": 20' in manifest
    assert report.chunks > 3
