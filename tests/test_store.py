"""FAISS store: build, search, persist, reload, and guard rails."""

from __future__ import annotations

from pathlib import Path

import pytest

from ragqa.chunking import Chunk
from ragqa.embeddings import HashingEmbeddings
from ragqa.store import EmbedderMismatchError, FaissStore, IndexFormatError


def _chunks() -> list[Chunk]:
    texts = [
        ("doc.md#0000", "FAISS stores normalised vectors in an inner-product index."),
        ("doc.md#0001", "The local model server listens on port 11434."),
        ("doc.md#0002", "Evaluation uses hit rate and mean reciprocal rank."),
    ]
    return [
        Chunk(
            id=chunk_id,
            text=text,
            source="doc.md",
            section="s",
            chunk_index=index,
            start=0,
            end=len(text),
        )
        for index, (chunk_id, text) in enumerate(texts)
    ]


def _store() -> FaissStore:
    embedder = HashingEmbeddings(dimensions=128)
    chunks = _chunks()
    return FaissStore.build(chunks, embedder.embed_documents([chunk.text for chunk in chunks]))


def test_search_ranks_the_matching_chunk_first() -> None:
    store = _store()
    hits = store.search(
        HashingEmbeddings(dimensions=128).embed_query("faiss inner product vectors"), k=2
    )
    assert hits[0].chunk.id == "doc.md#0000"
    assert len(hits) == 2
    assert hits[0].score > hits[1].score


def test_k_larger_than_index_returns_everything() -> None:
    vector = HashingEmbeddings(dimensions=128).embed_query("evaluation")
    assert len(_store().search(vector, k=10)) == 3


def test_k_below_one_is_rejected() -> None:
    vector = HashingEmbeddings(dimensions=128).embed_query("evaluation")
    with pytest.raises(ValueError):
        _store().search(vector, k=0)


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    store = _store()
    store.save(tmp_path, embedder="hashing:128", chunk_size=400, chunk_overlap=60)
    assert (tmp_path / "manifest.json").is_file()
    assert (tmp_path / "index.faiss").is_file()
    assert (tmp_path / "chunks.jsonl").is_file()

    loaded, manifest = FaissStore.load(tmp_path)
    assert len(loaded) == 3
    assert manifest["count"] == 3
    assert manifest["embedder"] == "hashing:128"
    assert manifest["format_version"] == 1
    assert manifest["chunk_size"] == 400
    assert manifest["sources"] == ["doc.md"]

    vector = HashingEmbeddings(dimensions=128).embed_query("faiss inner product vectors")
    assert [hit.chunk.id for hit in loaded.search(vector, k=2)] == [
        hit.chunk.id for hit in store.search(vector, k=2)
    ]


def test_load_without_manifest_explains_what_to_do(tmp_path: Path) -> None:
    with pytest.raises(IndexFormatError, match="ragqa ingest"):
        FaissStore.load(tmp_path)


def test_format_version_mismatch_is_rejected(tmp_path: Path) -> None:
    _store().save(tmp_path, embedder="hashing:128", chunk_size=400, chunk_overlap=60)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(manifest.read_text().replace('"format_version": 1', '"format_version": 99'))
    with pytest.raises(IndexFormatError, match="format"):
        FaissStore.load(tmp_path)


def test_query_vector_of_wrong_width_is_rejected() -> None:
    with pytest.raises(EmbedderMismatchError):
        _store().search([0.0] * 64, k=1)


def test_building_from_nothing_is_rejected() -> None:
    with pytest.raises(ValueError):
        FaissStore.build([], [])
    with pytest.raises(ValueError):
        FaissStore.build(_chunks(), [[0.0] * 8])


def test_manifest_records_the_sources(tmp_path: Path) -> None:
    _store().save(
        tmp_path,
        embedder="hashing:128",
        chunk_size=400,
        chunk_overlap=60,
        sources=["a.md", "b.md"],
    )
    _loaded, manifest = FaissStore.load(tmp_path)
    assert manifest["sources"] == ["a.md", "b.md"]
