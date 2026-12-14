"""Retriever: k, score filtering, and provenance on every hit."""

from __future__ import annotations

import pytest

from ragqa.chunking import Chunk
from ragqa.embeddings import HashingEmbeddings
from ragqa.retrieval import Retriever
from ragqa.store import FaissStore


def _retriever(top_k: int = 3, min_score: float | None = None) -> Retriever:
    embedder = HashingEmbeddings(dimensions=128)
    chunks = [
        Chunk(
            id=f"d.md#{index}",
            text=text,
            source="d.md",
            section="s",
            chunk_index=index,
            start=0,
            end=len(text),
        )
        for index, text in enumerate(
            [
                "FAISS inner product index over normalised vectors.",
                "Port 11434 is the local model server.",
                "Hit rate and reciprocal rank score retrieval.",
            ]
        )
    ]
    store = FaissStore.build(chunks, embedder.embed_documents([chunk.text for chunk in chunks]))
    return Retriever(store, embedder, top_k=top_k, min_score=min_score)


def test_retrieve_returns_top_k() -> None:
    assert len(_retriever(top_k=2).retrieve("faiss index")) == 2


def test_hits_keep_their_provenance() -> None:
    hit = _retriever().retrieve("faiss index")[0]
    assert hit.chunk.source == "d.md"
    assert hit.chunk.id.startswith("d.md#")


def test_min_score_drops_weak_hits() -> None:
    assert len(_retriever(min_score=0.99).retrieve("faiss index")) == 0


def test_empty_question_is_rejected() -> None:
    with pytest.raises(ValueError):
        _retriever().retrieve("   ")


def test_invalid_top_k_is_rejected() -> None:
    with pytest.raises(ValueError):
        _retriever(top_k=0)
