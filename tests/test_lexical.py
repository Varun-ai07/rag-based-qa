"""Lexical retrieval and hybrid fusion."""

from __future__ import annotations

import pytest

from ragqa.chunking import Chunk
from ragqa.embeddings import HashingEmbeddings
from ragqa.retrieval import LexicalIndex, Retriever
from ragqa.store import FaissStore

TEXTS = [
    "The loader class used for text files is TextLoader.",
    "Chunks are stored in FAISS with an inner-product index.",
    "Evaluation reports hit rate and mean reciprocal rank.",
]


def _chunks() -> list[Chunk]:
    return [
        Chunk(
            id=f"doc.md#{index:04d}",
            text=text,
            source="doc.md",
            section="s",
            chunk_index=index,
            start=0,
            end=len(text),
        )
        for index, text in enumerate(TEXTS)
    ]


def _retriever(lexical_weight: float = 0.2) -> Retriever:
    embedder = HashingEmbeddings(dimensions=512)
    chunks = _chunks()
    store = FaissStore.build(chunks, embedder.embed_documents([chunk.text for chunk in chunks]))
    return Retriever(store, embedder, top_k=3, lexical_weight=lexical_weight)


def test_lexical_index_finds_an_exact_identifier() -> None:
    hits = LexicalIndex(_chunks()).search("TextLoader", k=1)
    assert hits
    assert hits[0][0] == 0


def test_lexical_index_returns_nothing_for_unknown_terms() -> None:
    assert LexicalIndex(_chunks()).search("kubernetes", k=3) == []


def test_lexical_index_rejects_an_empty_corpus() -> None:
    with pytest.raises(ValueError):
        LexicalIndex([])


def test_hybrid_keeps_the_exact_token_hit_in_the_top_k() -> None:
    hits = _retriever().retrieve("which loader handles text files?")
    assert hits[0].chunk.id == "doc.md#0000"
    assert hits[0].lexical_score > 0


def test_vector_only_mode_leaves_lexical_scores_at_zero() -> None:
    hits = _retriever(lexical_weight=0.0).retrieve("TextLoader")
    assert hits
    assert all(hit.lexical_score == 0.0 for hit in hits)
    assert hits[0].vector_score == pytest.approx(hits[0].score)


def test_hits_expose_both_component_scores() -> None:
    hit = _retriever().retrieve("evaluation metrics")[0]
    assert hit.vector_score > 0
    assert hit.lexical_score > 0
    assert 0.0 <= hit.score <= 1.0


def test_invalid_lexical_weight_is_rejected() -> None:
    with pytest.raises(ValueError):
        _retriever(lexical_weight=1.5)


def test_min_score_applies_to_the_vector_component() -> None:
    embedder = HashingEmbeddings(dimensions=512)
    chunks = _chunks()
    store = FaissStore.build(chunks, embedder.embed_documents([chunk.text for chunk in chunks]))
    strict = Retriever(store, embedder, top_k=3, lexical_weight=0.2, min_score=0.999)
    assert strict.retrieve("TextLoader") == []
    loose = Retriever(store, embedder, top_k=3, lexical_weight=0.2, min_score=0.0)
    assert len(loose.retrieve("TextLoader")) == 3
