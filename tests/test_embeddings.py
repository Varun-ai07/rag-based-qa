"""Embeddings: determinism, normalisation, and the offline stub's limits."""

from __future__ import annotations

import math

from ragqa.config import Settings
from ragqa.embeddings import HashingEmbeddings, build_embedder, embedder_label, tokenize


def test_vectors_are_deterministic() -> None:
    embedder = HashingEmbeddings(dimensions=64)
    first = embedder.embed_query("retrieval augmented generation")
    second = HashingEmbeddings(dimensions=64).embed_query("retrieval augmented generation")
    assert first == second


def test_vectors_are_unit_length() -> None:
    embedder = HashingEmbeddings(dimensions=128)
    vector = embedder.embed_query("faiss inner product index")
    assert math.isclose(math.sqrt(sum(value * value for value in vector)), 1.0, rel_tol=1e-9)


def test_dimensions_match_configuration() -> None:
    assert len(HashingEmbeddings(dimensions=32).embed_query("x y z")) == 32
    assert len(HashingEmbeddings(dimensions=32).embed_documents(["a", "b"])) == 2


def test_empty_text_yields_zero_vector() -> None:
    assert set(HashingEmbeddings(dimensions=32).embed_query("")) == {0.0}


def test_similar_text_scores_higher_than_unrelated_text() -> None:
    embedder = HashingEmbeddings(dimensions=512)
    query = embedder.embed_query("faiss vector index")

    def cosine(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=True))

    related = cosine(
        query, embedder.embed_query("chunks are stored in FAISS with an inner-product index")
    )
    unrelated = cosine(query, embedder.embed_query("the local model server listens on port 11434"))
    assert related > unrelated


def test_tokenize_drops_stopwords() -> None:
    assert tokenize("What is the vector database?") == ["vector", "database"]


def test_tokenize_splits_identifiers_and_folds_plurals() -> None:
    assert tokenize('OllamaEmbeddings(model="nomic-embed-text")') == [
        "ollama",
        "embedding",
        "model",
        "nomic",
        "embed",
        "text",
    ]
    assert tokenize("persist_directory = 'db'") == ["persist", "directory", "db"]
    assert tokenize("embeddings") == ["embedding"]
    assert tokenize("class") == ["class"]


def test_build_embedder_and_label() -> None:
    settings = Settings(_env_file=None, embedding_provider="hashing", hashing_dimensions=64)
    embedder = build_embedder(settings)
    assert embedder_label(embedder) == "hashing:64"


def test_hashing_embedder_rejects_tiny_dimensions() -> None:
    import pytest

    with pytest.raises(ValueError):
        HashingEmbeddings(dimensions=4)
