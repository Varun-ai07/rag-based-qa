"""Generation: prompt context, citations, and the offline extractive stub."""

from __future__ import annotations

import pytest

from ragqa.chunking import Chunk
from ragqa.generation import (
    NOT_FOUND,
    ExtractiveGenerator,
    build_context,
    build_generator,
    citations_for,
)
from ragqa.store import SearchHit


def _hit(text: str, chunk_id: str = "doc.md#0000", score: float = 0.5) -> SearchHit:
    chunk = Chunk(
        id=chunk_id,
        text=text,
        source="doc.md",
        section="Vector storage",
        chunk_index=0,
        start=0,
        end=len(text),
    )
    return SearchHit(chunk=chunk, score=score)


def test_context_numbers_hits_and_shows_provenance() -> None:
    context = build_context([_hit("first body"), _hit("second body", chunk_id="doc.md#0001")])
    assert context.startswith("[1] doc.md (Vector storage)")
    assert "[2] doc.md (Vector storage)" in context


def test_context_respects_the_character_budget() -> None:
    hits = [_hit("x" * 500, chunk_id=f"doc.md#{index:04d}") for index in range(10)]
    assert len(build_context(hits, max_chars=600)) < 1200


def test_citations_are_numbered_like_the_context() -> None:
    citations = citations_for([_hit("a"), _hit("b", chunk_id="doc.md#0001")])
    assert [citation.number for citation in citations] == [1, 2]
    assert citations[1].chunk_id == "doc.md#0001"


def test_extractive_stub_answers_from_context() -> None:
    hits = [_hit("Chunks are stored in FAISS with an inner-product index over normalised vectors.")]
    answer = ExtractiveGenerator().generate("Where are chunks stored?", hits)
    assert "FAISS" in answer.text
    assert answer.provider == "extractive-stub"
    assert answer.citations


def test_extractive_stub_admits_it_does_not_know() -> None:
    answer = ExtractiveGenerator().generate(
        "What is the capital of Peru?", [_hit("FAISS stores vectors.")]
    )
    assert answer.text == NOT_FOUND


def test_no_hits_means_no_answer() -> None:
    answer = ExtractiveGenerator().generate("anything", [])
    assert answer.text == NOT_FOUND
    assert answer.citations == ()


def test_unknown_provider_is_rejected() -> None:
    with pytest.raises(ValueError):
        build_generator("gpt5", model="x", base_url="http://localhost")
