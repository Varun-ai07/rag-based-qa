"""Retrieval: vector similarity, BM25, and a hybrid of the two.

Pure vector search is good at paraphrase and bad at exact tokens: a question
about ``TextLoader`` or ``chunk_size=800`` has to find a literal identifier
buried in a notebook cell, and an embedding blurs it. BM25 has the opposite
strength. The retriever runs both over the same chunks and combines them, so a
question that names a symbol and a question that describes a concept both land.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from langchain_core.embeddings import Embeddings

from ragqa.chunking import Chunk
from ragqa.embeddings import tokenize
from ragqa.logging_setup import get_logger, log_event
from ragqa.store import FaissStore, SearchHit

logger = get_logger(__name__)


class LexicalIndex:
    """BM25 over the chunks of a store.

    Built once per retriever from the chunk texts. Corpus statistics (document
    frequency, average length) are computed at construction, so a search costs
    one pass over the query terms.
    """

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        if not chunks:
            msg = "cannot build a lexical index over zero chunks"
            raise ValueError(msg)
        self.k1 = k1
        self.b = b
        self._terms = [tokenize(chunk.text) for chunk in chunks]
        self._lengths = [len(terms) for terms in self._terms]
        self._average_length = sum(self._lengths) / len(self._lengths)
        self._counts = [Counter(terms) for terms in self._terms]
        document_frequency: Counter[str] = Counter()
        for counts in self._counts:
            document_frequency.update(counts.keys())
        total = len(chunks)
        self._idf = {
            term: math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def search(self, query: str, k: int = 4) -> list[tuple[int, float]]:
        """Return ``(chunk index, score)`` for the best ``k`` chunks."""
        terms = tokenize(query)
        if not terms:
            return []
        scores: list[float] = [0.0] * len(self._terms)
        for term in terms:
            idf = self._idf.get(term)
            if idf is None:
                continue
            for index, counts in enumerate(self._counts):
                frequency = counts.get(term)
                if not frequency:
                    continue
                length = self._lengths[index] or 1
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * length / self._average_length
                )
                scores[index] += idf * frequency * (self.k1 + 1) / denominator
        ranked = sorted(
            ((index, score) for index, score in enumerate(scores) if score > 0),
            key=lambda item: (-item[1], item[0]),
        )
        return ranked[:k]


@dataclass(frozen=True, slots=True)
class RetrieverConfig:
    top_k: int = 4
    min_score: float | None = None
    lexical_weight: float = 0.5
    candidate_multiplier: int = 4


class Retriever:
    """Retrieval over a :class:`~ragqa.store.FaissStore`."""

    def __init__(
        self,
        store: FaissStore,
        embedder: Embeddings,
        top_k: int = 4,
        min_score: float | None = None,
        lexical_weight: float = 0.5,
        candidate_multiplier: int = 4,
    ) -> None:
        if top_k < 1:
            msg = "top_k must be at least 1"
            raise ValueError(msg)
        if not 0.0 <= lexical_weight <= 1.0:
            msg = "lexical_weight must be between 0 and 1"
            raise ValueError(msg)
        self.store = store
        self.embedder = embedder
        self.top_k = top_k
        self.min_score = min_score
        self.lexical_weight = lexical_weight
        self.candidate_multiplier = max(1, candidate_multiplier)
        self._lexical: LexicalIndex | None = None
        self._by_id = {chunk.id: chunk for chunk in store.chunks}

    def _lexical_index(self) -> LexicalIndex:
        if self._lexical is None:
            self._lexical = LexicalIndex(self.store.chunks)
        return self._lexical

    def retrieve(self, question: str, k: int | None = None) -> list[SearchHit]:
        if not question.strip():
            msg = "question must not be empty"
            raise ValueError(msg)
        limit = self.top_k if k is None else k
        if limit < 1:
            msg = "k must be at least 1"
            raise ValueError(msg)
        candidates = min(len(self.store.chunks), max(limit * self.candidate_multiplier, limit))
        vector = self.embedder.embed_query(question)
        vector_hits = {hit.chunk.id: hit for hit in self.store.search(vector, k=candidates)}

        if self.lexical_weight > 0.0:
            lexical_scores = {
                self.store.chunks[index].id: score
                for index, score in self._lexical_index().search(question, k=candidates)
            }
            vector_ceiling = max((hit.score for hit in vector_hits.values()), default=0.0) or 1.0
            lexical_ceiling = max(lexical_scores.values(), default=0.0) or 1.0
            fused: list[SearchHit] = []
            for chunk_id in set(vector_hits) | set(lexical_scores):
                vector_score = vector_hits[chunk_id].score if chunk_id in vector_hits else 0.0
                lexical_score = lexical_scores.get(chunk_id, 0.0)
                score = (1.0 - self.lexical_weight) * (
                    vector_score / vector_ceiling
                ) + self.lexical_weight * (lexical_score / lexical_ceiling)
                fused.append(
                    SearchHit(
                        chunk=self._by_id[chunk_id],
                        score=score,
                        vector_score=vector_score,
                        lexical_score=lexical_score,
                    )
                )
            fused.sort(key=lambda hit: (-hit.score, hit.chunk.id))
            hits = fused
        else:
            hits = list(vector_hits.values())

        if self.min_score is not None:
            # The floor applies to the vector similarity, which is comparable
            # across queries; the fused score is a per-query ranking number.
            hits = [hit for hit in hits if hit.vector_score >= self.min_score]
        hits = hits[:limit]
        log_event(
            logger,
            "retrieval.done",
            question=question,
            k=limit,
            hits=len(hits),
            lexical_weight=self.lexical_weight,
            best_score=round(hits[0].score, 4) if hits else None,
            best_vector=round(hits[0].vector_score, 4) if hits else None,
            best_lexical=round(hits[0].lexical_score, 4) if hits else None,
        )
        return hits
