"""Retrieval quality evaluation.

The notebooks had none: an answer was judged by reading it. This module scores
retrieval against a labelled set, so a chunking or embedding change can be
measured instead of guessed at.

A case labels relevant chunks by source file and, optionally, a substring the
chunk must contain. Substring labelling survives re-chunking: chunk boundaries
move when ``chunk_size`` changes, but the text that answers the question does
not. Relevance is computed against the whole index, which makes ``recall@k``
exact rather than a guess at how many relevant chunks exist.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ragqa.chunking import Chunk
from ragqa.logging_setup import get_logger, log_event
from ragqa.retrieval import Retriever

logger = get_logger(__name__)


class DatasetError(ValueError):
    """The evaluation dataset is missing, malformed, or has an unlabelled case."""


@dataclass(frozen=True, slots=True)
class RetrievalCase:
    question: str
    relevant_sources: tuple[str, ...] = ()
    must_contain: str | None = None
    note: str | None = None

    def __post_init__(self) -> None:
        if not self.question.strip():
            msg = "evaluation case has an empty question"
            raise DatasetError(msg)
        if not self.relevant_sources and not self.must_contain:
            msg = f"case {self.question!r} labels nothing: give relevant_sources or must_contain"
            raise DatasetError(msg)

    def matches(self, chunk: Chunk) -> bool:
        if self.relevant_sources and not any(
            chunk.source == source or chunk.source.endswith(source)
            for source in self.relevant_sources
        ):
            return False
        return not (self.must_contain and self.must_contain.lower() not in chunk.text.lower())


@dataclass(frozen=True, slots=True)
class CaseResult:
    question: str
    relevant_total: int
    retrieved: list[str]
    first_relevant_rank: int | None
    hit: bool
    recall: float
    reciprocal_rank: float
    ndcg: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "relevant_total": self.relevant_total,
            "retrieved": self.retrieved,
            "first_relevant_rank": self.first_relevant_rank,
            "hit": self.hit,
            "recall": round(self.recall, 4),
            "reciprocal_rank": round(self.reciprocal_rank, 4),
            "ndcg": round(self.ndcg, 4),
        }


@dataclass(frozen=True, slots=True)
class EvalReport:
    k: int
    cases: list[CaseResult]
    metrics: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "metrics": {key: round(value, 4) for key, value in self.metrics.items()},
            "cases": [case.to_dict() for case in self.cases],
        }


def load_dataset(path: Path) -> list[RetrievalCase]:
    """Read a JSONL dataset: one ``{question, relevant_sources, must_contain}`` per line."""
    path = Path(path)
    if not path.is_file():
        msg = f"no evaluation dataset at {path}"
        raise DatasetError(msg)
    cases: list[RetrievalCase] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as error:
            msg = f"{path}:{number} is not valid JSON: {error}"
            raise DatasetError(msg) from error
        if not isinstance(raw, dict):
            msg = f"{path}:{number} must be a JSON object"
            raise DatasetError(msg)
        sources = raw.get("relevant_sources") or []
        if isinstance(sources, str):
            sources = [sources]
        cases.append(
            RetrievalCase(
                question=str(raw.get("question", "")),
                relevant_sources=tuple(str(source) for source in sources),
                must_contain=raw.get("must_contain"),
                note=raw.get("note"),
            )
        )
    if not cases:
        msg = f"{path} contains no evaluation cases"
        raise DatasetError(msg)
    log_event(logger, "eval.dataset_loaded", path=str(path), cases=len(cases))
    return cases


def _ndcg(ranks: list[int], relevant_total: int, k: int) -> float:
    if not ranks:
        return 0.0
    dcg = sum(1.0 / math.log2(rank + 1) for rank in ranks if rank <= k)
    ideal = sum(1.0 / math.log2(position + 1) for position in range(1, min(relevant_total, k) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate(retriever: Retriever, cases: list[RetrievalCase], k: int = 4) -> EvalReport:
    """Score retrieval for every case and aggregate hit@k, recall@k, MRR@k and nDCG@k."""
    corpus: list[Chunk] = retriever.store.chunks
    results: list[CaseResult] = []
    for case in cases:
        relevant_ids = {chunk.id for chunk in corpus if case.matches(chunk)}
        hits = retriever.retrieve(case.question, k=k)
        retrieved = [hit.chunk.id for hit in hits]
        ranks = [
            position
            for position, chunk_id in enumerate(retrieved, start=1)
            if chunk_id in relevant_ids
        ]
        first = ranks[0] if ranks else None
        found = len({chunk_id for chunk_id in retrieved if chunk_id in relevant_ids})
        results.append(
            CaseResult(
                question=case.question,
                relevant_total=len(relevant_ids),
                retrieved=retrieved,
                first_relevant_rank=first,
                hit=first is not None,
                recall=found / len(relevant_ids) if relevant_ids else 0.0,
                reciprocal_rank=1.0 / first if first else 0.0,
                ndcg=_ndcg(ranks, len(relevant_ids), k),
            )
        )
    total = len(results)
    metrics = {
        f"hit@{k}": sum(1 for result in results if result.hit) / total,
        f"recall@{k}": sum(result.recall for result in results) / total,
        f"mrr@{k}": sum(result.reciprocal_rank for result in results) / total,
        f"ndcg@{k}": sum(result.ndcg for result in results) / total,
        "cases": float(total),
        "mean_relevant_chunks": sum(result.relevant_total for result in results) / total,
    }
    log_event(logger, "eval.done", k=k, cases=total, metrics=metrics)
    return EvalReport(k=k, cases=results, metrics=metrics)
