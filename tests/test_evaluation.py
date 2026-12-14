"""Evaluation: metric maths, dataset parsing, and end-to-end scoring."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from ragqa.evaluation import (
    DatasetError,
    RetrievalCase,
    _ndcg,
    load_dataset,
)
from ragqa.pipeline import RagPipeline


@pytest.fixture
def pipeline(settings, corpus: Path) -> RagPipeline:
    pipeline = RagPipeline(settings)
    pipeline.ingest(corpus, index_dir=settings.index_dir)
    return pipeline


def test_ndcg_is_one_for_a_first_place_hit() -> None:
    assert _ndcg([1], relevant_total=1, k=4) == pytest.approx(1.0)


def test_ndcg_discounts_lower_ranks() -> None:
    expected = (1 / math.log2(3)) / (1 / math.log2(2) + 1 / math.log2(3))
    assert _ndcg([2], relevant_total=2, k=4) == pytest.approx(expected)


def test_ndcg_ignores_ranks_beyond_k() -> None:
    assert _ndcg([6], relevant_total=1, k=4) == 0.0


def test_case_without_labels_is_rejected() -> None:
    with pytest.raises(DatasetError):
        RetrievalCase(question="what?", relevant_sources=())


def test_load_dataset_reads_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "set.jsonl"
    path.write_text(
        "\n".join(
            [
                "# a comment line",
                json.dumps({"question": "one?", "relevant_sources": ["a.md"]}),
                json.dumps({"question": "two?", "must_contain": "needle"}),
            ]
        ),
        encoding="utf-8",
    )
    cases = load_dataset(path)
    assert [case.question for case in cases] == ["one?", "two?"]
    assert cases[1].must_contain == "needle"


def test_load_dataset_rejects_bad_json(tmp_path: Path) -> None:
    path = tmp_path / "set.jsonl"
    path.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="not valid JSON"):
        load_dataset(path)


def test_load_dataset_rejects_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "set.jsonl"
    path.write_text("\n\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="no evaluation cases"):
        load_dataset(path)


def test_missing_dataset_file(tmp_path: Path) -> None:
    with pytest.raises(DatasetError):
        load_dataset(tmp_path / "absent.jsonl")


def test_evaluate_scores_a_hit(pipeline: RagPipeline) -> None:
    cases = [
        RetrievalCase(
            question="Which port does the local model server use?",
            relevant_sources=("faq.md",),
            must_contain="11434",
        )
    ]
    report = pipeline.evaluate(cases, k=3)
    assert report.metrics["hit@3"] == 1.0
    assert report.metrics["mrr@3"] == 1.0
    assert report.cases[0].first_relevant_rank == 1


def test_evaluate_scores_a_miss(pipeline: RagPipeline) -> None:
    cases = [RetrievalCase(question="How do I deploy to kubernetes?", must_contain="kubernetes")]
    report = pipeline.evaluate(cases, k=3)
    assert report.metrics["hit@3"] == 0.0
    assert report.metrics["recall@3"] == 0.0
    assert report.cases[0].relevant_total == 0


def test_metrics_aggregate_over_cases(pipeline: RagPipeline) -> None:
    cases = [
        RetrievalCase(
            question="Which port does the server use?",
            relevant_sources=("faq.md",),
            must_contain="11434",
        ),
        RetrievalCase(question="How do I deploy to kubernetes?", must_contain="kubernetes"),
    ]
    report = pipeline.evaluate(cases, k=3)
    assert report.metrics["hit@3"] == 0.5
    assert report.metrics["cases"] == 2.0
    assert set(report.metrics) == {
        "hit@3",
        "recall@3",
        "mrr@3",
        "ndcg@3",
        "cases",
        "mean_relevant_chunks",
    }
    assert len(report.to_dict()["cases"]) == 2


def test_evaluate_matches_suffix_of_source_path(pipeline: RagPipeline) -> None:
    cases = [
        RetrievalCase(question="Where are chunks stored?", relevant_sources=("docs/guide.md",))
    ]
    report = pipeline.evaluate(cases, k=3)
    assert report.cases[0].hit is True
