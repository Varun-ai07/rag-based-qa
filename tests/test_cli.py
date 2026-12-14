"""CLI: every subcommand, exit codes, and JSON output."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ragqa.cli import main

FLAGS = ["--embedding-provider", "hashing", "--llm-provider", "extractive"]


def test_ingest_query_info_round_trip(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    index = tmp_path / "cli-index"
    assert main(["ingest", str(corpus), "--index", str(index), *FLAGS, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["documents"] == 3
    assert report["embedder"] == "hashing:2048"

    assert (
        main(
            [
                "query",
                "Which port does the local model server use?",
                "--index",
                str(index),
                *FLAGS,
                "--json",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["retrieved"][0]["source"] == "faq.md"
    assert "11434" in result["answer"]["text"]
    assert result["answer"]["provider"] == "extractive-stub"

    assert main(["info", "--index", str(index), "--json"]) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["count"] == report["chunks"]


def test_query_text_output_shows_chunks_and_citations(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    index = tmp_path / "cli-index"
    main(["ingest", str(corpus), "--index", str(index), *FLAGS])
    capsys.readouterr()
    assert (
        main(["query", "Where are chunks stored?", "--index", str(index), *FLAGS, "-k", "2"]) == 0
    )
    out = capsys.readouterr().out
    assert "Retrieved 2 chunk(s)" in out
    assert "§ Vector storage" in out
    assert "Citations:" in out


def test_eval_subcommand(corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    index = tmp_path / "cli-index"
    main(["ingest", str(corpus), "--index", str(index), *FLAGS])
    dataset = tmp_path / "set.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "question": "Which port does the local model server use?",
                "relevant_sources": ["faq.md"],
                "must_contain": "11434",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    capsys.readouterr()
    assert (
        main(
            ["eval", "--dataset", str(dataset), "--index", str(index), *FLAGS, "-k", "2", "--json"]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["metrics"]["hit@2"] == 1.0


def test_missing_index_exits_one(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["query", "anything", "--index", str(tmp_path / "absent"), *FLAGS]) == 1
    assert "no index" in capsys.readouterr().err


def test_bad_chunking_exits_two(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "ingest",
            str(corpus),
            "--index",
            str(tmp_path / "i"),
            *FLAGS,
            "--chunk-size",
            "200",
            "--chunk-overlap",
            "400",
        ]
    )
    assert code == 2
    assert "chunk_overlap" in capsys.readouterr().err


def test_glob_filter_limits_ingest(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    index = tmp_path / "cli-index"
    assert (
        main(["ingest", str(corpus), "--index", str(index), *FLAGS, "--glob", "**/*.md", "--json"])
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["sources"] == ["docs/guide.md", "faq.md"]


def test_lexical_weight_flag_and_json_scores(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    index = tmp_path / "cli-index"
    main(["ingest", str(corpus), "--index", str(index), *FLAGS])
    capsys.readouterr()
    assert (
        main(
            [
                "query",
                "Where are chunks stored?",
                "--index",
                str(index),
                *FLAGS,
                "--lexical-weight",
                "0",
                "--json",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["retrieved"][0]["lexical_score"] == 0.0
    assert result["retrieved"][0]["vector_score"] > 0
