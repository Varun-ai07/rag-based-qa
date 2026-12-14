"""Document loading: files, notebooks, PDFs, filters."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ragqa.documents import (
    DEFAULT_EXCLUDES,
    DEFAULT_PATTERNS,
    UnsupportedDocumentError,
    iter_source_files,
    load_documents,
)
from tests.conftest import minimal_pdf


def test_iter_files_skips_excluded_dirs_and_unsupported_types(tmp_path: Path) -> None:
    (tmp_path / "keep.md").write_text("# keep", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "hidden.md").write_text("# hidden", encoding="utf-8")
    (tmp_path / ".venv" / "lib").mkdir(parents=True)
    (tmp_path / ".venv" / "lib" / "dep.py").write_text("x = 1", encoding="utf-8")
    (tmp_path / "index").mkdir()
    (tmp_path / "index" / "stale.md").write_text("# stale", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")

    found = [path.name for path in iter_source_files(tmp_path)]
    assert found == ["keep.md"]


def test_glob_filter_selects_subset(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("# a", encoding="utf-8")
    (tmp_path / "b.txt").write_text("b", encoding="utf-8")
    (tmp_path / "c.py").write_text("print(1)", encoding="utf-8")
    found = [path.name for path in iter_source_files(tmp_path, patterns=("**/*.md",))]
    assert found == ["a.md"]


def test_load_single_file_reports_relative_source(corpus: Path) -> None:
    documents = load_documents(corpus / "docs" / "guide.md")
    assert len(documents) == 1
    assert documents[0].source == "guide.md"
    assert documents[0].kind == "markdown"
    assert "Vector storage" in documents[0].text


def test_load_directory_is_sorted_and_complete(corpus: Path) -> None:
    documents = load_documents(corpus, patterns=DEFAULT_PATTERNS, excludes=DEFAULT_EXCLUDES)
    sources = [document.source for document in documents]
    assert sources == ["docs/guide.md", "docs/notes.txt", "faq.md"]


def test_notebook_cells_become_markdown_with_fenced_code(tmp_path: Path) -> None:
    notebook = {
        "cells": [
            {"cell_type": "markdown", "source": ["# Title\n", "Some prose."]},
            {"cell_type": "code", "source": ["print('hi')\n"]},
            {"cell_type": "markdown", "source": ["   "]},
        ],
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
    }
    path = tmp_path / "demo.ipynb"
    path.write_text(json.dumps(notebook), encoding="utf-8")
    documents = load_documents(path)
    assert len(documents) == 1
    assert documents[0].kind == "notebook"
    assert "# Title" in documents[0].text
    assert "```python\nprint('hi')\n```" in documents[0].text


def test_pdf_pages_become_documents(tmp_path: Path) -> None:
    path = tmp_path / "page.pdf"
    path.write_bytes(minimal_pdf("Hello RAG index"))
    documents = load_documents(path)
    assert len(documents) == 1
    assert documents[0].kind == "pdf"
    assert documents[0].page == 1
    assert "Hello RAG index" in documents[0].text


def test_empty_pdf_pages_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "blank.pdf"
    path.write_bytes(minimal_pdf(""))
    assert load_documents(path) == []


def test_unsupported_suffix_raises(tmp_path: Path) -> None:
    path = tmp_path / "table.csv"
    path.write_text("a,b", encoding="utf-8")
    with pytest.raises(UnsupportedDocumentError):
        load_documents(path)


def test_missing_path_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "nope")
