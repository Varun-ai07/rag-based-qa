"""Shared fixtures. Every test runs offline: sockets are blocked for the session."""

from __future__ import annotations

import socket
from pathlib import Path

import pytest

from ragqa.config import Settings


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if a test ever tries to open a socket."""

    def guard(*args: object, **kwargs: object) -> None:
        raise RuntimeError("network access is blocked in the test suite")

    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket.socket, "connect_ex", guard)
    monkeypatch.setattr(socket, "create_connection", guard)
    monkeypatch.setattr(socket, "getaddrinfo", guard)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        embedding_provider="hashing",
        llm_provider="extractive",
        hashing_dimensions=256,
        chunk_size=400,
        chunk_overlap=60,
        top_k=3,
        index_dir=tmp_path / "index",
    )


GUIDE = """# Field Guide

This guide explains how the demo corpus is indexed.

## Installation

Install the package with pip and pull the embedding model before indexing anything.

## Vector storage

Chunks are stored in FAISS with an inner-product index over normalised vectors.

```python
import faiss

index = faiss.IndexFlatIP(512)
```

## Evaluation

Retrieval quality is scored with hit rate and mean reciprocal rank on a labelled set.
"""

NOTES = """Release notes

The first release indexes markdown, text and PDF documents.

The second release adds an evaluation harness and a command line interface.
"""

FAQ = """# FAQ

## Which port does the local model server use?

The local model server listens on port 11434 by default.
"""


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "guide.md").write_text(GUIDE, encoding="utf-8")
    (root / "docs" / "notes.txt").write_text(NOTES, encoding="utf-8")
    (root / "faq.md").write_text(FAQ, encoding="utf-8")
    return root


def minimal_pdf(text: str = "Hello RAG index") -> bytes:
    """Build a one-page PDF with a single line of extractable text."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            "/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
    ]
    out = "%PDF-1.4\n"
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n"
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    return out.encode("latin-1")
