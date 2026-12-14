"""Document loading: PDF, notebook, and plain-text family files.

The notebooks loaded a single hard-coded PDF (``C:\\Users\\...``) with
``PyPDFLoader`` and a directory of ``*.txt`` files with ``DirectoryLoader``.
This module keeps both ideas and adds the pieces the notebooks lacked: a
configurable root, deterministic ordering, size guards, and a notebook loader so
the project's own notebooks can be indexed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

from ragqa.logging_setup import get_logger, log_event

logger = get_logger(__name__)

DocumentKind = Literal["markdown", "text", "python", "notebook", "pdf"]

SUPPORTED_SUFFIXES: dict[str, DocumentKind] = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "text",
    ".rst": "text",
    ".py": "python",
    ".ipynb": "notebook",
    ".pdf": "pdf",
}

DEFAULT_PATTERNS: tuple[str, ...] = (
    "**/*.md",
    "**/*.markdown",
    "**/*.txt",
    "**/*.rst",
    "**/*.py",
    "**/*.ipynb",
    "**/*.pdf",
)

DEFAULT_EXCLUDES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
        "node_modules",
        "index",
        "dist",
        "build",
        ".ipynb_checkpoints",
    }
)

_MAX_BYTES = 20 * 1024 * 1024


class UnsupportedDocumentError(ValueError):
    """Raised when a file's type has no loader."""


@dataclass(frozen=True, slots=True)
class SourceDocument:
    """One unit of source text: a file, or one page of a PDF."""

    source: str
    text: str
    kind: DocumentKind
    page: int | None = None


def _matches(relative: str, patterns: tuple[str, ...]) -> bool:
    pure = PurePosixPath(relative)
    for pattern in patterns:
        if pure.match(pattern):
            return True
        if pattern.startswith("**/") and pure.match(pattern[3:]):
            return True
    return False


def iter_source_files(
    root: Path,
    patterns: tuple[str, ...] = DEFAULT_PATTERNS,
    excludes: frozenset[str] = DEFAULT_EXCLUDES,
) -> list[Path]:
    """Return every supported file under ``root``, sorted, minus excluded dirs."""
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        parts = set(path.relative_to(root).parts[:-1])
        if parts & excludes:
            continue
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        relative = path.relative_to(root).as_posix()
        if not _matches(relative, patterns):
            continue
        files.append(path)
    return files


def _read_text(path: Path) -> str:
    size = path.stat().st_size
    if size > _MAX_BYTES:
        msg = f"{path} is {size} bytes, over the {_MAX_BYTES} byte limit"
        raise UnsupportedDocumentError(msg)
    return path.read_text(encoding="utf-8", errors="replace")


def _load_notebook(path: Path) -> str:
    """Flatten a notebook to Markdown: markdown cells verbatim, code cells fenced."""
    raw = json.loads(_read_text(path))
    cells = raw.get("cells")
    if not isinstance(cells, list):
        msg = f"{path} is not a notebook with a 'cells' list"
        raise UnsupportedDocumentError(msg)
    parts: list[str] = []
    for cell in cells:
        if not isinstance(cell, dict):
            continue
        source = cell.get("source", "")
        body = "".join(source) if isinstance(source, list) else str(source)
        if not body.strip():
            continue
        if cell.get("cell_type") == "code":
            fence = "`" * 3
            parts.append(f"{fence}python\n{body.rstrip()}\n{fence}")
        elif cell.get("cell_type") == "markdown":
            parts.append(body.strip())
    return "\n\n".join(parts)


def _load_pdf(path: Path) -> list[SourceDocument]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    documents: list[SourceDocument] = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            log_event(logger, "pdf.page_failed", path=str(path), page=number)
            text = ""
        text = re.sub(r"[ \t]+\n", "\n", text).strip()
        if not text:
            continue
        documents.append(SourceDocument(source=path.as_posix(), text=text, kind="pdf", page=number))
    return documents


def load_file(path: Path, root: Path) -> list[SourceDocument]:
    """Load one file. Returns one document per PDF page, otherwise a single document."""
    suffix = path.suffix.lower()
    kind = SUPPORTED_SUFFIXES.get(suffix)
    if kind is None:
        msg = f"no loader for {path} (suffix {suffix!r})"
        raise UnsupportedDocumentError(msg)
    source = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()
    if kind == "pdf":
        return _load_pdf(path)
    text = _load_notebook(path) if kind == "notebook" else _read_text(path)
    if not text.strip():
        return []
    return [SourceDocument(source=source, text=text, kind=kind)]


def load_documents(
    path: Path,
    patterns: tuple[str, ...] = DEFAULT_PATTERNS,
    excludes: frozenset[str] = DEFAULT_EXCLUDES,
) -> list[SourceDocument]:
    """Load every supported document at ``path`` (a file or a directory)."""
    path = path.expanduser()
    if not path.exists():
        msg = f"path does not exist: {path}"
        raise FileNotFoundError(msg)
    if path.is_file():
        return load_file(path, path.parent)
    files = iter_source_files(path, patterns=patterns, excludes=excludes)
    documents: list[SourceDocument] = []
    for file in files:
        documents.extend(load_file(file, path))
    log_event(
        logger,
        "documents.loaded",
        path=str(path),
        files=len(files),
        documents=len(documents),
    )
    return documents
