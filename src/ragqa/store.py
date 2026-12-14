"""A small persistent vector store on top of FAISS.

The notebooks kept vectors in memory (notebook 1) or in a Chroma directory that
was never documented or versioned (notebook 2). This store writes three files:
``index.faiss`` (the vectors), ``chunks.jsonl`` (text plus provenance) and
``manifest.json`` (format version, dimensions, embedder, chunking parameters).
The manifest is what makes a stale index detectable instead of silently wrong.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from ragqa.chunking import Chunk
from ragqa.logging_setup import get_logger, log_event

logger = get_logger(__name__)

FORMAT_VERSION = 1
MANIFEST_NAME = "manifest.json"
INDEX_NAME = "index.faiss"
CHUNKS_NAME = "chunks.jsonl"


class IndexFormatError(RuntimeError):
    """The index directory is missing, unreadable, or from another format version."""


class EmbedderMismatchError(RuntimeError):
    """The index was built with a different embedder than the one being used to query."""


@dataclass(frozen=True, slots=True)
class SearchHit:
    """One retrieved chunk.

    ``score`` is the number the ranking used. ``vector_score`` is always the raw
    cosine similarity; ``lexical_score`` is the BM25 score when hybrid retrieval
    is on and zero otherwise.
    """

    chunk: Chunk
    score: float
    vector_score: float = 0.0
    lexical_score: float = 0.0


class FaissStore:
    """Cosine-similarity index over chunk embeddings."""

    def __init__(self, index: faiss.Index, chunks: list[Chunk], dimensions: int) -> None:
        if index.d != dimensions:
            msg = f"index dimension {index.d} does not match declared {dimensions}"
            raise IndexFormatError(msg)
        if index.ntotal != len(chunks):
            msg = f"index holds {index.ntotal} vectors but {len(chunks)} chunks were supplied"
            raise IndexFormatError(msg)
        self._index = index
        self.chunks = chunks
        self.dimensions = dimensions

    @classmethod
    def build(cls, chunks: list[Chunk], vectors: list[list[float]]) -> FaissStore:
        if not chunks:
            msg = "cannot build an index from zero chunks"
            raise ValueError(msg)
        if len(chunks) != len(vectors):
            msg = f"{len(chunks)} chunks but {len(vectors)} vectors"
            raise ValueError(msg)
        matrix = np.asarray(vectors, dtype="float32")
        if matrix.ndim != 2:
            msg = "vectors must be a 2D array"
            raise ValueError(msg)
        faiss.normalize_L2(matrix)
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        log_event(logger, "index.built", vectors=int(index.ntotal), dimensions=int(index.d))
        return cls(index, chunks, int(index.d))

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, vector: list[float], k: int = 4) -> list[SearchHit]:
        if k < 1:
            msg = "k must be at least 1"
            raise ValueError(msg)
        query = np.asarray([vector], dtype="float32")
        if query.shape[1] != self.dimensions:
            msg = (
                f"query vector has {query.shape[1]} dimensions, index expects {self.dimensions}; "
                "the query embedder does not match the one that built this index"
            )
            raise EmbedderMismatchError(msg)
        faiss.normalize_L2(query)
        limit = min(k, len(self.chunks))
        scores, indices = self._index.search(query, limit)
        hits: list[SearchHit] = []
        for score, index in zip(scores[0], indices[0], strict=True):
            if index < 0:
                continue
            hits.append(
                SearchHit(
                    chunk=self.chunks[int(index)],
                    score=float(score),
                    vector_score=float(score),
                )
            )
        return hits

    def save(
        self,
        directory: Path,
        *,
        embedder: str,
        chunk_size: int,
        chunk_overlap: int,
        sources: list[str] | None = None,
    ) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(directory / INDEX_NAME))
        with (directory / CHUNKS_NAME).open("w", encoding="utf-8") as handle:
            for chunk in self.chunks:
                handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
        manifest: dict[str, Any] = {
            "format_version": FORMAT_VERSION,
            "dimensions": self.dimensions,
            "count": len(self.chunks),
            "embedder": embedder,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "sources": sorted(sources or sorted({chunk.source for chunk in self.chunks})),
            "created_at": datetime.now(tz=UTC).isoformat(),
        }
        (directory / MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        log_event(
            logger,
            "index.saved",
            directory=str(directory),
            chunks=len(self.chunks),
            dimensions=self.dimensions,
            embedder=embedder,
        )
        return directory

    @classmethod
    def load(cls, directory: Path) -> tuple[FaissStore, dict[str, Any]]:
        directory = Path(directory)
        manifest_path = directory / MANIFEST_NAME
        if not manifest_path.is_file():
            msg = f"no index at {directory} (missing {MANIFEST_NAME}); run `ragqa ingest` first"
            raise IndexFormatError(msg)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        version = manifest.get("format_version")
        if version != FORMAT_VERSION:
            msg = f"index format {version} at {directory}, this build expects {FORMAT_VERSION}"
            raise IndexFormatError(msg)
        index = faiss.read_index(str(directory / INDEX_NAME))
        chunks: list[Chunk] = []
        with (directory / CHUNKS_NAME).open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    chunks.append(Chunk.from_dict(json.loads(line)))
        store = cls(index, chunks, int(manifest["dimensions"]))
        log_event(
            logger,
            "index.loaded",
            directory=str(directory),
            chunks=len(chunks),
            embedder=manifest.get("embedder"),
        )
        return store, manifest
