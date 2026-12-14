"""The end-to-end pipeline: ingest, query, evaluate."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings

from ragqa.chunking import Chunk, StructureAwareChunker
from ragqa.config import Settings
from ragqa.documents import DEFAULT_EXCLUDES, DEFAULT_PATTERNS, SourceDocument, load_documents
from ragqa.embeddings import build_embedder, embedder_label
from ragqa.evaluation import EvalReport, RetrievalCase, evaluate
from ragqa.generation import Answer, Generator, build_generator
from ragqa.logging_setup import get_logger, log_event
from ragqa.retrieval import Retriever
from ragqa.store import EmbedderMismatchError, FaissStore, SearchHit

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class IngestReport:
    index_dir: Path
    documents: int
    chunks: int
    dimensions: int
    embedder: str
    sources: list[str]
    seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "index_dir": str(self.index_dir),
            "documents": self.documents,
            "chunks": self.chunks,
            "dimensions": self.dimensions,
            "embedder": self.embedder,
            "sources": self.sources,
            "seconds": round(self.seconds, 2),
        }


@dataclass(frozen=True, slots=True)
class QueryResult:
    question: str
    answer: Answer
    hits: list[SearchHit]
    embedder: str
    seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer.to_dict(),
            "embedder": self.embedder,
            "seconds": round(self.seconds, 2),
            "retrieved": [
                {
                    "rank": rank,
                    "score": round(hit.score, 4),
                    "vector_score": round(hit.vector_score, 4),
                    "lexical_score": round(hit.lexical_score, 4),
                    "chunk_id": hit.chunk.id,
                    "source": hit.chunk.source,
                    "section": hit.chunk.section,
                    "page": hit.chunk.page,
                    "chars": [hit.chunk.start, hit.chunk.end],
                    "text": hit.chunk.text,
                }
                for rank, hit in enumerate(self.hits, start=1)
            ],
        }


class RagPipeline:
    """Load, chunk, embed, index, retrieve, answer."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embedder: Embeddings | None = None,
        generator: Generator | None = None,
        store: FaissStore | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.embedder = embedder or build_embedder(self.settings)
        self.generator = generator or build_generator(
            self.settings.llm_provider,
            self.settings.ollama_llm_model,
            self.settings.ollama_base_url,
        )
        self.store = store

    @property
    def embedder_name(self) -> str:
        return embedder_label(self.embedder)

    def ingest(
        self,
        path: Path,
        *,
        patterns: tuple[str, ...] = DEFAULT_PATTERNS,
        excludes: frozenset[str] = DEFAULT_EXCLUDES,
        index_dir: Path | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> IngestReport:
        started = time.perf_counter()
        target = Path(index_dir or self.settings.index_dir)
        documents: list[SourceDocument] = load_documents(path, patterns=patterns, excludes=excludes)
        if not documents:
            msg = f"no supported documents found under {path}"
            raise ValueError(msg)
        chunker = StructureAwareChunker(
            chunk_size=chunk_size or self.settings.chunk_size,
            chunk_overlap=(self.settings.chunk_overlap if chunk_overlap is None else chunk_overlap),
        )
        chunks: list[Chunk] = chunker.split_many(documents)
        if not chunks:
            msg = "documents loaded but produced no chunks"
            raise ValueError(msg)
        vectors = self.embedder.embed_documents([chunk.text for chunk in chunks])
        store = FaissStore.build(chunks, vectors)
        sources = sorted({chunk.source for chunk in chunks})
        store.save(
            target,
            embedder=self.embedder_name,
            chunk_size=chunker.chunk_size,
            chunk_overlap=chunker.chunk_overlap,
            sources=sources,
        )
        self.store = store
        report = IngestReport(
            index_dir=target,
            documents=len(documents),
            chunks=len(chunks),
            dimensions=store.dimensions,
            embedder=self.embedder_name,
            sources=sources,
            seconds=time.perf_counter() - started,
        )
        log_event(
            logger, "ingest.done", **{k: v for k, v in report.to_dict().items() if k != "sources"}
        )
        return report

    @classmethod
    def open(cls, settings: Settings | None = None, index_dir: Path | None = None) -> RagPipeline:
        settings = settings or Settings()
        target = Path(index_dir or settings.index_dir)
        store, manifest = FaissStore.load(target)
        pipeline = cls(settings=settings, store=store)
        expected = pipeline.embedder_name
        actual = str(manifest.get("embedder"))
        if actual != expected:
            msg = (
                f"index at {target} was built with {actual!r} but this run uses {expected!r}; "
                "re-run `ragqa ingest` or set RAGQA_EMBEDDING_PROVIDER to match"
            )
            raise EmbedderMismatchError(msg)
        return pipeline

    def retriever(
        self,
        top_k: int | None = None,
        min_score: float | None = None,
        lexical_weight: float | None = None,
    ) -> Retriever:
        if self.store is None:
            msg = "no index loaded: call ingest() or open() first"
            raise RuntimeError(msg)
        return Retriever(
            self.store,
            self.embedder,
            top_k=top_k or self.settings.top_k,
            min_score=self.settings.min_score if min_score is None else min_score,
            lexical_weight=(
                self.settings.lexical_weight if lexical_weight is None else lexical_weight
            ),
        )

    def query(
        self,
        question: str,
        top_k: int | None = None,
        min_score: float | None = None,
        lexical_weight: float | None = None,
    ) -> QueryResult:
        started = time.perf_counter()
        hits = self.retriever(
            top_k=top_k, min_score=min_score, lexical_weight=lexical_weight
        ).retrieve(question)
        answer = self.generator.generate(question, hits)
        result = QueryResult(
            question=question,
            answer=answer,
            hits=hits,
            embedder=self.embedder_name,
            seconds=time.perf_counter() - started,
        )
        log_event(
            logger,
            "query.done",
            question=question,
            hits=len(hits),
            provider=answer.provider,
            seconds=round(result.seconds, 3),
        )
        return result

    def evaluate(
        self,
        cases: list[RetrievalCase],
        k: int | None = None,
        lexical_weight: float | None = None,
    ) -> EvalReport:
        return evaluate(
            self.retriever(top_k=k, lexical_weight=lexical_weight),
            cases,
            k=k or self.settings.top_k,
        )
