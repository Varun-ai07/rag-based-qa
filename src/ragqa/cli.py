"""Command line interface: ``ragqa ingest|query|eval|info``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ragqa.config import Settings
from ragqa.documents import DEFAULT_PATTERNS
from ragqa.evaluation import DatasetError, EvalReport, load_dataset
from ragqa.logging_setup import configure_logging
from ragqa.pipeline import IngestReport, QueryResult, RagPipeline
from ragqa.store import EmbedderMismatchError, FaissStore, IndexFormatError

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2


def _add_runtime_flags(parser: argparse.ArgumentParser, *, suppress: bool) -> None:
    default = argparse.SUPPRESS if suppress else None
    parser.add_argument(
        "--index", type=Path, default=default, help="index directory (default: index)"
    )
    parser.add_argument(
        "--log-level", default=default, help="DEBUG, INFO, WARNING, ERROR, CRITICAL"
    )
    parser.add_argument(
        "--log-format", default=default, choices=("text", "json"), help="log encoding on stderr"
    )
    parser.add_argument(
        "--embedding-provider",
        default=default,
        choices=("ollama", "hashing"),
        help="ollama (real, needs a server) or hashing (offline stub)",
    )
    parser.add_argument(
        "--llm-provider",
        default=default,
        choices=("ollama", "extractive"),
        help="ollama (real, needs a server) or extractive (offline stub)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragqa",
        description="Retrieval-augmented question answering over documents.",
    )
    _add_runtime_flags(parser, suppress=False)
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="chunk, embed and index documents")
    _add_runtime_flags(ingest, suppress=True)
    ingest.add_argument("path", type=Path, help="file or directory to index")
    ingest.add_argument(
        "--glob",
        action="append",
        dest="globs",
        metavar="PATTERN",
        help="file pattern to include (repeatable, default: markdown/text/python/notebook/pdf)",
    )
    ingest.add_argument("--chunk-size", type=int, default=None, help="max characters per chunk")
    ingest.add_argument("--chunk-overlap", type=int, default=None, help="overlap characters")
    ingest.add_argument("--json", action="store_true", help="emit JSON")

    query = subparsers.add_parser("query", help="ask a question against an index")
    _add_runtime_flags(query, suppress=True)
    query.add_argument("question", help="the question to ask")
    query.add_argument("-k", "--top-k", type=int, default=None, help="chunks to retrieve")
    query.add_argument("--min-score", type=float, default=None, help="drop hits below this score")
    query.add_argument(
        "--lexical-weight",
        type=float,
        default=None,
        help="weight of BM25 in the hybrid score, 0 disables lexical retrieval",
    )
    query.add_argument(
        "--chunk-chars", type=int, default=400, help="characters of each chunk to print (0 = all)"
    )
    query.add_argument("--json", action="store_true", help="emit JSON")

    eval_parser = subparsers.add_parser("eval", help="score retrieval against a labelled dataset")
    _add_runtime_flags(eval_parser, suppress=True)
    eval_parser.add_argument(
        "--dataset", type=Path, default=Path("data/eval/questions.jsonl"), help="JSONL dataset"
    )
    eval_parser.add_argument(
        "-k", "--top-k", type=int, default=None, help="cutoff (default: top_k)"
    )
    eval_parser.add_argument(
        "--lexical-weight",
        type=float,
        default=None,
        help="weight of BM25 in the hybrid score, 0 disables lexical retrieval",
    )
    eval_parser.add_argument("--json", action="store_true", help="emit JSON")

    info = subparsers.add_parser("info", help="describe an existing index")
    _add_runtime_flags(info, suppress=True)
    info.add_argument("--json", action="store_true", help="emit JSON")
    return parser


def _settings_from(args: argparse.Namespace) -> Settings:
    overrides: dict[str, Any] = {}
    if getattr(args, "index", None) is not None:
        overrides["index_dir"] = args.index
    if getattr(args, "log_level", None) is not None:
        overrides["log_level"] = args.log_level
    if getattr(args, "log_format", None) is not None:
        overrides["log_format"] = args.log_format
    if getattr(args, "embedding_provider", None) is not None:
        overrides["embedding_provider"] = args.embedding_provider
    if getattr(args, "llm_provider", None) is not None:
        overrides["llm_provider"] = args.llm_provider
    if getattr(args, "chunk_size", None) is not None:
        overrides["chunk_size"] = args.chunk_size
    if getattr(args, "chunk_overlap", None) is not None:
        overrides["chunk_overlap"] = args.chunk_overlap
    if getattr(args, "top_k", None) is not None:
        overrides["top_k"] = args.top_k
    if getattr(args, "min_score", None) is not None:
        overrides["min_score"] = args.min_score
    if getattr(args, "lexical_weight", None) is not None:
        overrides["lexical_weight"] = args.lexical_weight
    return Settings(**overrides)


def _print_ingest(report: IngestReport) -> None:
    print(f"Indexed {report.documents} documents into {report.index_dir}")
    print(f"  chunks:     {report.chunks}")
    print(f"  dimensions: {report.dimensions}")
    print(f"  embedder:   {report.embedder}")
    print(f"  sources:    {len(report.sources)} file(s)")
    for source in report.sources:
        print(f"    - {source}")
    print(f"  elapsed:    {report.seconds:.2f}s")


def _flatten(text: str) -> str:
    return " ".join(text.split())


def _print_query(result: QueryResult, chunk_chars: int) -> None:
    answer = result.answer
    print(f"Question: {result.question}")
    print()
    print(f"Answer ({answer.provider}/{answer.model}):")
    for line in answer.text.splitlines() or [""]:
        print(f"  {line}")
    print()
    print(f"Retrieved {len(result.hits)} chunk(s) with {result.embedder} in {result.seconds:.2f}s:")
    for rank, hit in enumerate(result.hits, start=1):
        chunk = hit.chunk
        where = chunk.section or "document"
        page = f", page {chunk.page}" if chunk.page is not None else ""
        print(
            f"[{rank}] score={hit.score:.4f}  {chunk.source}  § {where}{page}  "
            f"chars {chunk.start}-{chunk.end}"
        )
        body = chunk.text if chunk_chars <= 0 else _flatten(chunk.text)[:chunk_chars]
        for line in body.splitlines():
            print(f"    {line}")
        print()
    if answer.citations:
        print("Citations:")
        for citation in answer.citations:
            where = citation.section or "document"
            page = f", page {citation.page}" if citation.page is not None else ""
            print(f"[{citation.number}] {citation.source} § {where}{page} ({citation.chunk_id})")


def _print_eval(report: EvalReport, dataset: Path) -> None:
    print(f"Evaluation on {dataset} - {len(report.cases)} case(s), k={report.k}")
    for key, value in report.metrics.items():
        print(f"  {key:<22} {value:.3f}")
    print()
    print(f"  {'question':<58} {'rank':>4} {'hit':>4} {'rr':>6} {'ndcg':>6}  relevant")
    for case in report.cases:
        rank = str(case.first_relevant_rank) if case.first_relevant_rank else "-"
        question = case.question if len(case.question) <= 56 else case.question[:53] + "..."
        print(
            f"  {question:<58} {rank:>4} {case.hit!s:>4} {case.reciprocal_rank:>6.3f} "
            f"{case.ndcg:>6.3f}  {case.relevant_total}"
        )


def _print_info(manifest: dict[str, Any], index_dir: Path) -> None:
    print(f"Index: {index_dir}")
    print(f"  format:     {manifest.get('format_version')}")
    print(f"  chunks:     {manifest.get('count')}")
    print(f"  dimensions: {manifest.get('dimensions')}")
    print(f"  embedder:   {manifest.get('embedder')}")
    print(
        f"  chunking:   size {manifest.get('chunk_size')} / overlap {manifest.get('chunk_overlap')}"
    )
    print(f"  created:    {manifest.get('created_at')}")
    print(f"  sources:    {len(manifest.get('sources') or [])} file(s)")
    for source in manifest.get("sources") or []:
        print(f"    - {source}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = _settings_from(args)
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_USAGE
    configure_logging(settings.log_level, settings.log_format)

    try:
        if args.command == "ingest":
            patterns = tuple(args.globs) if args.globs else DEFAULT_PATTERNS
            pipeline = RagPipeline(settings)
            report = pipeline.ingest(
                args.path,
                patterns=patterns,
                index_dir=settings.index_dir,
                chunk_size=args.chunk_size,
                chunk_overlap=args.chunk_overlap,
            )
            if args.json:
                print(json.dumps(report.to_dict(), indent=2))
            else:
                _print_ingest(report)
            return EXIT_OK

        if args.command == "query":
            pipeline = RagPipeline.open(settings)
            result = pipeline.query(
                args.question,
                top_k=args.top_k,
                min_score=args.min_score,
                lexical_weight=args.lexical_weight,
            )
            if args.json:
                print(json.dumps(result.to_dict(), indent=2))
            else:
                _print_query(result, args.chunk_chars)
            return EXIT_OK

        if args.command == "eval":
            cases = load_dataset(args.dataset)
            pipeline = RagPipeline.open(settings)
            report = pipeline.evaluate(cases, k=args.top_k, lexical_weight=args.lexical_weight)
            if args.json:
                print(json.dumps(report.to_dict(), indent=2))
            else:
                _print_eval(report, args.dataset)
            return EXIT_OK

        if args.command == "info":
            _store, manifest = FaissStore.load(settings.index_dir)
            if args.json:
                print(json.dumps(manifest, indent=2))
            else:
                _print_info(manifest, settings.index_dir)
            return EXIT_OK

    except (IndexFormatError, EmbedderMismatchError, DatasetError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_USAGE
    except Exception as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        if settings.embedding_provider == "ollama" or settings.llm_provider == "ollama":
            print(
                f"hint: the ollama provider needs a server at {settings.ollama_base_url}. "
                "Start it with `ollama serve`, or run offline with "
                "--embedding-provider hashing --llm-provider extractive",
                file=sys.stderr,
            )
        return EXIT_ERROR

    parser.error(f"unknown command {args.command}")
    return EXIT_USAGE


if __name__ == "__main__":
    raise SystemExit(main())
