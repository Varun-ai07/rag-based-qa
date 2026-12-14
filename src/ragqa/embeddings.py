"""Embeddings: the real provider, and a deterministic offline stand-in.

The original notebooks called ``OllamaEmbeddings(model="nomic-embed-text")``
against a local Ollama server. That is kept as the default. It needs no API key,
but it does need a running server and a pulled model, which is exactly what makes
the project impossible to test on a clean machine. ``HashingEmbeddings`` is a
deterministic feature-hashing embedder used for the offline tests and demo: same
interface, no network, no model download.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import re
from typing import TYPE_CHECKING

from langchain_core.embeddings import Embeddings

from ragqa.logging_setup import get_logger, log_event

if TYPE_CHECKING:
    from ragqa.config import Settings

logger = get_logger(__name__)

_WORD = re.compile(r"[A-Za-z0-9_]+")
_CAMEL = re.compile(r"[A-Z]+(?![a-z])|[A-Z][a-z0-9]*|[a-z0-9]+")
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "there",
        "these",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
    ]
)


def tokenize(text: str) -> list[str]:
    """Terms for lexical matching: identifiers split, plurals folded.

    ``OllamaEmbeddings`` becomes ``ollama`` + ``embeddings`` and
    ``persist_directory`` becomes ``persist`` + ``directory``, so a question
    written in prose can reach an identifier in source or in a notebook cell.
    A trailing plural ``s`` is folded (``embeddings`` -> ``embedding``) so a
    singular question matches a plural document. Both transformations apply to
    documents and to questions alike, so matching stays symmetric.
    """
    terms: list[str] = []
    for word in _WORD.findall(text):
        for part in _CAMEL.findall(word):
            lowered = part.lower()
            if not lowered or lowered in _STOPWORDS:
                continue
            if len(lowered) > 3 and lowered.endswith("s") and not lowered.endswith("ss"):
                lowered = lowered[:-1]
            terms.append(lowered)
    return terms


class HashingEmbeddings(Embeddings):
    """Offline stand-in for a real embedding model.

    Hashes word unigrams and bigrams into a fixed number of dimensions and
    L2-normalises the result. It captures lexical overlap, not meaning: "car"
    and "automobile" land in different buckets. It exists so the pipeline, the
    index format, the CLI and the tests run with no server and no credentials.
    Use ``RAGQA_EMBEDDING_PROVIDER=ollama`` for real semantic retrieval.

    The default 2048 dimensions matter: at 512, hash collisions between a short
    question and a long chunk produced similarity noise larger than a real single
    token match, and unrelated chunks outranked relevant ones.
    """

    def __init__(self, dimensions: int = 2048, ngram_max: int = 2) -> None:
        if dimensions < 16:
            msg = "dimensions must be at least 16"
            raise ValueError(msg)
        self.dimensions = dimensions
        self.ngram_max = ngram_max
        self.label = f"hashing:{dimensions}"

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = tokenize(text)
        if not tokens:
            return vector
        features: list[tuple[str, float]] = [(token, 1.0) for token in tokens]
        if self.ngram_max >= 2:
            features.extend((f"{a} {b}", 0.5) for a, b in itertools.pairwise(tokens))
        for feature, weight in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            bucket = value % self.dimensions
            vector[bucket] += weight if (value >> 63) & 1 == 0 else -weight
        norm = math.sqrt(sum(component * component for component in vector))
        if norm == 0:
            vector[0] = 1.0
            return vector
        return [component / norm for component in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class PrefixedEmbeddings(Embeddings):
    """Apply the model's task prefixes to documents and to questions.

    ``nomic-embed-text`` was trained with ``search_document: `` and
    ``search_query: `` in front of the text. Current ``langchain-ollama`` no
    longer carries the old ``embed_instruction``/``query_instruction`` fields, so
    without this wrapper the prefixes are silently dropped and retrieval is
    measurably worse.
    """

    def __init__(self, inner: Embeddings, document_prefix: str, query_prefix: str) -> None:
        self.inner = inner
        self.document_prefix = document_prefix
        self.query_prefix = query_prefix

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed_documents([f"{self.document_prefix}{text}" for text in texts])

    def embed_query(self, text: str) -> list[float]:
        return self.inner.embed_query(f"{self.query_prefix}{text}")

    @property
    def label(self) -> str:
        return f"{embedder_label(self.inner)}+prefix"


def build_embedder(settings: Settings) -> Embeddings:
    """Return the embedder named by ``RAGQA_EMBEDDING_PROVIDER``."""
    if settings.embedding_provider == "hashing":
        embedder = HashingEmbeddings(dimensions=settings.hashing_dimensions)
        log_event(
            logger,
            "embedder.selected",
            provider="hashing",
            dimensions=settings.hashing_dimensions,
            note="offline stub, lexical only",
        )
        return embedder
    from langchain_ollama import OllamaEmbeddings

    embedder: Embeddings = OllamaEmbeddings(
        model=settings.ollama_embed_model,
        base_url=settings.ollama_base_url,
        validate_model_on_init=False,
    )
    document_prefix = settings.embed_document_prefix
    query_prefix = settings.embed_query_prefix
    if document_prefix or query_prefix:
        embedder = PrefixedEmbeddings(embedder, document_prefix, query_prefix)
    log_event(
        logger,
        "embedder.selected",
        provider="ollama",
        model=settings.ollama_embed_model,
        base_url=settings.ollama_base_url,
        document_prefix=document_prefix,
        query_prefix=query_prefix,
    )
    return embedder


def embedder_label(embedder: Embeddings) -> str:
    """A short, stable name used to detect an index built with another embedder."""
    label = getattr(embedder, "label", None)
    if isinstance(label, str):
        return label
    model = getattr(embedder, "model", None)
    return f"ollama:{model}" if model else type(embedder).__name__
