"""Answer generation grounded in retrieved chunks.

The notebooks used ``load_qa_chain`` with the ``stuff`` and ``map_rerank`` chain
types. Both live in ``langchain-classic`` now, and a chain that silently stuffs
20 chunks into a prompt is not something you can test. Here the prompt is a
string, the generator is a two-method protocol, and the answer carries the
citations it was built from.

Two generators ship:

* :class:`OllamaGenerator` - the real path, ``llama3.2`` through a local Ollama.
* :class:`ExtractiveGenerator` - an offline stand-in that returns the sentences
  from the retrieved context with the highest query-term overlap. It is labelled
  as a stub everywhere it appears, and it is what the offline demo and the tests
  use. It is not a language model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

from ragqa.embeddings import tokenize
from ragqa.logging_setup import get_logger, log_event
from ragqa.store import SearchHit

logger = get_logger(__name__)

PROMPT_TEMPLATE = (
    "Use the following pieces of context to answer the question at the end. "
    "If you don't know the answer, say you don't know, and do not try to make one up.\n"
    "Cite the sources you used by their bracketed numbers, like [2].\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Helpful Answer:"
)

NOT_FOUND = "I don't know. The indexed documents do not contain an answer to that question."

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True, slots=True)
class Citation:
    number: int
    chunk_id: str
    source: str
    section: str
    page: int | None
    score: float

    def to_dict(self) -> dict[str, object]:
        return {
            "number": self.number,
            "chunk_id": self.chunk_id,
            "source": self.source,
            "section": self.section,
            "page": self.page,
            "score": round(self.score, 4),
        }


@dataclass(frozen=True, slots=True)
class Answer:
    text: str
    provider: str
    model: str
    citations: tuple[Citation, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "text": self.text,
            "provider": self.provider,
            "model": self.model,
            "citations": [citation.to_dict() for citation in self.citations],
        }


class Generator(Protocol):
    """Anything that can turn a question plus retrieved chunks into an answer."""

    name: str

    def generate(self, question: str, hits: list[SearchHit]) -> Answer: ...


def build_context(hits: list[SearchHit], max_chars: int = 6000) -> str:
    """Number the hits, keep provenance visible to the model, cap total length."""
    blocks: list[str] = []
    used = 0
    for number, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        where = chunk.section or "document"
        if chunk.page is not None:
            where = f"{where}, page {chunk.page}"
        block = f"[{number}] {chunk.source} ({where})\n{chunk.text}"
        if used + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        used += len(block) + 2
    return "\n\n".join(blocks)


def citations_for(hits: list[SearchHit]) -> tuple[Citation, ...]:
    return tuple(
        Citation(
            number=number,
            chunk_id=hit.chunk.id,
            source=hit.chunk.source,
            section=hit.chunk.section,
            page=hit.chunk.page,
            score=hit.score,
        )
        for number, hit in enumerate(hits, start=1)
    )


def _message_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts)
    return str(content)


class OllamaGenerator:
    """Real generation through a local Ollama server."""

    name = "ollama"

    def __init__(self, model: str = "llama3.2", base_url: str = "http://localhost:11434") -> None:
        from langchain_ollama import ChatOllama

        self.model = model
        self._llm = ChatOllama(model=model, base_url=base_url, temperature=0)

    def generate(self, question: str, hits: list[SearchHit]) -> Answer:
        if not hits:
            return Answer(text=NOT_FOUND, provider=self.name, model=self.model)
        prompt = PROMPT_TEMPLATE.format(context=build_context(hits), question=question)
        message = self._llm.invoke(prompt)
        text = _message_text(message.content).strip()
        log_event(logger, "generation.done", provider=self.name, model=self.model, chars=len(text))
        return Answer(
            text=text or NOT_FOUND,
            provider=self.name,
            model=self.model,
            citations=citations_for(hits),
        )


class ExtractiveGenerator:
    """Offline stand-in: the best-matching sentences of the retrieved context.

    Deterministic, dependency-free, and honest about what it is: it does not
    reason, it selects. It exists so the retrieval path can be exercised and
    tested without a model server.
    """

    name = "extractive-stub"

    def __init__(self, max_sentences: int = 3, max_chars: int = 700) -> None:
        self.max_sentences = max_sentences
        self.max_chars = max_chars
        self.model = "extractive"

    def generate(self, question: str, hits: list[SearchHit]) -> Answer:
        if not hits:
            return Answer(text=NOT_FOUND, provider=self.name, model=self.model)
        terms = set(tokenize(question))
        scored: list[tuple[float, int, str]] = []
        for position, hit in enumerate(hits):
            for sentence in _SENTENCE.split(hit.chunk.text.replace("\n", " ")):
                sentence = sentence.strip()
                if len(sentence) < 25:
                    continue
                tokens = tokenize(sentence)
                if not tokens:
                    continue
                overlap = sum(1 for token in tokens if token in terms)
                if overlap == 0:
                    continue
                scored.append((overlap / (len(tokens) ** 0.5), position, sentence))
        if not scored:
            return Answer(
                text=NOT_FOUND,
                provider=self.name,
                model=self.model,
                citations=citations_for(hits),
            )
        scored.sort(key=lambda item: (-item[0], item[1]))
        chosen = sorted(scored[: self.max_sentences], key=lambda item: item[1])
        pieces: list[str] = []
        total = 0
        for _, _, sentence in chosen:
            if total + len(sentence) > self.max_chars:
                break
            pieces.append(sentence)
            total += len(sentence)
        text = " ".join(pieces) or NOT_FOUND
        log_event(logger, "generation.done", provider=self.name, sentences=len(pieces))
        return Answer(
            text=text,
            provider=self.name,
            model=self.model,
            citations=citations_for(hits),
        )


def build_generator(provider: str, model: str, base_url: str) -> Generator:
    if provider == "extractive":
        return ExtractiveGenerator()
    if provider == "ollama":
        return OllamaGenerator(model=model, base_url=base_url)
    msg = f"unknown llm provider {provider!r}"
    raise ValueError(msg)
