"""Structure-aware chunking.

The notebooks used ``CharacterTextSplitter(separator="\\n")`` and
``RecursiveCharacterTextSplitter`` with fixed character counts. Those split
mid-sentence and mid-code-block, and they threw away the heading a passage
belonged to. This splitter:

* parses a document into blocks (headings, fenced code, paragraphs),
* groups blocks under their heading path and prefixes each chunk with that path,
* packs blocks up to ``chunk_size`` without breaking a block,
* splits an oversized block only at sentence or line boundaries, with overlap,
* never breaks a fenced code block unless that block alone exceeds the budget.

Every chunk keeps its source, section breadcrumb, page (for PDFs) and character
span, so an answer can cite exactly where it came from.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from ragqa.documents import SourceDocument

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_PY_BLOCK = re.compile(r"^(?:async\s+)?(def|class)\s+([A-Za-z_]\w*)")
_SENTENCE_BREAK = re.compile(r"[.!?]+[\"')\]]*\s+|\n\s*\n|\n")

BlockKind = Literal["heading", "code", "text"]


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrievable unit of text with provenance."""

    id: str
    text: str
    source: str
    section: str
    chunk_index: int
    start: int
    end: int
    page: int | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "text": self.text,
            "source": self.source,
            "section": self.section,
            "chunk_index": self.chunk_index,
            "start": self.start,
            "end": self.end,
            "page": self.page,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Chunk:
        return cls(
            id=str(data["id"]),
            text=str(data["text"]),
            source=str(data["source"]),
            section=str(data["section"]),
            chunk_index=int(data["chunk_index"]),  # type: ignore[arg-type]
            start=int(data["start"]),  # type: ignore[arg-type]
            end=int(data["end"]),  # type: ignore[arg-type]
            page=None if data.get("page") is None else int(data["page"]),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class _Block:
    kind: BlockKind
    level: int
    text: str
    start: int
    end: int


def _parse_blocks(text: str, mode: str = "markdown") -> list[_Block]:
    """Split raw text into heading, fenced-code and paragraph blocks with offsets.

    ``mode`` picks what counts as structure: Markdown headings and fences for
    Markdown and notebooks, ``def``/``class`` lines for Python, and nothing but
    blank lines for plain text and PDFs. Without this, a Python comment like
    ``# compute the score`` reads as a Markdown heading and shreds the file into
    fake sections.
    """
    lines = text.splitlines(keepends=True)
    blocks: list[_Block] = []
    offset = 0
    index = 0
    para: list[str] = []
    para_start = 0

    def flush() -> None:
        nonlocal para, para_start
        if para:
            body = "".join(para).strip()
            if body:
                start = para_start
                blocks.append(_Block("text", 0, body, start, offset))
            para = []

    while index < len(lines):
        line = lines[index]
        fence = _FENCE.match(line) if mode == "markdown" else None
        if fence:
            flush()
            start = offset
            marker = fence.group(1)
            code = [line]
            offset += len(line)
            index += 1
            while index < len(lines):
                code.append(lines[index])
                offset += len(lines[index])
                closing = _FENCE.match(lines[index])
                index += 1
                if (
                    closing
                    and closing.group(1)[0] == marker[0]
                    and len(closing.group(1)) >= len(marker)
                ):
                    break
            blocks.append(_Block("code", 0, "".join(code).rstrip("\n"), start, offset))
            continue
        heading_level = 0
        heading_text = ""
        if mode == "markdown":
            heading = _HEADING.match(line)
            if heading:
                heading_level = len(heading.group(1))
                heading_text = line.strip()
        elif mode == "python":
            definition = _PY_BLOCK.match(line)
            if definition:
                heading_level = 1
                heading_text = f"{definition.group(1)} {definition.group(2)}"
        if heading_level:
            flush()
            blocks.append(
                _Block("heading", heading_level, heading_text, offset, offset + len(line))
            )
            offset += len(line)
            index += 1
            continue
        if not line.strip():
            flush()
            offset += len(line)
            index += 1
            continue
        if not para:
            para_start = offset
        para.append(line)
        offset += len(line)
        index += 1
    flush()
    return blocks


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_BREAK.finditer(text):
        end = match.end()
        if text[start:end].strip():
            spans.append((start, end))
        start = end
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


def _line_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        spans.append((offset, offset + len(line)))
        offset += len(line)
    if offset < len(text):
        spans.append((offset, len(text)))
    return spans


def _merge_short(spans: list[tuple[int, int]], minimum: int) -> list[tuple[int, int]]:
    """Join tiny spans (a heading word, a stray line) onto the following span."""
    merged: list[tuple[int, int]] = []
    pending: tuple[int, int] | None = None
    for start, end in spans:
        if pending is not None:
            start, end = pending[0], end
            pending = None
        if end - start < minimum and end < spans[-1][1]:
            pending = (start, end)
            continue
        merged.append((start, end))
    if pending is not None:
        if merged:
            merged[-1] = (merged[-1][0], pending[1])
        else:
            merged.append(pending)
    return merged


def _hard_split(text: str, start: int, end: int, budget: int) -> list[tuple[int, int]]:
    """Cut one oversized span at whitespace, never past ``budget`` characters."""
    pieces: list[tuple[int, int]] = []
    cursor = start
    while cursor < end:
        limit = min(cursor + budget, end)
        if limit < end:
            cut = max(text.rfind(" ", cursor, limit), text.rfind("\n", cursor, limit))
            if cut > cursor + budget // 2:
                limit = cut
        pieces.append((cursor, limit))
        if limit >= end:
            break
        cursor = max(limit, cursor + 1)
    return pieces


def _pack(
    text: str,
    spans: list[tuple[int, int]],
    budget: int,
    overlap: int,
) -> list[tuple[int, int]]:
    """Greedily pack spans into pieces of at most ``budget`` characters."""
    pieces: list[tuple[int, int]] = []
    index = 0
    while index < len(spans):
        start, end = spans[index]
        last = index
        while last + 1 < len(spans) and spans[last + 1][1] - start <= budget:
            last += 1
            end = spans[last][1]
        if last == index and end - start > budget:
            pieces.extend(_hard_split(text, start, end, budget))
            index += 1
            continue
        pieces.append((start, end))
        index = last + 1
    if overlap <= 0 or len(pieces) < 2:
        return pieces
    widened: list[tuple[int, int]] = [pieces[0]]
    for position in range(1, len(pieces)):
        start, end = pieces[position]
        new_start = max(start - overlap, pieces[position - 1][0], widened[-1][0])
        while new_start < start and text[new_start].isspace():
            new_start += 1
        widened.append((new_start, end))
    return widened


class StructureAwareChunker:
    """Split documents into chunks that respect headings, paragraphs and code."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120) -> None:
        if chunk_size < 100:
            msg = "chunk_size must be at least 100"
            raise ValueError(msg)
        if not 0 <= chunk_overlap < chunk_size:
            msg = "chunk_overlap must be >= 0 and smaller than chunk_size"
            raise ValueError(msg)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, document: SourceDocument) -> list[Chunk]:
        mode = "markdown" if document.kind in {"markdown", "notebook"} else document.kind
        blocks = _parse_blocks(document.text, mode)
        # A single leading H1 is the document title, not a section: it would
        # otherwise be repeated in the breadcrumb of every chunk in the file.
        h1_count = sum(1 for block in blocks if block.kind == "heading" and block.level == 1)
        if h1_count == 1 and blocks and blocks[0].kind == "heading" and blocks[0].level == 1:
            blocks = blocks[1:]
        chunks: list[Chunk] = []
        heading_path: list[tuple[int, str]] = []
        group: list[_Block] = []
        group_section = "(preamble)"

        def emit() -> None:
            nonlocal group
            if group:
                chunks.extend(self._chunk_group(document, group_section, heading_path, group))
                group = []

        for block in blocks:
            if block.kind == "heading":
                emit()
                while heading_path and heading_path[-1][0] >= block.level:
                    heading_path.pop()
                heading_path.append((block.level, block.text.lstrip("#").strip()))
                group_section = " > ".join(title for _, title in heading_path)
                continue
            group.append(block)
        emit()
        return [
            self._with_index(document, chunk, position) for position, chunk in enumerate(chunks)
        ]

    def split_many(self, documents: list[SourceDocument]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for document in documents:
            chunks.extend(self.split(document))
        return chunks

    def _chunk_group(
        self,
        document: SourceDocument,
        section: str,
        heading_path: list[tuple[int, str]],
        blocks: list[_Block],
    ) -> list[Chunk]:
        breadcrumb = " > ".join(title for _, title in heading_path)
        prefix = f"{breadcrumb}\n\n" if breadcrumb else ""
        budget = max(200, self.chunk_size - len(prefix))
        chunks: list[Chunk] = []
        pending: list[tuple[int, int]] = []
        pending_len = 0
        pending_code = False

        def flush() -> None:
            nonlocal pending, pending_len, pending_code
            if not pending:
                return
            start, end = pending[0][0], pending[-1][1]
            body = document.text[start:end].strip()
            if body:
                chunks.append(
                    Chunk(
                        id="",
                        text=f"{prefix}{body}",
                        source=document.source,
                        section=section,
                        chunk_index=0,
                        start=start,
                        end=end,
                        page=document.page,
                    )
                )
            pending = []
            pending_len = 0
            pending_code = False

        for block in blocks:
            if block.end - block.start > budget:
                flush()
                spans = (
                    _line_spans(block.text) if block.kind == "code" else _sentence_spans(block.text)
                )
                spans = _merge_short(spans, minimum=60)
                opening = ""
                if block.kind == "code":
                    first_line = (
                        block.text.splitlines()[0].strip() if block.text.splitlines() else ""
                    )
                    if _FENCE.match(first_line):
                        opening = first_line
                for start, end in _pack(block.text, spans, budget, self.chunk_overlap):
                    body = block.text[start:end].strip()
                    if not body:
                        continue
                    if opening:
                        # A code block that has to be split is re-fenced in every
                        # part, so no chunk ever contains half a fence.
                        if not body.startswith(opening):
                            body = f"{opening}\n{body}"
                        if not body.endswith("```") and not body.endswith("~~~"):
                            body = f"{body}\n```"
                    chunks.append(
                        Chunk(
                            id="",
                            text=f"{prefix}{body}",
                            source=document.source,
                            section=section,
                            chunk_index=0,
                            start=block.start + start,
                            end=block.start + end,
                            page=document.page,
                        )
                    )
                continue
            extra = 2 if pending else 0
            if pending and pending_len + block.end - block.start + extra > budget:
                flush()
            # Two code blocks are separate units: packing them together buries a
            # short cell inside an unrelated one and dilutes both the embedding
            # and the lexical match.
            if block.kind == "code" and pending_code:
                flush()
            pending.append((block.start, block.end))
            pending_code = pending_code or block.kind == "code"
            pending_len += block.end - block.start + (2 if len(pending) > 1 else 0)
        flush()
        return chunks

    @staticmethod
    def _with_index(document: SourceDocument, chunk: Chunk, position: int) -> Chunk:
        # A PDF is one document per page, so the position alone would repeat
        # across pages and collapse them onto one id downstream.
        if document.page is None:
            chunk_id = f"{document.source}#{position:04d}"
        else:
            chunk_id = f"{document.source}#p{document.page:04d}-{position:04d}"
        return Chunk(
            id=chunk_id,
            text=chunk.text,
            source=chunk.source,
            section=chunk.section,
            chunk_index=position,
            start=chunk.start,
            end=chunk.end,
            page=chunk.page,
        )
