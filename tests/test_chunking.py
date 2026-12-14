"""Structure-aware chunking: headings, code fences, size bounds, overlap."""

from __future__ import annotations

from ragqa.chunking import StructureAwareChunker
from ragqa.documents import SourceDocument
from tests.conftest import GUIDE


def _doc(text: str, source: str = "doc.md", page: int | None = None) -> SourceDocument:
    return SourceDocument(source=source, text=text, kind="markdown", page=page)


def test_sections_come_from_headings_and_skip_the_document_title() -> None:
    chunks = StructureAwareChunker(chunk_size=400, chunk_overlap=0).split(_doc(GUIDE))
    sections = {chunk.section for chunk in chunks}
    assert "Installation" in sections
    assert "Vector storage" in sections
    assert "Field Guide" not in sections
    vector_chunk = next(chunk for chunk in chunks if chunk.section == "Vector storage")
    assert vector_chunk.text.startswith("Vector storage\n\n")


def test_chunk_ids_are_deterministic_and_ordered() -> None:
    chunker = StructureAwareChunker(chunk_size=300, chunk_overlap=0)
    first = chunker.split(_doc(GUIDE))
    second = chunker.split(_doc(GUIDE))
    assert [chunk.id for chunk in first] == [chunk.id for chunk in second]
    assert [chunk.chunk_index for chunk in first] == list(range(len(first)))
    assert first[0].id == "doc.md#0000"


def test_no_chunk_exceeds_the_budget_plus_overlap() -> None:
    chunker = StructureAwareChunker(chunk_size=200, chunk_overlap=40)
    for chunk in chunker.split(_doc(GUIDE)):
        assert len(chunk.text) <= 200 + 40


def test_code_block_that_fits_is_kept_whole() -> None:
    code = "\n".join(f"value_{index} = compute({index})" for index in range(6))
    text = f"## Example\n\n```python\n{code}\n```\n"
    chunks = StructureAwareChunker(chunk_size=600, chunk_overlap=0).split(_doc(text))
    assert len(chunks) == 1
    assert chunks[0].text.count("```") == 2
    assert code in chunks[0].text


def test_oversized_code_block_splits_on_line_boundaries_and_stays_fenced() -> None:
    lines = [f"line_{index} = {index}  # padding padding padding" for index in range(40)]
    text = "## Example\n\n```python\n" + "\n".join(lines) + "\n```\n"
    chunks = StructureAwareChunker(chunk_size=220, chunk_overlap=0).split(_doc(text))
    assert len(chunks) > 1
    seen: list[str] = []
    for chunk in chunks:
        # every part is a complete, balanced code fence
        assert chunk.text.count("```") % 2 == 0
        body = chunk.text.split("```python", 1)[1].rsplit("```", 1)[0].strip()
        for line in body.splitlines():
            assert line in lines, line
            seen.append(line)
    assert sorted(seen) == sorted(lines)


def test_long_paragraph_splits_at_sentence_boundaries() -> None:
    sentences = [f"Sentence number {index} talks about retrieval quality." for index in range(20)]
    text = "## Prose\n\n" + " ".join(sentences) + "\n"
    chunks = StructureAwareChunker(chunk_size=200, chunk_overlap=0).split(_doc(text))
    assert len(chunks) > 1
    for chunk in chunks:
        body = chunk.text.split("\n\n", 1)[1]
        assert body.rstrip().endswith(".")


def test_overlap_widens_the_next_chunk_start() -> None:
    sentences = [f"Sentence number {index} talks about retrieval quality." for index in range(20)]
    text = "## Prose\n\n" + " ".join(sentences) + "\n"
    plain = StructureAwareChunker(chunk_size=220, chunk_overlap=0).split(_doc(text))
    overlapping = StructureAwareChunker(chunk_size=220, chunk_overlap=80).split(_doc(text))
    assert len(plain) == len(overlapping)
    assert overlapping[1].start < plain[1].start
    assert overlapping[1].end == plain[1].end


def test_all_paragraph_text_survives_chunking() -> None:
    text = (
        "# Title\n\nIntro sentence that should survive.\n\n"
        "## One\n\nFirst section body text.\n\n"
        "## Two\n\nSecond section body text.\n"
    )
    chunks = StructureAwareChunker(chunk_size=150, chunk_overlap=0).split(_doc(text))
    joined = " ".join(chunk.text for chunk in chunks)
    for phrase in (
        "Intro sentence that should survive.",
        "First section body text.",
        "Second section body text.",
    ):
        assert phrase in joined


def test_metadata_is_carried_through() -> None:
    document = SourceDocument(
        source="paper.pdf", text="Body text without headings.", kind="pdf", page=7
    )
    chunks = StructureAwareChunker(chunk_size=200, chunk_overlap=0).split(document)
    assert chunks[0].source == "paper.pdf"
    assert chunks[0].page == 7
    assert chunks[0].section == "(preamble)"
    assert chunks[0].text == "Body text without headings."


def test_empty_and_whitespace_documents_produce_nothing() -> None:
    chunker = StructureAwareChunker(chunk_size=200, chunk_overlap=0)
    assert chunker.split(_doc("")) == []
    assert chunker.split(_doc("   \n\n \t\n")) == []


def test_chunk_round_trips_through_dict() -> None:
    chunk = StructureAwareChunker(chunk_size=200, chunk_overlap=0).split(_doc(GUIDE))[0]
    assert type(chunk).from_dict(chunk.to_dict()) == chunk


def test_invalid_chunker_configuration_rejected() -> None:
    import pytest

    with pytest.raises(ValueError):
        StructureAwareChunker(chunk_size=50, chunk_overlap=0)
    with pytest.raises(ValueError):
        StructureAwareChunker(chunk_size=100, chunk_overlap=100)


def test_python_comments_are_not_headings() -> None:
    source = (
        '"""Module docstring."""\n\n'
        "# This comment must not become a section.\n\n"
        "def alpha() -> int:\n"
        '    """Docstring for alpha."""\n'
        "    return 1\n\n\n"
        "def beta() -> int:\n"
        "    return 2\n"
    )
    document = SourceDocument(source="module.py", text=source, kind="python")
    chunks = StructureAwareChunker(chunk_size=400, chunk_overlap=0).split(document)
    assert chunks
    assert all("This comment" not in chunk.section for chunk in chunks)
    assert any(chunk.section.startswith("def alpha") for chunk in chunks)
    assert any(chunk.section.startswith("def beta") for chunk in chunks)


def test_plain_text_and_pdf_have_no_sections() -> None:
    document = SourceDocument(
        source="notes.txt", text="# not a heading\n\nJust prose.", kind="text"
    )
    chunks = StructureAwareChunker(chunk_size=400, chunk_overlap=0).split(document)
    assert chunks[0].section == "(preamble)"
    assert chunks[0].text.startswith("# not a heading")


def test_two_code_blocks_are_never_packed_into_one_chunk() -> None:
    text = "## Cells\n\n```python\nprint('first')\n```\n\n```python\nprint('second')\n```\n"
    chunks = StructureAwareChunker(chunk_size=800, chunk_overlap=0).split(_doc(text))
    assert len(chunks) == 2
    assert "first" in chunks[0].text and "second" not in chunks[0].text
    assert "second" in chunks[1].text


def test_pdf_pages_get_unique_chunk_ids() -> None:
    pages = [
        SourceDocument(source="handbook.pdf", text="Page one text.", kind="pdf", page=1),
        SourceDocument(source="handbook.pdf", text="Page two text.", kind="pdf", page=2),
        SourceDocument(source="handbook.pdf", text="Page three text.", kind="pdf", page=3),
    ]
    chunks = StructureAwareChunker(chunk_size=200, chunk_overlap=0).split_many(pages)
    ids = [chunk.id for chunk in chunks]
    assert len(ids) == len(set(ids)) == 3
    assert chunks[0].id == "handbook.pdf#p0001-0000"
    assert chunks[2].page == 3
