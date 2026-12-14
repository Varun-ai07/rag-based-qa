# RAG QA

Ask questions about your own documents and get answers grounded in them, with the passage each
answer came from, down to the section and the PDF page. Retrieval and citation are the design;
the wording still comes from the model, and a small model can be wrong about text it retrieved
correctly.

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Version](https://img.shields.io/badge/version-1.0.0-blue)](https://github.com/Varun-ai07/rag-based-qa/releases)
[![Tests](https://img.shields.io/badge/tests-offline%20suite-brightgreen)](tests/)
[![Models](https://img.shields.io/badge/models-local%20Ollama-black)](https://ollama.com)

```
documents -> chunks -> FAISS
question  -> search -> answer
```

A small, complete RAG pipeline in one Python package: a CLI, a persistent index, a retrieval
evaluation harness, and no API keys anywhere.

## At a glance

| Part | Choice |
| --- | --- |
| Loads | Markdown, text, reStructuredText, Python, notebooks, PDF |
| Chunking | on document structure, not fixed windows |
| Embeddings | `nomic-embed-text` locally, or an offline stub |
| Store | FAISS, exact search, persisted with a manifest |
| Retrieval | vector similarity fused with BM25 |
| Answers | Ollama model, citations to file, section and page |
| Python | 3.12 or newer |

## Quickstart

This README documents version 1.0.0, the v3 build, which is published on the `release/1.0.0`
branch. `main` still holds the notebook-era version, so clone the branch rather than `main`:

```bash
git clone -b release/1.0.0 https://github.com/Varun-ai07/rag-based-qa.git
cd rag-based-qa
```

Check `pyproject.toml` says `version = "1.0.0"` before going further.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

In a second terminal, start Ollama and pull the two models:

```bash
ollama serve
ollama pull nomic-embed-text
ollama pull llama3.2
```

Index this repository's own documentation and ask a question it answers:

```bash
ragqa ingest . --index index --glob '**/*.md' --glob '**/*.ipynb'
ragqa query "Which vector store does the project use?"
ragqa info --index index
```

That indexes four shipped files, `README.md`, `notebooks/README.md` and the two notebooks, which
is the same corpus the evaluation set is written against.

`ingest` reports what it did:

```console
$ ragqa ingest . --index index --glob '**/*.md' --glob '**/*.ipynb'
Indexed 4 documents into index
  dimensions: 768
  embedder:   ollama:nomic-embed-text
  sources:    4 file(s)
```

The chunk count is left out of that recording because it moves with the text: `ragqa info
--index index` prints it for your own corpus. The figures further down were measured on the
113-chunk corpus that shipped with v3.

`query` prints the answer, the retrieved chunks with both score components, and the citations:

```console
Question: Which vector store does the project use?

Answer (ollama/llama3.2):
  The project stores chunks in FAISS using an inner-product index over normalised
  vectors [1].

Retrieved 4 chunk(s) with ollama:nomic-embed-text in 1.83s:
[1] score=0.7412  README.md  § Index format  chars 512-690

Citations:
[1] README.md § Index format (README.md#0004)
```

## What it does

- Loads Markdown, text, reStructuredText, Python, Jupyter notebooks (markdown and code cells,
  stored outputs ignored) and PDFs, one document per page.
- Chunks on document structure: headings become section breadcrumbs, fenced code blocks are
  never cut in half, oversized paragraphs split at sentence boundaries.
- Indexes into FAISS with cosine similarity over normalised vectors, and saves the chunk text
  and its provenance next to the vectors.
- Retrieves with vector similarity and BM25 together, so an identifier such as `TextLoader` and
  a paraphrase both land.
- Answers with a numbered context and citations back to file, section and page.
- Scores retrieval with hit rate, recall, MRR and nDCG against a labelled set.

## Commands

| Command | What it does |
| --- | --- |
| `ragqa ingest PATH` | Chunk, embed and index a file or directory |
| `ragqa query "QUESTION"` | Retrieve and answer |
| `ragqa eval` | Score retrieval on a labelled JSONL set |
| `ragqa info` | Print the index manifest |

`ingest` takes `--glob`, `--chunk-size`, `--chunk-overlap`, `--json`. `query` takes
`-k/--top-k`, `--min-score`, `--lexical-weight`, `--chunk-chars` (`0` prints whole chunks),
`--json`. `eval` takes `--dataset`, `-k`, `--lexical-weight`, `--json`.

Global flags come before the subcommand: `--index`, `--embedding-provider`, `--llm-provider`,
`--log-level`, `--log-format`.

```bash
ragqa --index docs-index query "How does the retriever combine scores?" -k 6
ragqa --embedding-provider hashing --llm-provider extractive query "What is chunking?"
```

## Real models and offline stubs

Both defaults are local, and both can be replaced by a stub that needs no server.

| Setting | Real (default) | Offline stub |
| --- | --- | --- |
| `RAGQA_EMBEDDING_PROVIDER` | `ollama`, `nomic-embed-text` | `hashing`, deterministic feature hashing |
| `RAGQA_LLM_PROVIDER` | `ollama`, `llama3.2` | `extractive`, quotes the best sentences |

The stubs exist so the pipeline, the CLI, the tests and the demo run on a machine with no model
server. They are labelled in the output (`embedder=hashing:2048`, `provider=extractive-stub`).
The hashing embedder matches words, not meaning: "car" and "automobile" do not land near each
other, and the extractive generator selects sentences instead of writing prose. Treat stub
answers as a check that retrieval works, not as answers.

## Configuration

Every setting is an environment variable with the `RAGQA_` prefix, optionally from a `.env`
file. `tests/test_config.py` fails if a setting is missing from `.env.example`.

| Variable | Default |
| --- | --- |
| `RAGQA_EMBEDDING_PROVIDER` | `ollama` |
| `RAGQA_LLM_PROVIDER` | `ollama` |
| `RAGQA_OLLAMA_BASE_URL` | `http://localhost:11434` |
| `RAGQA_OLLAMA_EMBED_MODEL` | `nomic-embed-text` |
| `RAGQA_OLLAMA_LLM_MODEL` | `llama3.2` |
| `RAGQA_HASHING_DIMENSIONS` | `2048` |
| `RAGQA_CHUNK_SIZE` / `RAGQA_CHUNK_OVERLAP` | `800` / `120` |
| `RAGQA_LEXICAL_WEIGHT` | `0.2` |
| `RAGQA_TOP_K` | `4` |
| `RAGQA_MIN_SCORE` | empty |
| `RAGQA_MAX_CONTEXT_CHARS` | `6000` |
| `RAGQA_INDEX_DIR` | `index` |
| `RAGQA_LOG_LEVEL` / `RAGQA_LOG_FORMAT` | `WARNING` / `text` |

`RAGQA_EMBED_DOCUMENT_PREFIX` and `RAGQA_EMBED_QUERY_PREFIX` exist for models trained with task
prefixes (`search_document: `, `search_query: `). Both are empty by default because they made no
reliable difference on this corpus.

## How retrieval works

An embedding blurs exact tokens. A question about `chunk_size=800` or `TextLoader` has to find a
literal identifier, and a 768-dimension vector is bad at that. BM25 is good at it and bad at
paraphrase. The retriever runs both over the same chunks and fuses the scores:

```
score = (1 - w) * vector_cosine / max_cosine + w * bm25 / max_bm25
```

`RAGQA_LEXICAL_WEIGHT` is `w`. Both component scores are kept on every hit and printed by the
CLI, so you can see which side found what. `--min-score` filters on the vector score, which is
comparable across queries; the fused score is a per-query ranking number.

Measured on the 113-chunk corpus that shipped with v3 (this README has since replaced the older
one, so a fresh ingest of this repository now yields a slightly larger index), k=4, real
`nomic-embed-text`:

| Config | hit@4 | mrr@4 | ndcg@4 |
| --- | --- | --- | --- |
| Vector only (`--lexical-weight 0`) | 0.600 | 0.525 | 0.543 |
| Hybrid, shipped default | 0.800 | 0.600 | 0.626 |

On the 15 held-out questions, written after the fusion was built and used only to check it:
0.733 vector-only, 0.800 hybrid. The gain is not tuning to the ten questions used to build it.

### Refusing when the corpus has no answer

`--min-score` drops hits below a vector-similarity floor. With no hits left, the generator
refuses without calling the model, which keeps most unanswerable questions from producing an
invented answer. It is a floor on retrieval, not a check on the words the model writes.

The floor belongs to the embedding model, not to this code. For `nomic-embed-text` on this
repository, labelled questions score 0.558 to 0.731 on their best chunk, while questions the
corpus cannot answer score 0.393 to 0.489. `scripts/demo.sh` passes `--min-score 0.52`, which
sits in that gap. It is not a default: on another corpus or another embedding model the numbers
move, so calibrate it from your own eval set.

## How chunking works

Fixed-size splitting cuts sentences and code in half. `ragqa.chunking` instead:

1. Parses the document into blocks: headings, fenced code, paragraphs.
2. Groups blocks under their heading path. A single leading `#` title is treated as the
   document title, not repeated in every chunk.
3. Prefixes each chunk with its section breadcrumb, so the heading travels into the embedding.
4. Packs blocks up to `chunk_size` without breaking a block.
5. Splits an oversized block only at sentence boundaries (prose) or line boundaries (code), with
   `chunk_overlap` characters of overlap. A code block that must be split is re-fenced.

Every chunk records `source`, `section`, `page` for PDFs, and its character span. `chunk_size`
bounds the content; overlap and the section prefix are added on top.

## Index format

An index directory holds three files:

- `index.faiss`, the vectors (`IndexFlatIP`, L2-normalised).
- `chunks.jsonl`, one JSON object per chunk: text plus provenance.
- `manifest.json`, the format version, dimensions, embedder label, chunking parameters, sources
  and creation time.

Querying an index with a different embedder than the one that built it raises instead of
returning quietly wrong results.

## Evaluating retrieval

Two labelled sets ship: `data/eval/questions.jsonl` (ten cases, used while tuning) and
`data/eval/questions-heldout.jsonl` (fifteen cases, written afterwards). One case per line:

```json
{"question": "Which embedding model do the notebooks use?",
 "relevant_sources": ["notebooks/rag_single_document.ipynb"],
 "must_contain": "nomic-embed-text"}
```

A chunk counts as relevant when its source matches and it contains `must_contain`. Labelling by
source and substring rather than by chunk id means the set survives a change to `chunk_size`.
Relevance is computed against the whole index, so `recall@k` is exact.

```bash
ragqa ingest . --index index --glob '*.md' --glob '**/*.ipynb'
ragqa eval --dataset data/eval/questions.jsonl -k 4
```

The report gives `hit@k`, `recall@k`, `mrr@k`, `ndcg@k` overall and per case, with a table that
names the failing questions. Run it before and after a chunking, embedding or fusion change;
that is the point of it. It scores retrieval, not answer wording.

## What was measured

Twenty-eight scenarios over real Ollama, covering documents, source code, PDFs, mixed folders
and questions that need two documents. The runs below are from this build.

| Corpus and question | Result |
| --- | --- |
| README plus notebooks, v3 113-chunk corpus, default chunk size | "800 characters", three cited chunks |
| off-corpus question | refused without calling the model |
| 13 Python files: how the retriever fuses scores | reproduced the line from `retrieval.py`, cited it |
| 3-page PDF: offline retention | "up to 30 days", cited page 2 |
| 3-page PDF: support price | "4800 rupees per seat", cited page 3 |
| 3-page PDF: sync port | "8443", cited page 1 |
| mixed folder, 7 formats: when the nightly reindex runs | "02:30 IST" from `operations.txt` |
| two documents: version 3.0 ship date and contents | both files cited in one answer |

This build also fixes a real defect found during that round: every page of a multi-page PDF
shared one chunk id, so the pages collapsed onto a single page. Page-level citations now point
at the page the text is on, and a regression test covers it. The same question that answered
"12 months" from the wrong page now answers "30 days" and cites page 2.

## Tests

```bash
pytest            # offline, under a second
ruff check .      # lint
ruff format --check .
```

The suite blocks sockets in `tests/conftest.py`, so a test that reaches for the network fails
instead of hanging. It builds real FAISS indexes in `tmp_path` using the hashing embedder and
the extractive generator. The recorded run reported with this build: **98 passed**. Recorded
result for the build, not a run made while writing this README.

## Docker

```bash
docker build -t ragqa .
docker run --rm -v "$PWD/docs:/data:ro" ragqa ingest /data --index /tmp/index
docker run --rm ragqa --help
```

The image runs as an unprivileged user and contains no model server. Point
`RAGQA_OLLAMA_BASE_URL` at a reachable Ollama, or use the stubs, to query inside the container.

## Project layout

```
src/ragqa/
  config.py          settings from env and .env
  documents.py       PDF, notebook and text loaders, file discovery
  chunking.py        structure-aware splitter
  embeddings.py      Ollama embedder and the hashing stub
  store.py           FAISS index, manifest, embedder guard
  retrieval.py       BM25, vector search, fusion, score floor
  generation.py      prompt, citations, Ollama and extractive generators
  evaluation.py      hit rate, recall, MRR, nDCG
  pipeline.py        ingest / query / evaluate orchestration
  cli.py             the `ragqa` command
data/eval/           labelled questions, tuning set and held-out set
scripts/demo.sh      the fixed five-question demo
notebooks/           the original notebooks, kept as the record
```

## From notebooks to a package

This started as two Colab notebooks, single-document RAG and multi-document RAG. They are kept
unchanged in `notebooks/`, with `notebooks/README.md` explaining what each one did. The package
replaces the parts that did not survive: absolute Windows paths, no entry point, imports that no
longer exist in current LangChain (`langchain.vectorstores`, `RetrievalQA`, `chain.run`),
character splitting, and a second vector store. Chroma was dropped, FAISS covers both notebooks,
and the index now persists with a manifest.

Deliberately not added: reranking, query rewriting, multi-index routing, a web UI.

## Limitations

- One store, exact search. Fine for thousands of chunks, not millions.
- No reranker and no query rewriting. A cross-encoder over the top 20 would be the next step.
- Notebook cells are chunked as text, not as cells, so a question that needs the surrounding
  cell context can still miss.
- One malformed file aborts the whole ingest run instead of being skipped. Remove it, or narrow
  `--glob`, and run again.
- Answer quality is not measured, only retrieval quality. That would need a model-based judge.
- PDF text extraction depends on `pypdf` and inherits its limits on scanned pages.
- The offline embedder is lexical. With the stub on this repository's docs: `hit@4` 0.700 on the
  tuning set and 0.667 on the held-out set, against 0.800 and 0.800 with real
  `nomic-embed-text`. Those numbers describe the stub, not the pipeline.

## Troubleshooting

**`EmbedderMismatchError` on query.** The index was built with a different embedder. Rebuild it,
or pass the same `--embedding-provider` that built it.

**Every query refuses.** `RAGQA_MIN_SCORE` is set too high for your embedding model, or the
corpus really has no answer. Check the retrieved scores with `--min-score` unset.

**Ingest finds nothing.** The default patterns cover Markdown, text, reStructuredText, Python,
notebooks and PDF. Use `--glob` for anything else.

**Ollama connection errors.** `ollama serve`, then `ollama pull nomic-embed-text`, or run with
`--embedding-provider hashing --llm-provider extractive`.

## License

MIT. See [LICENSE](LICENSE).
