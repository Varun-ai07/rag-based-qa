# The original notebooks

These two notebooks are the project as it was first built, in January 2026. They
are kept unchanged as the record of the work. The runnable code now lives in
`src/ragqa/`; nothing here is imported by the package or by the tests.

## `rag_single_document.ipynb`

The core RAG loop on one PDF (Reid Hoffman's *Impromptu*): `PyPDFLoader`, a
character splitter, `OllamaEmbeddings("nomic-embed-text")`, `FAISS.from_texts`,
`similarity_search`, and `load_qa_chain` with `llama3.2` in `stuff` and
`map_rerank` modes.

What the stored outputs show:

- Retrieval worked: `similarity_search` returned relevant passages.
- Answer quality was uneven. Asked "who is the book authored by?", the `stuff`
  chain answered "Wes Moore", then "co-authored by Reid Hoffman and Zoe
  Quinton", then said the author was not stated. With `k=20` it speculated about
  Michelle Obama. There was no way to tell retrieval error from generation
  error, because retrieval was never scored.
- Cell 30 retrieves documents for one question and asks a different one, so that
  answer is built from unrelated context.
- The code is not runnable as written: cell 2 has `def get_embeddings()` with no
  colon and no body, `PromptTemplate` is used in cell 44 without being imported,
  and two different absolute Windows paths (`C:\Users\example.pdf`,
  `C:\Users\Downloads\example.pdf`) stand in for the PDF.
- Cells 43-49 are a role-play prompt for an unrelated chatbot persona. They do
  not belong to this project and were dropped.

## `rag_multiple_documents.ipynb`

The same loop over a directory of `*.txt` files, stored in Chroma with
`persist_directory="db"`. The corpus was a folder of tech-news articles
(`C:\Users\darkw\PycharmProjects\LetsBegin\HTML`), including a Pando funding
story that the sample question asks about.

What the stored outputs show:

- It answered "Pando raised $45 million in total" from two chunks of one article.
- `vectordb.persist()` is a no-op on current Chroma: persistence is automatic and
  the call is deprecated. The `db` directory was never committed, so a fresh
  clone had no index.
- `qa_chain(query)` (cell 28) uses the removed `Chain.__call__` signature, and
  `qa_chain.invoke(query)` (cell 29) passes a bare string where LangChain expects
  `{"query": ...}`. Both cells fail on current LangChain.
- `retriever.search_type` (cell 22) no longer exists on a `VectorStoreRetriever`.
- The `while True: input()` loop is a notebook-only interface.

## Where the code went

| Notebook piece | Now |
| --- | --- |
| `PyPDFLoader` / `DirectoryLoader` | `ragqa.documents.load_documents` |
| `RecursiveCharacterTextSplitter` / `CharacterTextSplitter` | `ragqa.chunking.StructureAwareChunker` |
| `OllamaEmbeddings` | `ragqa.embeddings.build_embedder` |
| `FAISS` / `Chroma` + `persist_directory` | `ragqa.store.FaissStore` (index + chunks + manifest) |
| `similarity_search` / `as_retriever` | `ragqa.retrieval.Retriever` |
| `load_qa_chain` / `RetrievalQA` | `ragqa.generation` prompt + generator |
| `input()` loop | `ragqa` CLI (`query`) |
| (nothing) | `ragqa.evaluation` |

To run the same pipeline the notebooks demonstrated, offline:

```bash
ragqa ingest notebooks --index /tmp/notebooks-index \
  --embedding-provider hashing --llm-provider extractive
ragqa query "What chunk size did the notebook use?" --index /tmp/notebooks-index \
  --embedding-provider hashing --llm-provider extractive
```
