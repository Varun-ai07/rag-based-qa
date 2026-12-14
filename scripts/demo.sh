#!/usr/bin/env bash
# A small, fixed demo: index this repository's own documentation, then ask a
# handful of questions and print the answer, the retrieved chunks and the
# citations for each one.
#
# Providers come from the environment, so this runs the real local models with
# the defaults, or the offline stubs with:
#   RAGQA_EMBEDDING_PROVIDER=hashing RAGQA_LLM_PROVIDER=extractive scripts/demo.sh
set -euo pipefail
cd "$(dirname "$0")/.."

INDEX="${INDEX:-index}"
RAGQA="${RAGQA:-ragqa}"   # point this at .venv/bin/ragqa if the venv is not active
EMBEDDER="${RAGQA_EMBEDDING_PROVIDER:-ollama}"
K="${K:-3}"
# Refuse instead of answering when nothing in the index is close enough. 0.52 is
# calibrated for nomic-embed-text on this corpus: labelled questions score at
# least 0.558 on their best chunk, questions the corpus cannot answer score at
# most 0.489. It is a per-model number, so it is a demo flag, not a default.
MIN_SCORE="${MIN_SCORE:-0.52}"

echo "== building index in $INDEX with $EMBEDDER embeddings"
"$RAGQA" ingest . --index "$INDEX" --glob '*.md' --glob '**/*.ipynb'

while IFS= read -r question; do
  [ -z "$question" ] && continue
  echo
  echo "================================================================"
  "$RAGQA" query "$question" --index "$INDEX" -k "$K" --min-score "$MIN_SCORE" --chunk-chars 0
done <<'QUESTIONS'
What is the default chunk size setting?
What does the extractive generator actually do?
Which embedding model did the notebooks use?
How do I run the project in Docker?
Who won the 2022 FIFA World Cup?
QUESTIONS
