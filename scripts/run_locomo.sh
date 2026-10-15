#!/bin/bash
# Run QEMem on LoCoMo (categories 1-4) and score it.
#   bash scripts/run_locomo.sh <locomo10.json> <out_dir> [conv-ids]
# Prerequisites (see README): embedding server on $EMBEDDING_BASE_URL, a memory store
# (MEMORY_STORE=postgres + DATABASE_URL, or MEMORY_STORE=json + MEMORY_STORE_JSON), and LLM service configuration.
# MEMORY_LLM_MODEL optionally overrides LLM_MODEL; MEMORY_JUDGE_MODEL selects the judge.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${1:?locomo10.json}; OUT=${2:?out_dir}; CONVS=${3:-}
JUDGE=${MEMORY_JUDGE_MODEL:-${MEMORY_LLM_MODEL:-${LLM_MODEL:-${OPENAI_MODEL:-}}}}
mkdir -p "$OUT"
python -m memory_pipeline.run --data "$DATA" --out "$OUT/results.json" ${CONVS:+--conv-ids $CONVS} --concurrency ${MEMORY_QA_CONCURRENCY:-14}
python -m memory_pipeline.evaluate --input "$OUT/results.json" --output "$OUT/metrics.json" --data "$DATA" --judge-model "$JUDGE"
