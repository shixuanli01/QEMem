#!/bin/bash
# Build the LoCoMo memory store with NEMORI memory construction.
#   bash scripts/build_memory.sh <locomo10.json> [config.json]
# Prerequisites (see README): `docker compose up -d`, embedding server on $EMBEDDING_BASE_URL,
# LLM_MODEL, LLM_BASE_URL, and LLM_API_KEY. The store is written to Postgres and Qdrant.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${1:?locomo10.json}; CONFIG=${2:-configs/memory.json}
export DATABASE_URL=${DATABASE_URL:-postgresql://nemori:nemori@127.0.0.1:15432/nemori}
export QDRANT_URL=${QDRANT_URL:-127.0.0.1} QDRANT_PORT=${QDRANT_PORT:-16333}
export EMBEDDING_BASE_URL=${EMBEDDING_BASE_URL:-http://127.0.0.1:18080/v1} EMBEDDING_API_KEY=${EMBEDDING_API_KEY:-local}
mkdir -p logs
python tools/build_memory.py --data "$DATA" --config "$CONFIG" --batch-size 1 --max-workers ${BUILD_WORKERS:-10} \
  2>&1 | tee logs/build_memory.log
