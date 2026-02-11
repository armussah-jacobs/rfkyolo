#!/usr/bin/env bash
set -euo pipefail

echo "Starting task on host=$(hostname)"
nvidia-smi || true

: "${SHARD_ID:=${AZ_BATCH_TASK_ID:-0}}"
: "${NUM_SHARDS:=50}"  # default: one shard per video for 50 videos

python3 main.py \
  --account-url "${AZURE_STORAGE_ACCOUNT_URL:-}" \
  --connection-string "${AZURE_STORAGE_CONNECTION_STRING:-}" \
  --input-container "${INPUT_CONTAINER}" \
  --input-prefix "${INPUT_PREFIX:-}" \
  --output-container "${OUTPUT_CONTAINER}" \
  --output-prefix "${OUTPUT_PREFIX}" \
  --shard-id "${SHARD_ID}" \
  --num-shards "${NUM_SHARDS}" \
  --checkpoint-prefix "${CHECKPOINT_PREFIX:-}"
