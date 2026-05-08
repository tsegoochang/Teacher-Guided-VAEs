#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SEED="${SEED:-0}" \
WARMUP_EPOCHS="${WARMUP_EPOCHS:-1}" \
FULL_EPOCHS="${FULL_EPOCHS:-2}" \
NOALIGN_EPOCHS="${NOALIGN_EPOCHS:-2}" \
RESCUE_EPOCHS="${RESCUE_EPOCHS:-2}" \
OUTROOT="${OUTROOT:-${SCRIPT_DIR}/results/smoke_cifar10_2epochs}" \
bash "$SCRIPT_DIR/run_cifar10_full_noalign_rescue.sh"
