#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
EPOCHS="${EPOCHS:-2}" POSTHOC_EPOCHS="${POSTHOC_EPOCHS:-1}" RUN_VQ="${RUN_VQ:-0}" \
OUTROOT="${OUTROOT:-${SCRIPT_DIR}/results/smoke_cifar100_baselines_2epochs}" \
bash "$SCRIPT_DIR/run_cifar100_baselines.sh"
