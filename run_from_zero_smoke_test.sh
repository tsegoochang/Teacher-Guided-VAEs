#!/usr/bin/env bash
set -euo pipefail

# Fresh-environment smoke-test entry point.
#
# It performs:
#   1. optional dataset migration from DATASET_SRC
#   2. dependency installation/check
#   3. dataset download/preparation for missing datasets
#   4. all smoke tests
#
# Example:
#   bash run_from_zero_smoke_test.sh
#
# With existing datasets:
#   DATASET_SRC=/data COPY_MODE=copy bash run_from_zero_smoke_test.sh
#   DATASET_SRC=/data COPY_MODE=symlink bash run_from_zero_smoke_test.sh
#
# If PyTorch is missing and you accept PyPI defaults:
#   INSTALL_TORCH=1 bash run_from_zero_smoke_test.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p logs
LOG="logs/from_zero_smoke_$(date +%Y%m%d_%H%M%S).log"
echo "$LOG" > logs/latest_smoke_log.txt

set -o pipefail
{
  echo "============================================================"
  echo "[FROM ZERO SMOKE TEST]"
  echo "[START] $(date)"
  echo "[PWD] $SCRIPT_DIR"
  echo "[LOG] $LOG"
  echo "============================================================"

  echo "[1/4] dataset migration if DATASET_SRC is set"
  bash migrate_datasets.sh

  echo "============================================================"
  echo "[2/4] install/check requirements"
  echo "============================================================"
  bash install_requirements.sh

  echo "============================================================"
  echo "[3/4] prepare/download datasets"
  echo "============================================================"
  python tools/prepare_datasets.py --datasets all

  echo "============================================================"
  echo "[4/4] run all smoke tests"
  echo "============================================================"
  bash run_all_smoke_tests.sh

  echo "============================================================"
  echo "[FROM ZERO SMOKE TEST DONE] $(date)"
  echo "============================================================"
} 2>&1 | tee -a "$LOG"
