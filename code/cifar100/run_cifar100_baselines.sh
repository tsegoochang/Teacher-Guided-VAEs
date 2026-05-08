#!/usr/bin/env bash
set -euo pipefail

# Run CIFAR-100 baselines against an existing fixed-teacher asset directory.
# Usage:
#   ASSETS_DIR=results/cifar100_fixed_teacher_xxx/fixed_teacher_assets ./run_cifar100_baselines.sh
#
# Smoke:
#   ASSETS_DIR=... EPOCHS=2 POSTHOC_EPOCHS=1 ./run_cifar100_baselines.sh

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SCRIPT="${SCRIPT_DIR}/cifar100_baseline_compare.py"
ASSETS_DIR="${ASSETS_DIR:-${SCRIPT_DIR}/results/smoke_cifar100_fixed_teacher_2epochs/fixed_teacher_assets}"
DATA_ROOT="${DATA_ROOT:-${SCRIPT_DIR}/data}"
OUTROOT="${OUTROOT:-${SCRIPT_DIR}/results/cifar100_baselines_$(date +%Y%m%d_%H%M%S)}"
SEED="${SEED:-0}"
EPOCHS="${EPOCHS:-30}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-0}"
DEVICE="${DEVICE:-auto}"
POSTHOC_EPOCHS="${POSTHOC_EPOCHS:-5}"
RUN_VQ="${RUN_VQ:-1}"

mkdir -p "${OUTROOT}/logs"

run_one () {
  local name="$1"; shift
  local outdir="${OUTROOT}/${name}"
  echo "============================================================"
  echo "[baseline] ${name}"
  echo "============================================================"
  PYTHONUNBUFFERED=1 python -u "$SCRIPT" \
    --phase run \
    --assets-dir "$ASSETS_DIR" \
    --data-root "$DATA_ROOT" \
    --outdir "$outdir" \
    --seed "$SEED" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --device "$DEVICE" \
    --posthoc-head-epochs "$POSTHOC_EPOCHS" \
    "$@" 2>&1 | tee "${OUTROOT}/logs/${name}.log"
}

run_one vanilla_beta1e-4 --variant vanilla --beta-kl 1e-4
run_one beta_1e-5       --variant beta --beta-kl 1e-5
run_one beta_1e-3       --variant beta --beta-kl 1e-3
run_one kl_anneal_1e-3  --variant kl_anneal --beta-kl 1e-3 --anneal-epochs 10
run_one freebits_003    --variant freebits --beta-kl 1e-4 --free-bits 0.03
run_one gmmvae_minimal  --variant gmmvae --beta-kl 1e-4 --cat-kl-weight 1.0
if [[ "$RUN_VQ" == "1" ]]; then
  run_one vqvae_simple --variant vqvae --vq-weight 1.0
fi

python -u "$SCRIPT" --phase summarize --outdir "$OUTROOT" | tee "$OUTROOT/baseline_summary.txt"
echo "[done] OUTROOT=$OUTROOT"
