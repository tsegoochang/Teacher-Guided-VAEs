#!/usr/bin/env bash
set -euo pipefail

# One-command final experiment runner.
# It prepares datasets and then runs:
#   1) CIFAR-10 full / no-alignment / rescue
#   2) CIFAR-100 per-seed-teacher full / no-alignment / rescue
#   3) CIFAR-100 baselines using the seed-0 per-seed teacher
#   4) Tiny-ImageNet-200 fixed-T0 full / no-alignment / rescue
#   5) summary collection and figure generation best-effort
#
# Recommended final run:
#   bash run_all_final_experiments.sh
#
# Quick final-protocol test with smaller epochs:
#   C10_FULL_EPOCHS=2 C10_NOALIGN_EPOCHS=2 C10_RESCUE_EPOCHS=2 \
#   C100_FULL_EPOCHS=2 C100_NOALIGN_EPOCHS=2 C100_RESCUE_EPOCHS=2 \
#   BASELINE_EPOCHS=2 BASELINE_POSTHOC_EPOCHS=1 \
#   TINY_SEARCH_WARMUP_EPOCHS=1 TINY_FULL_EPOCHS=2 TINY_NOALIGN_EPOCHS=2 TINY_RESCUE_EPOCHS=2 \
#   bash run_all_final_experiments.sh

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
EXPROOT="${EXPROOT:-${ROOT_DIR}/final_runs/${RUN_TAG}}"
SEEDS="${SEEDS:-0 1 2}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-0}"

mkdir -p "$EXPROOT/logs"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"

log_and_run() {
  local name="$1"; shift
  echo "============================================================"
  echo "[$name]"
  echo "============================================================"
  "$@" 2>&1 | tee "$EXPROOT/logs/${name}.log"
}

echo "[info] EXPROOT=$EXPROOT"
echo "[info] SEEDS=$SEEDS"
echo "[info] package root=$ROOT_DIR"

echo "[0/5] prepare datasets in package-local paths"
python tools/prepare_datasets.py --datasets all 2>&1 | tee "$EXPROOT/logs/prepare_datasets.log"

C10_OUTROOT="${C10_OUTROOT:-${EXPROOT}/cifar10_full_noalign_rescue}"
C100_OUTROOT="${C100_OUTROOT:-${EXPROOT}/cifar100_perseed_teacher}"
C100_BASELINES_OUTROOT="${C100_BASELINES_OUTROOT:-${EXPROOT}/cifar100_baselines_seed0_teacher}"
TINY_OUTROOT="${TINY_OUTROOT:-${EXPROOT}/tiny_fixedT0_3seed}"
FIG_OUTDIR="${FIG_OUTDIR:-${EXPROOT}/figures}"

log_and_run "cifar10_full_noalign_rescue" env \
  OUTROOT="$C10_OUTROOT" \
  SEED="${C10_SEED:-0}" \
  WARMUP_EPOCHS="${C10_WARMUP_EPOCHS:-8}" \
  FULL_EPOCHS="${C10_FULL_EPOCHS:-50}" \
  NOALIGN_EPOCHS="${C10_NOALIGN_EPOCHS:-50}" \
  RESCUE_EPOCHS="${C10_RESCUE_EPOCHS:-50}" \
  BATCH_SIZE="$BATCH_SIZE" \
  bash code/cifar10/run_cifar10_full_noalign_rescue.sh

log_and_run "cifar100_perseed_teacher" env \
  OUTROOT="$C100_OUTROOT" \
  SEEDS="$SEEDS" \
  SEARCH_WARMUP_EPOCHS="${C100_SEARCH_WARMUP_EPOCHS:-0}" \
  FULL_EPOCHS="${C100_FULL_EPOCHS:-50}" \
  NOALIGN_EPOCHS="${C100_NOALIGN_EPOCHS:-15}" \
  RESCUE_EPOCHS="${C100_RESCUE_EPOCHS:-50}" \
  BATCH_SIZE="$BATCH_SIZE" \
  NUM_WORKERS="$NUM_WORKERS" \
  TEACHER_CANDIDATE_RUNS="${C100_TEACHER_CANDIDATE_RUNS:-3}" \
  TEACHER_N_INIT="${C100_TEACHER_N_INIT:-3}" \
  TEACHER_TAU_GRID="${C100_TEACHER_TAU_GRID:-1.20,1.00,0.95,0.90}" \
  TEACHER_PCA_GRID="${C100_TEACHER_PCA_GRID:-32,48,64}" \
  TEACHER_REG_COVAR_GRID="${C100_TEACHER_REG_COVAR_GRID:-1e-4,1e-5}" \
  bash code/cifar100/run_cifar100_perseed_teacher_3seed.sh

C100_BASELINE_ASSETS="${C100_BASELINE_ASSETS:-${C100_OUTROOT}/seed0/teacher_seed0}"
log_and_run "cifar100_baselines" env \
  ASSETS_DIR="$C100_BASELINE_ASSETS" \
  OUTROOT="$C100_BASELINES_OUTROOT" \
  SEED="${BASELINE_SEED:-0}" \
  EPOCHS="${BASELINE_EPOCHS:-30}" \
  POSTHOC_EPOCHS="${BASELINE_POSTHOC_EPOCHS:-5}" \
  RUN_VQ="${RUN_VQ:-1}" \
  BATCH_SIZE="$BATCH_SIZE" \
  NUM_WORKERS="$NUM_WORKERS" \
  bash code/cifar100/run_cifar100_baselines.sh

log_and_run "tiny_fixedT0_3seed" env \
  OUTROOT="$TINY_OUTROOT" \
  SEEDS="$SEEDS" \
  SEARCH_WARMUP_EPOCHS="${TINY_SEARCH_WARMUP_EPOCHS:-3}" \
  FULL_EPOCHS="${TINY_FULL_EPOCHS:-50}" \
  NOALIGN_EPOCHS="${TINY_NOALIGN_EPOCHS:-15}" \
  RESCUE_EPOCHS="${TINY_RESCUE_EPOCHS:-50}" \
  BATCH_SIZE="$BATCH_SIZE" \
  EVAL_BATCH_SIZE="${TINY_EVAL_BATCH_SIZE:-256}" \
  NUM_WORKERS="${TINY_NUM_WORKERS:-2}" \
  TEACHER_CANDIDATE_RUNS="${TINY_TEACHER_CANDIDATE_RUNS:-2}" \
  TEACHER_N_INIT="${TINY_TEACHER_N_INIT:-1}" \
  TEACHER_MAX_ITER="${TINY_TEACHER_MAX_ITER:-200}" \
  TEACHER_TAU_GRID="${TINY_TEACHER_TAU_GRID:-1.1,1.0,0.9}" \
  TEACHER_PCA_GRID="${TINY_TEACHER_PCA_GRID:-32,64}" \
  TEACHER_REG_COVAR_GRID="${TINY_TEACHER_REG_COVAR_GRID:-1e-3,1e-4,1e-5}" \
  bash code/tinyimage200/run_tiny_fixedT0_3seed_noanchor.sh

mkdir -p "$FIG_OUTDIR"
python tools/collect_summaries.py \
  --roots "$C10_OUTROOT" "$C100_OUTROOT" "$C100_BASELINES_OUTROOT" "$TINY_OUTROOT" \
  --out "$FIG_OUTDIR/summary_table.csv" \
  2>&1 | tee "$EXPROOT/logs/collect_summaries.log" || true
python tools/plot_tcsc_results.py \
  --roots "$C100_OUTROOT" "$TINY_OUTROOT" "$C10_OUTROOT" \
  --outdir "$FIG_OUTDIR" \
  2>&1 | tee "$EXPROOT/logs/plot_tcsc_results.log" || true

echo "[done] all final experiments finished"
echo "[done] EXPROOT=$EXPROOT"
echo "[done] CIFAR-100 per-seed teacher assets: $C100_OUTROOT/seed*/teacher_seed*"
echo "[done] Figures/summaries: $FIG_OUTDIR"
