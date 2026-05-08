#!/usr/bin/env bash
set -euo pipefail

# Reproduce Tiny-ImageNet-200 fixed-T0 no-anchor/no-freeze experiments.
# Default dataset path:
#   code/tinyimage200/data/tiny-imagenet-200
# Usage from this directory:
#   SEEDS="0 1 2" ./run_tiny_fixedT0_3seed_noanchor.sh
# Or from package root:
#   bash code/tinyimage200/run_tiny_fixedT0_3seed_noanchor.sh

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PIPE_SEARCH="${SCRIPT_DIR}/tinyimagenet200_resume_pipeline.py"
PIPE_T0="${SCRIPT_DIR}/tinyimagenet200_fixedT0_pipeline.py"
CACHE_T0="${SCRIPT_DIR}/cache_fixed_T0_labels.py"
SUM="${SCRIPT_DIR}/summarize_fixedT0_seed.py"

TINY_ROOT="${TINY_ROOT:-${SCRIPT_DIR}/data/tiny-imagenet-200}"
OUTROOT="${OUTROOT:-${SCRIPT_DIR}/results/tiny_fixedT0_$(date +%Y%m%d_%H%M%S)}"
SEEDS="${SEEDS:-0 1 2}"

SEARCH_WARMUP_EPOCHS="${SEARCH_WARMUP_EPOCHS:-3}"
FULL_EPOCHS="${FULL_EPOCHS:-50}"
NOALIGN_EPOCHS="${NOALIGN_EPOCHS:-15}"
RESCUE_EPOCHS="${RESCUE_EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-128}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-256}"
NUM_WORKERS="${NUM_WORKERS:-2}"
LR="${LR:-1e-4}"
LAMBDA_ALIGN="${LAMBDA_ALIGN:-2.0}"

TEACHER_CANDIDATE_RUNS="${TEACHER_CANDIDATE_RUNS:-2}"
TEACHER_N_INIT="${TEACHER_N_INIT:-1}"
TEACHER_MAX_ITER="${TEACHER_MAX_ITER:-200}"
TEACHER_TAU_GRID="${TEACHER_TAU_GRID:-1.1,1.0,0.9}"
TEACHER_PCA_GRID="${TEACHER_PCA_GRID:-32,64}"
TEACHER_REG_COVAR_GRID="${TEACHER_REG_COVAR_GRID:-1e-3,1e-4,1e-5}"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"

copy_asset() {
  local src="$1"
  local dst="$2"
  if [[ ! -e "$src" ]]; then
    echo "ERROR: required asset not found: $src" >&2
    exit 2
  fi
  mkdir -p "$(dirname "$dst")"
  # In some pipelines best_* and canonical filenames may already be the same
  # file, symlink, or hardlink. Plain cp then aborts with:
  #   cp: 'src' and 'dst' are the same file
  # Treat that case as already satisfied.
  if [[ -e "$dst" && "$src" -ef "$dst" ]]; then
    echo "[copy_asset] skip same file: $src -> $dst"
    return 0
  fi
  cp -fL "$src" "$dst"
}

if [[ ! -f "$TINY_ROOT/wnids.txt" ]]; then
  echo "ERROR: Tiny-ImageNet-200 not found at $TINY_ROOT" >&2
  echo "Run from package root: python tools/prepare_datasets.py --datasets tinyimagenet200" >&2
  exit 2
fi

mkdir -p "$OUTROOT"
echo "[info] OUTROOT=$OUTROOT"
echo "[info] SEEDS=$SEEDS"
echo "[info] TINY_ROOT=$TINY_ROOT"

python -m py_compile "$PIPE_SEARCH" "$PIPE_T0" "$CACHE_T0"

for SEED in $SEEDS; do
  echo "============================================================"
  echo "[seed ${SEED}] start"
  echo "============================================================"

  SEED_DIR="${OUTROOT}/seed${SEED}"
  TEACHER_DIR="${SEED_DIR}/teacher_seed${SEED}"
  LOGDIR="${SEED_DIR}/logs"
  FULL_DIR="${SEED_DIR}/full_fixedT0_noanchor_noleak"
  NOALIGN_DIR="${SEED_DIR}/noalign_fixedT0_noanchor_15"
  RESCUE_ASSETS="${SEED_DIR}/rescue_assets_fixedT0_from_noalign_15"
  RESCUE_DIR="${SEED_DIR}/rescue_fixedT0_noanchor_from_noalign_15"

  mkdir -p "$TEACHER_DIR" "$LOGDIR"

  echo "[seed ${SEED}][1/5] fresh teacher search"
  python -u "$PIPE_SEARCH" \
    --phase search_only \
    --tiny-root "$TINY_ROOT" \
    --outdir "$TEACHER_DIR" \
    --seed "$SEED" \
    --warmup-epochs "$SEARCH_WARMUP_EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --eval-batch-size "$EVAL_BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --teacher-candidate-runs "$TEACHER_CANDIDATE_RUNS" \
    --teacher-n-init "$TEACHER_N_INIT" \
    --teacher-max-iter "$TEACHER_MAX_ITER" \
    --teacher-tau-grid "$TEACHER_TAU_GRID" \
    --teacher-pca-grid "$TEACHER_PCA_GRID" \
    --teacher-reg-covar-grid "$TEACHER_REG_COVAR_GRID" \
    --search-train-subset 20000 \
    --teacher-search-items 20000 \
    --teacher-search-val-items 5000 \
    --teacher-min-component-frac 0.001 \
    2>&1 | tee "$LOGDIR/search_teacher_seed${SEED}.log"

  copy_asset "$TEACHER_DIR/best_teacher_gmm.pkl" "$TEACHER_DIR/teacher_gmm.pkl"
  copy_asset "$TEACHER_DIR/best_teacher_selection.json" "$TEACHER_DIR/teacher_selection.json"
  copy_asset "$TEACHER_DIR/best_base_after_search.pt" "$TEACHER_DIR/base_after_search.pt"

  echo "[seed ${SEED}][2/5] cache fixed T0 labels"
  python -u "$CACHE_T0" \
    --tiny-root "$TINY_ROOT" \
    --teacher-dir "$TEACHER_DIR" \
    --batch-size "$EVAL_BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    2>&1 | tee "$LOGDIR/cache_fixed_T0_labels.log"

  echo "[seed ${SEED}][3/5] full fixedT0"
  python -u "$PIPE_T0" \
    --phase run_variant \
    --tiny-root "$TINY_ROOT" \
    --assets-dir "$TEACHER_DIR" \
    --variant full \
    --outdir "$FULL_DIR" \
    --seed "$SEED" \
    --warmup-epochs 0 \
    --train-epochs "$FULL_EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --eval-batch-size "$EVAL_BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --lr "$LR" \
    --lambda-align "$LAMBDA_ALIGN" \
    --lambda-anchor 0.0 \
    --late-refine-mult 1.0 \
    --eval-metrics-max 8192 \
    --fixed-teacher-target \
    2>&1 | tee "$LOGDIR/full_fixedT0_noanchor_noleak.log"

  echo "[seed ${SEED}][4/5] noalign fixedT0"
  python -u "$PIPE_T0" \
    --phase run_variant \
    --tiny-root "$TINY_ROOT" \
    --assets-dir "$TEACHER_DIR" \
    --variant noalign \
    --outdir "$NOALIGN_DIR" \
    --seed "$SEED" \
    --warmup-epochs 0 \
    --train-epochs "$NOALIGN_EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --eval-batch-size "$EVAL_BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --lr "$LR" \
    --lambda-align "$LAMBDA_ALIGN" \
    --lambda-anchor 0.0 \
    --late-refine-mult 1.0 \
    --eval-metrics-max 8192 \
    --fixed-teacher-target \
    2>&1 | tee "$LOGDIR/noalign_fixedT0_noanchor_15.log"

  echo "[seed ${SEED}][5/5] rescue from noalign"
  rm -rf "$RESCUE_ASSETS"
  mkdir -p "$RESCUE_ASSETS"
  copy_asset "$TEACHER_DIR/teacher_gmm.pkl" "$RESCUE_ASSETS/teacher_gmm.pkl"
  copy_asset "$TEACHER_DIR/teacher_selection.json" "$RESCUE_ASSETS/teacher_selection.json"
  copy_asset "$NOALIGN_DIR/checkpoint_last.pt" "$RESCUE_ASSETS/base_after_search.pt"
  copy_asset "$TEACHER_DIR/base_after_search.pt" "$RESCUE_ASSETS/fixed_teacher_base.pt"
  copy_asset "$TEACHER_DIR/fixed_T0_train.npy" "$RESCUE_ASSETS/fixed_T0_train.npy"
  copy_asset "$TEACHER_DIR/fixed_T0_val.npy" "$RESCUE_ASSETS/fixed_T0_val.npy"
  copy_asset "$TEACHER_DIR/fixed_T0_train_report.json" "$RESCUE_ASSETS/fixed_T0_train_report.json"
  copy_asset "$TEACHER_DIR/fixed_T0_val_report.json" "$RESCUE_ASSETS/fixed_T0_val_report.json"

  python -u "$PIPE_T0" \
    --phase run_variant \
    --tiny-root "$TINY_ROOT" \
    --assets-dir "$RESCUE_ASSETS" \
    --variant full \
    --outdir "$RESCUE_DIR" \
    --seed "$SEED" \
    --warmup-epochs 0 \
    --train-epochs "$RESCUE_EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --eval-batch-size "$EVAL_BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --lr "$LR" \
    --lambda-align "$LAMBDA_ALIGN" \
    --lambda-anchor 0.0 \
    --late-refine-mult 1.0 \
    --eval-metrics-max 8192 \
    --fixed-teacher-target \
    2>&1 | tee "$LOGDIR/rescue_fixedT0_noanchor_from_noalign_15.log"

  python "$SUM" --outroot "$SEED_DIR"
done

python "$SCRIPT_DIR/collect_fixedT0_3seed_table.py" "$OUTROOT" || true
echo "[done] OUTROOT=$OUTROOT"
