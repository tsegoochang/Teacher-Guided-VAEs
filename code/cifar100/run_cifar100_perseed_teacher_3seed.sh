#!/usr/bin/env bash
set -euo pipefail

# Reproduce CIFAR-100 per-seed-teacher training sweep.
# Difference from run_cifar100_fixed_teacher_3seed.sh:
#   each seed performs its own warm-up + teacher search, then runs
#   full / no-alignment / rescue using that seed's own teacher.
#
# Default dataset path:
#   code/cifar100/data
# Usage from this directory:
#   SEEDS="0 1 2" ./run_cifar100_perseed_teacher_3seed.sh
# Or from package root:
#   bash code/cifar100/run_cifar100_perseed_teacher_3seed.sh

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PIPE="${SCRIPT_DIR}/cifar100_3gpu_parallel_resume_pipeline.py"
DATA_ROOT="${DATA_ROOT:-${SCRIPT_DIR}/data}"
OUTROOT="${OUTROOT:-${SCRIPT_DIR}/results/cifar100_perseed_teacher_$(date +%Y%m%d_%H%M%S)}"
SEEDS="${SEEDS:-0 1 2}"

SEARCH_WARMUP_EPOCHS="${SEARCH_WARMUP_EPOCHS:-0}"
FULL_EPOCHS="${FULL_EPOCHS:-50}"
NOALIGN_EPOCHS="${NOALIGN_EPOCHS:-15}"
RESCUE_EPOCHS="${RESCUE_EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-0}"

TEACHER_CANDIDATE_RUNS="${TEACHER_CANDIDATE_RUNS:-3}"
TEACHER_N_INIT="${TEACHER_N_INIT:-3}"
TEACHER_TAU_GRID="${TEACHER_TAU_GRID:-1.20,1.00,0.95,0.90}"
TEACHER_PCA_GRID="${TEACHER_PCA_GRID:-32,48,64}"
TEACHER_REG_COVAR_GRID="${TEACHER_REG_COVAR_GRID:-1e-4,1e-5}"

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

find_checkpoint_last() {
  local base="$1"
  find "$base" -type f -name "checkpoint_last.pt" | sort | tail -n 1 || true
}

if [[ ! -d "$DATA_ROOT" ]]; then
  echo "ERROR: CIFAR-100 data directory not found at $DATA_ROOT" >&2
  echo "Run from package root: python tools/prepare_datasets.py --datasets cifar100" >&2
  exit 2
fi

mkdir -p "$OUTROOT/logs"
echo "[info] OUTROOT=$OUTROOT"
echo "[info] DATA_ROOT=$DATA_ROOT"
echo "[info] SEEDS=$SEEDS"
echo "[info] each seed searches its own teacher"
python -m py_compile "$PIPE"

for SEED in $SEEDS; do
  echo "============================================================"
  echo "[seed ${SEED}] per-seed teacher search + full/noalign/rescue"
  echo "============================================================"

  SEED_DIR="${OUTROOT}/seed${SEED}"
  TEACHER_DIR="${SEED_DIR}/teacher_seed${SEED}"
  FULL_DIR="${SEED_DIR}/full_run"
  NOALIGN_DIR="${SEED_DIR}/noalign_run_15"
  RESCUE_ASSETS="${SEED_DIR}/rescue_from_noalign_assets_15"
  RESCUE_DIR="${SEED_DIR}/rescue_full_from_noalign_run_15"
  LOGDIR="${SEED_DIR}/logs"
  mkdir -p "$TEACHER_DIR" "$LOGDIR"

  if [[ ! -f "$TEACHER_DIR/teacher_gmm.pkl" ]]; then
    echo "[seed ${SEED}][1/4] search teacher for this seed"
    python -u "$PIPE" \
      --phase search_only \
      --outdir "$TEACHER_DIR" \
      --data-root "$DATA_ROOT" \
      --warmup-epochs "$SEARCH_WARMUP_EPOCHS" \
      --batch-size "$BATCH_SIZE" \
      --num-workers "$NUM_WORKERS" \
      --seed "$SEED" \
      --teacher-candidate-runs "$TEACHER_CANDIDATE_RUNS" \
      --teacher-n-init "$TEACHER_N_INIT" \
      --teacher-tau-grid "$TEACHER_TAU_GRID" \
      --teacher-pca-grid "$TEACHER_PCA_GRID" \
      --teacher-reg-covar-grid "$TEACHER_REG_COVAR_GRID" \
      2>&1 | tee "$LOGDIR/search_teacher_seed${SEED}.log"

    [[ -f "$TEACHER_DIR/best_teacher_gmm.pkl" && ! -f "$TEACHER_DIR/teacher_gmm.pkl" ]] && copy_asset "$TEACHER_DIR/best_teacher_gmm.pkl" "$TEACHER_DIR/teacher_gmm.pkl"
    [[ -f "$TEACHER_DIR/best_teacher_selection.json" && ! -f "$TEACHER_DIR/teacher_selection.json" ]] && copy_asset "$TEACHER_DIR/best_teacher_selection.json" "$TEACHER_DIR/teacher_selection.json"
    [[ -f "$TEACHER_DIR/best_base_after_search.pt" && ! -f "$TEACHER_DIR/base_after_search.pt" ]] && copy_asset "$TEACHER_DIR/best_base_after_search.pt" "$TEACHER_DIR/base_after_search.pt"
  else
    echo "[seed ${SEED}][1/4] teacher already exists at $TEACHER_DIR; reuse it"
  fi

  echo "[seed ${SEED}][2/4] full with seed-specific teacher"
  python -u "$PIPE" \
    --phase run_variant \
    --assets-dir "$TEACHER_DIR" \
    --variant full \
    --outdir "$FULL_DIR" \
    --data-root "$DATA_ROOT" \
    --seed "$SEED" \
    --warmup-epochs 0 \
    --train-epochs "$FULL_EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    2>&1 | tee "$LOGDIR/full.log"

  echo "[seed ${SEED}][3/4] noalign with seed-specific teacher"
  python -u "$PIPE" \
    --phase run_variant \
    --assets-dir "$TEACHER_DIR" \
    --variant noalign \
    --outdir "$NOALIGN_DIR" \
    --data-root "$DATA_ROOT" \
    --seed "$SEED" \
    --warmup-epochs 0 \
    --train-epochs "$NOALIGN_EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    2>&1 | tee "$LOGDIR/noalign.log"

  echo "[seed ${SEED}][4/4] prepare rescue assets and rescue from noalign"
  rm -rf "$RESCUE_ASSETS"
  mkdir -p "$RESCUE_ASSETS"
  copy_asset "$TEACHER_DIR/teacher_gmm.pkl" "$RESCUE_ASSETS/teacher_gmm.pkl"
  copy_asset "$TEACHER_DIR/teacher_selection.json" "$RESCUE_ASSETS/teacher_selection.json"
  CKPT="$(find_checkpoint_last "$NOALIGN_DIR")"
  if [[ -z "$CKPT" ]]; then
    echo "ERROR: no checkpoint_last.pt found under $NOALIGN_DIR" >&2
    exit 2
  fi
  # Rescue should start from the collapsed no-align checkpoint but retain the same teacher.
  copy_asset "$CKPT" "$RESCUE_ASSETS/base_after_search.pt"

  python -u "$PIPE" \
    --phase run_variant \
    --assets-dir "$RESCUE_ASSETS" \
    --variant full \
    --outdir "$RESCUE_DIR" \
    --data-root "$DATA_ROOT" \
    --seed "$SEED" \
    --warmup-epochs 0 \
    --train-epochs "$RESCUE_EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    2>&1 | tee "$LOGDIR/rescue.log"
done

echo "[done] OUTROOT=$OUTROOT"
