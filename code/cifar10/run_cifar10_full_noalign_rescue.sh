#!/usr/bin/env bash
set -euo pipefail

# Full / no-alignment / rescue for CIFAR-10.
# Default dataset path:
#   code/cifar10/data
# Rescue resumes from the no-alignment checkpoint and reuses the no-alignment teacher.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR"
PY_SCRIPT="${PROJECT_DIR}/code/train_cifar10_tcsc.py"
DATA_ROOT="${DATA_ROOT:-${SCRIPT_DIR}/data}"
OUTROOT="${OUTROOT:-${SCRIPT_DIR}/results/cifar10_full_noalign_rescue_$(date +%Y%m%d_%H%M%S)}"
SEED="${SEED:-0}"
WARMUP_EPOCHS="${WARMUP_EPOCHS:-8}"
FULL_EPOCHS="${FULL_EPOCHS:-50}"
NOALIGN_EPOCHS="${NOALIGN_EPOCHS:-50}"
RESCUE_EPOCHS="${RESCUE_EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-128}"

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

mkdir -p "$OUTROOT"
python -m py_compile "$PY_SCRIPT"

echo "[1/3] CIFAR-10 full"
python -u "$PY_SCRIPT" \
  --dataset cifar10 \
  --mode full \
  --data-root "$DATA_ROOT" \
  --outdir "$OUTROOT/full" \
  --seed "$SEED" \
  --epochs "$FULL_EPOCHS" \
  --warmup-epochs "$WARMUP_EPOCHS" \
  --batch-size "$BATCH_SIZE"

echo "[2/3] CIFAR-10 noalign"
python -u "$PY_SCRIPT" \
  --dataset cifar10 \
  --mode noalign \
  --data-root "$DATA_ROOT" \
  --outdir "$OUTROOT/noalign" \
  --seed "$SEED" \
  --epochs "$NOALIGN_EPOCHS" \
  --warmup-epochs "$WARMUP_EPOCHS" \
  --batch-size "$BATCH_SIZE"

echo "[3/3] CIFAR-10 prepare rescue assets"
RESCUE_ASSETS="$OUTROOT/rescue_assets_from_noalign"
rm -rf "$RESCUE_ASSETS"
mkdir -p "$RESCUE_ASSETS"
copy_asset "$OUTROOT/noalign/checkpoint_last.pt" "$RESCUE_ASSETS/checkpoint_last.pt"
copy_asset "$OUTROOT/noalign/teacher_gmm.pkl" "$RESCUE_ASSETS/teacher_gmm.pkl"

echo "[3/3] CIFAR-10 rescue from noalign"
python -u "$PY_SCRIPT" \
  --dataset cifar10 \
  --mode full \
  --data-root "$DATA_ROOT" \
  --outdir "$OUTROOT/rescue_from_noalign" \
  --seed "$SEED" \
  --epochs "$RESCUE_EPOCHS" \
  --warmup-epochs 0 \
  --batch-size "$BATCH_SIZE" \
  --resume-model "$RESCUE_ASSETS/checkpoint_last.pt" \
  --resume-teacher "$RESCUE_ASSETS/teacher_gmm.pkl"

python "$PROJECT_DIR/code/make_paper_assets.py"
echo "[done] OUTROOT=$OUTROOT"
