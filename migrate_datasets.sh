#!/usr/bin/env bash
set -euo pipefail

# Copy or symlink existing datasets into this package's expected layout.
#
# Expected final layout:
#   code/cifar10/data
#   code/cifar100/data
#   code/tinyimage200/data/tiny-imagenet-200
#
# Usage examples:
#   DATASET_SRC=/data bash migrate_datasets.sh
#   DATASET_SRC=/root/datasets COPY_MODE=copy bash migrate_datasets.sh
#   DATASET_SRC=/root/datasets COPY_MODE=symlink bash migrate_datasets.sh
#
# Supported source layouts:
#   $DATASET_SRC/cifar-10-batches-py
#   $DATASET_SRC/cifar10/cifar-10-batches-py
#   $DATASET_SRC/CIFAR10/cifar-10-batches-py
#
#   $DATASET_SRC/cifar-100-python
#   $DATASET_SRC/cifar100/cifar-100-python
#   $DATASET_SRC/CIFAR100/cifar-100-python
#
#   $DATASET_SRC/tiny-imagenet-200
#   $DATASET_SRC/tinyimage200/tiny-imagenet-200
#   $DATASET_SRC/TinyImageNet/tiny-imagenet-200
#
# If DATASET_SRC is not given or a dataset is not found, nothing is copied for
# that dataset. The prepare_datasets.py script can download missing datasets.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DATASET_SRC="${DATASET_SRC:-}"
COPY_MODE="${COPY_MODE:-copy}"   # copy or symlink

C10_DST="$SCRIPT_DIR/code/cifar10/data"
C100_DST="$SCRIPT_DIR/code/cifar100/data"
TINY_DST="$SCRIPT_DIR/code/tinyimage200/data/tiny-imagenet-200"

mkdir -p "$C10_DST" "$C100_DST" "$(dirname "$TINY_DST")"

if [[ -z "$DATASET_SRC" ]]; then
  echo "[migrate] DATASET_SRC not set. Skipping migration."
  echo "[migrate] Missing datasets will be downloaded by tools/prepare_datasets.py."
  exit 0
fi

if [[ ! -d "$DATASET_SRC" ]]; then
  echo "[migrate] DATASET_SRC does not exist: $DATASET_SRC"
  exit 2
fi

find_first_dir() {
  local name
  for name in "$@"; do
    if [[ -d "$DATASET_SRC/$name" ]]; then
      echo "$DATASET_SRC/$name"
      return 0
    fi
  done
  return 1
}

copy_or_link_dir_contents() {
  local src="$1"
  local dst="$2"
  mkdir -p "$dst"
  if [[ "$COPY_MODE" == "symlink" ]]; then
    echo "[migrate] symlink contents: $src -> $dst"
    shopt -s dotglob nullglob
    for item in "$src"/*; do
      ln -sfn "$item" "$dst/$(basename "$item")"
    done
  else
    echo "[migrate] copy contents: $src -> $dst"
    cp -a "$src"/. "$dst"/
  fi
}

copy_or_link_whole_dir() {
  local src="$1"
  local dst="$2"
  if [[ "$COPY_MODE" == "symlink" ]]; then
    echo "[migrate] symlink dir: $src -> $dst"
    rm -rf "$dst"
    ln -sfn "$src" "$dst"
  else
    echo "[migrate] copy dir: $src -> $dst"
    rm -rf "$dst"
    mkdir -p "$(dirname "$dst")"
    cp -a "$src" "$dst"
  fi
}

echo "[migrate] source: $DATASET_SRC"
echo "[migrate] mode:   $COPY_MODE"

if C10_SRC=$(find_first_dir "cifar10/cifar-10-batches-py" "CIFAR10/cifar-10-batches-py" "cifar-10-batches-py"); then
  # torchvision expects cifar-10-batches-py inside DATA_ROOT
  mkdir -p "$C10_DST"
  if [[ "$(basename "$C10_SRC")" == "cifar-10-batches-py" ]]; then
    copy_or_link_whole_dir "$C10_SRC" "$C10_DST/cifar-10-batches-py"
  else
    copy_or_link_dir_contents "$(dirname "$C10_SRC")" "$C10_DST"
  fi
else
  echo "[migrate] CIFAR-10 not found under DATASET_SRC; will rely on downloader."
fi

if C100_SRC=$(find_first_dir "cifar100/cifar-100-python" "CIFAR100/cifar-100-python" "cifar-100-python"); then
  # torchvision expects cifar-100-python inside DATA_ROOT
  mkdir -p "$C100_DST"
  if [[ "$(basename "$C100_SRC")" == "cifar-100-python" ]]; then
    copy_or_link_whole_dir "$C100_SRC" "$C100_DST/cifar-100-python"
  else
    copy_or_link_dir_contents "$(dirname "$C100_SRC")" "$C100_DST"
  fi
else
  echo "[migrate] CIFAR-100 not found under DATASET_SRC; will rely on downloader."
fi

if TINY_SRC=$(find_first_dir "tinyimage200/tiny-imagenet-200" "TinyImageNet/tiny-imagenet-200" "tiny-imagenet-200"); then
  copy_or_link_whole_dir "$TINY_SRC" "$TINY_DST"
else
  echo "[migrate] Tiny-ImageNet-200 not found under DATASET_SRC; will rely on downloader."
fi

echo "[migrate] final expected paths:"
echo "  CIFAR-10:          $C10_DST"
echo "  CIFAR-100:         $C100_DST"
echo "  Tiny-ImageNet-200: $TINY_DST"
