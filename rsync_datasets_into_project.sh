#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT="${CODE_ROOT:-/root/tcsc_repro_clean/code}"

C10_DST="$CODE_ROOT/cifar10/data/cifar-10-batches-py"
C100_DST="$CODE_ROOT/cifar100/data/cifar-100-python"
TINY_DST="$CODE_ROOT/tinyimage200/data/tiny-imagenet-200"

find_dataset_dir() {
  local name="$1"
  local dst="$2"

  # Prefer dataset directories directly under CODE_ROOT.
  if [[ -d "$CODE_ROOT/$name" ]]; then
    echo "$CODE_ROOT/$name"
    return 0
  fi

  # Otherwise search under CODE_ROOT, but exclude the destination itself.
  local found
  found="$(find "$CODE_ROOT" -type d -name "$name" \
    ! -path "$dst" \
    ! -path "$dst/*" \
    | head -n 1 || true)"

  if [[ -n "$found" ]]; then
    echo "$found"
    return 0
  fi

  return 1
}

sync_dataset() {
  local name="$1"
  local dst="$2"

  echo "============================================================"
  echo "[dataset] $name"
  echo "[target]  $dst"

  local src
  if ! src="$(find_dataset_dir "$name" "$dst")"; then
    echo "[ERROR] Cannot find dataset directory: $name under $CODE_ROOT" >&2
    return 2
  fi

  src="$(readlink -f "$src")"
  local dst_abs
  dst_abs="$(readlink -m "$dst")"

  echo "[source]  $src"

  if [[ "$src" == "$dst_abs" ]]; then
    echo "[skip] source and target are already the same directory."
    return 0
  fi

  mkdir -p "$dst"

  # Copy contents of source directory into target directory.
  rsync -a --info=progress2 "$src"/ "$dst"/

  echo "[done] $name synced."
}

sync_dataset "cifar-10-batches-py" "$C10_DST"
sync_dataset "cifar-100-python" "$C100_DST"
sync_dataset "tiny-imagenet-200" "$TINY_DST"

echo "============================================================"
echo "[VERIFY]"
echo "CIFAR-10:"
ls -ld "$C10_DST" || true
echo "CIFAR-100:"
ls -ld "$C100_DST" || true
echo "Tiny-ImageNet-200:"
ls -ld "$TINY_DST" || true

echo "============================================================"
echo "[EXPECTED FINAL PATHS]"
echo "$C10_DST"
echo "$C100_DST"
echo "$TINY_DST"
echo "============================================================"
