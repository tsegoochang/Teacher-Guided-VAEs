#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

export PYTHONUNBUFFERED=1

echo "[0/4] prepare datasets in package-local paths"
python tools/prepare_datasets.py --datasets all

echo "[1/4] CIFAR-10 smoke"
bash code/cifar10/run_cifar10_smoke_2epochs.sh

echo "[2/4] CIFAR-100 per-seed-teacher smoke"
bash code/cifar100/run_cifar100_perseed_teacher_smoke_2epochs.sh

echo "[3/4] CIFAR-100 baselines smoke using seed0 per-seed teacher"
ASSETS_DIR="${ROOT_DIR}/code/cifar100/results/smoke_cifar100_perseed_teacher_2epochs/seed0/teacher_seed0" \
bash code/cifar100/run_cifar100_baselines_smoke_2epochs.sh

echo "[4/4] Tiny-ImageNet-200 fixed-T0 smoke"
bash code/tinyimage200/run_tiny_smoke_2epochs.sh

echo "[done] all smoke tests finished"
