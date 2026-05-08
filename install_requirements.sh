#!/usr/bin/env bash
set -euo pipefail

# Safe dependency installer for the TCSC reproducibility package.
#
# Default:
#   - install/update non-PyTorch Python dependencies from requirements.txt
#   - check torch and torchvision imports
#   - DO NOT reinstall PyTorch by default to avoid breaking a CUDA-matched stack
#
# Optional:
#   INSTALL_TORCH=1 bash install_requirements.sh
#
# If your server requires a specific CUDA PyTorch wheel, install PyTorch from
# the official PyTorch selector first, then run this script without INSTALL_TORCH=1.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

python - <<'PY'
import sys
print("[python]", sys.version.replace("\n", " "))
PY

echo "[1/3] upgrading pip tooling"
python -m pip install -U pip setuptools wheel

echo "[2/3] installing core non-PyTorch requirements"
python -m pip install -r requirements.txt

echo "[3/3] checking PyTorch / torchvision"
if python - <<'PY'
import torch
import torchvision
print("[torch]", torch.__version__)
print("[torchvision]", torchvision.__version__)
print("[cuda available]", torch.cuda.is_available())
if torch.cuda.is_available():
    print("[cuda device]", torch.cuda.get_device_name(0))
PY
then
  echo "[done] PyTorch/torchvision are importable."
else
  echo "[warn] PyTorch/torchvision are not importable."
  if [[ "${INSTALL_TORCH:-0}" == "1" ]]; then
    echo "[install] INSTALL_TORCH=1 detected; installing torch torchvision torchaudio from PyPI defaults."
    python -m pip install torch torchvision torchaudio
    python - <<'PY'
import torch
import torchvision
print("[torch]", torch.__version__)
print("[torchvision]", torchvision.__version__)
print("[cuda available]", torch.cuda.is_available())
if torch.cuda.is_available():
    print("[cuda device]", torch.cuda.get_device_name(0))
PY
  else
    cat <<'MSG'

PyTorch/torchvision are missing.

Recommended:
  - On an existing GPU server, first check whether torch is already installed.
  - For a specific CUDA version, install PyTorch manually from the official selector.
  - Or, if you accept PyPI defaults, run:

      INSTALL_TORCH=1 bash install_requirements.sh

Then rerun:
      bash run_all_smoke_tests.sh

MSG
    exit 1
  fi
fi

echo "[done] dependency check complete."
