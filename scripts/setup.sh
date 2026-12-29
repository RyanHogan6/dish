#!/usr/bin/env bash
# One-command local setup for Dish. Does not download THINGS-EEG2 or DINOv3 weights.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "python3 is required." >&2
  exit 1
fi

echo "Using $($PYTHON -c 'import sys; print(sys.executable, sys.version.split()[0])')"

if [[ ! -d .venv ]]; then
  echo "Creating .venv"
  "$PYTHON" -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

mkdir -p data/weights data/raw data/extracted data/cache results/figures third_party

if [[ ! -d third_party/dinov3/.git ]]; then
  echo "Cloning DINOv3 code (weights are separate)"
  git clone --depth 1 https://github.com/facebookresearch/dinov3.git third_party/dinov3
else
  echo "DINOv3 code already present"
fi

WEIGHTS="data/weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
if [[ -f "$WEIGHTS" ]]; then
  echo "Found DINOv3 weights at $WEIGHTS"
elif [[ -f "$HOME/Downloads/dinov3_vits16_pretrain_lvd1689m-08c60483.pth" ]]; then
  echo "Copying DINOv3 weights from Downloads"
  cp "$HOME/Downloads/dinov3_vits16_pretrain_lvd1689m-08c60483.pth" "$WEIGHTS"
else
  cat <<'EOF'
DINOv3 weights are not in data/weights yet.
1. Accept the license: https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/
2. Download dinov3_vits16_pretrain_lvd1689m-08c60483.pth with wget
3. Place it in data/weights/
EOF
fi

echo "Running unit tests"
python -m pytest tests -q

echo
python scripts/check_setup.py
echo
echo "Setup finished. Next:"
echo "  source .venv/bin/activate"
echo "  python scripts/download_data.py --config configs/milestone1.yaml"
echo "  python scripts/run_milestone1.py --config configs/milestone1.yaml"
