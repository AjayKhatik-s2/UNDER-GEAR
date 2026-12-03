#!/usr/bin/env bash
# Install UnderGear Pipeline 2 on an Ubuntu GPU VM. Safe to run again.
# Usage: bash scripts/setup_gcp.sh [DATA_ROOT]     (default /mnt/undergear)
set -euo pipefail

DATA_ROOT="${1:-/mnt/undergear}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if ! command -v nvidia-smi >/dev/null || ! nvidia-smi >/dev/null; then
  echo "ERROR: no working NVIDIA driver. Follow step 3 of docs/GCP_SETUP.md first." >&2
  exit 1
fi
if ! mountpoint -q "$DATA_ROOT"; then
  echo "ERROR: $DATA_ROOT is not a mounted disk. Follow step 4 of docs/GCP_SETUP.md first." >&2
  exit 1
fi

sudo apt-get update
sudo apt-get install -y python3-venv python3-pip ffmpeg tmux
python3 -c 'import sys; v = sys.version_info[:2]; sys.exit(0 if (3, 10) <= v <= (3, 12) else f"Python 3.10 to 3.12 required, found {v}")'

mkdir -p "$DATA_ROOT"/{input,weights,output}
python3 -m venv "$DATA_ROOT/venv"
# shellcheck disable=SC1091
source "$DATA_ROOT/venv/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r "$ROOT/requirements-gcp.txt"
python -m pip freeze > "$DATA_ROOT/installed-packages.txt"

cat > "$DATA_ROOT/env.sh" <<EOF
export UNDERGEAR_DATA_ROOT="$DATA_ROOT"
source "$DATA_ROOT/venv/bin/activate"
EOF
echo
echo "Installed. In every new shell run:  source $DATA_ROOT/env.sh"
