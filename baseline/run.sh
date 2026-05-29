#!/usr/bin/env bash
set -euo pipefail

# --- Optional self-detach (survives SSH logout) ---
# Usage: bash baseline/run.sh --detach
# Re-invokes under nohup+setsid, logs to baseline/bamboo-fsl/logs/run-<ts>.log
if [[ "${1:-}" == "--detach" ]]; then
    LOG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/bamboo-fsl" && pwd)/logs"
    mkdir -p "$LOG_DIR"
    LOG_FILE="$LOG_DIR/run-$(date +%Y%m%d-%H%M%S).log"
    echo "[run.sh] Detaching; logs: $LOG_FILE"
    nohup setsid bash "${BASH_SOURCE[0]}" >"$LOG_FILE" 2>&1 < /dev/null &
    echo "[run.sh] PID: $!"
    exit 0
fi

# --- Config ---
DATASET_URL=""              # TODO: fill in the dataset zip URL before running
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/bamboo-fsl" && pwd)"
cd "$PROJECT_DIR"

# --- 1. Prerequisite tools (distro-agnostic — no install attempts) ---
missing=()
for cmd in python3 wget unzip nvidia-smi; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        missing+=("$cmd")
    fi
done
if (( ${#missing[@]} > 0 )); then
    echo "[run.sh] ERROR: missing required tools: ${missing[*]}" >&2
    echo "[run.sh] Install them via your distro's package manager. Examples:" >&2
    echo "[run.sh]   Debian/Ubuntu: apt-get install -y python3 python3-venv wget unzip" >&2
    echo "[run.sh]   RHEL/Rocky:    dnf install -y python3 wget unzip" >&2
    echo "[run.sh]   Alpine:        apk add python3 py3-venv wget unzip" >&2
    echo "[run.sh] (nvidia-smi ships with the NVIDIA driver — pick a GPU image.)" >&2
    exit 1
fi

# --- 2. Python version check (torch 2.11.0+cu128 supports cp310-cp313) ---
PY_MM="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
case "$PY_MM" in
    3.10|3.11|3.12|3.13)
        echo "[run.sh] Python $(python3 --version) OK"
        ;;
    *)
        echo "[run.sh] ERROR: torch 2.11.0+cu128 needs Python 3.10-3.13. Found $PY_MM." >&2
        echo "[run.sh] Install a compatible Python via your distro and re-run." >&2
        exit 1
        ;;
esac

# --- 3. NVIDIA driver/GPU log ---
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader \
    | sed 's/^/[run.sh] GPU: /'

# --- 4. Python venv ---
if [ ! -d .venv ]; then
    if ! python3 -m venv .venv 2>/dev/null; then
        echo "[run.sh] ERROR: 'python3 -m venv' failed." >&2
        echo "[run.sh] On Debian/Ubuntu you may need: apt-get install -y python3-venv" >&2
        echo "[run.sh] On Alpine: apk add py3-venv" >&2
        exit 1
    fi
fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip

# --- 5. Install all dependencies (torch family + cu128 index live in requirements.txt) ---
pip install -r requirements.txt

# --- 6. CUDA sanity check ---
python - <<'PY'
import sys, torch
if not torch.cuda.is_available():
    sys.exit("[run.sh] CUDA not available to torch. Check NVIDIA driver "
             "(cu128 needs a recent driver) and that the cu128 wheels installed.")
print(f"[run.sh] torch={torch.__version__} cuda_runtime={torch.version.cuda} "
      f"device={torch.cuda.get_device_name(0)} count={torch.cuda.device_count()}")
PY

# --- 7. Download dataset (skip if already present) ---
mkdir -p data results
if [ ! -f organized_backup.zip ]; then
    if [ -z "$DATASET_URL" ]; then
        echo "[run.sh] ERROR: DATASET_URL is empty. Set it at the top of run.sh." >&2
        exit 1
    fi
    wget -O organized_backup.zip "$DATASET_URL"     # <- TODO: need faster! 
fi

# --- 8. Extract (zip root is organized/<location>/<species>/*.jpg) ---
if [ ! -d data/bamboo ]; then
    unzip -q organized_backup.zip -d data/      # <- TODO: need faster!
    mv data/organized data/bamboo   
fi

# --- 9. Validate ---
python scripts/validate_data.py \
    --root data/bamboo \
    --out results/dataset_manifest.json

# --- 10. Train ---
# To resume after a kill, append:
#   training.resume_from=checkpoints/baseline/checkpoint_last.pt
python scripts/train.py \
    dataset.root=data/bamboo \
    experiment_name=baseline
