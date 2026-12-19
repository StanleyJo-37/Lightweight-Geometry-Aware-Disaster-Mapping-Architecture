#!/usr/bin/env bash
# One-time (idempotent) setup for a RunPod pod with a network volume mounted at /workspace.
#
#   cd /workspace && git clone https://github.com/StanleyJo-37/ALASI---Disaster-Mapping.git
#   cd ALASI---Disaster-Mapping && bash ai/scripts/runpod_setup.sh
#
# On the network volume (/workspace, survives the pod):
#   - dataset                      -> $DATA_ROOT (default /workspace/data/RescueNet)
#   - checkpoints/results/logs     -> <repo>/ai/{ckpts,results,eval_results}, /workspace/logs
# On the container disk (rebuilt on each new pod, ~3 min; keeps ~10 GB off the volume quota):
#   - Python venv + uv cache       -> $LOCAL_DIR (default /opt/alasi)
# Re-running it on the same pod only re-checks things.
set -euo pipefail

VOLUME=${VOLUME:-/workspace}
REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
DATA_ROOT=${DATA_ROOT:-$VOLUME/data/RescueNet}
WEIGHTS=$REPO_DIR/ai/model/weights/yolo26m-sem.pt

# Venv, uv cache and Python go on the container disk: on the volume they count against its quota.
# /opt rather than /root/.cache, since some templates symlink ~/.cache onto /workspace.
LOCAL_DIR=${LOCAL_DIR:-/opt/alasi}
export VENV_DIR=${VENV_DIR:-$LOCAL_DIR/venv}
export UV_PROJECT_ENVIRONMENT=$VENV_DIR
export UV_INSTALL_DIR=$VOLUME/.uv/bin             # the uv binary itself is tiny
export UV_PYTHON_INSTALL_DIR=$LOCAL_DIR/python
export UV_CACHE_DIR=$LOCAL_DIR/uv-cache
export UV_LINK_MODE=hardlink                      # cache and venv share the container disk: no second copy
export UV_NO_MODIFY_PATH=1
export PATH=$UV_INSTALL_DIR:$PATH

step() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }

[[ -d $VOLUME ]] || { echo "No $VOLUME mount found: attach the network volume to the pod."; exit 1; }
[[ -f $REPO_DIR/.env ]] && { set -a; source "$REPO_DIR/.env"; set +a; }

on_volume() {   # true if path $1 (or its nearest existing parent) is on the same filesystem as $VOLUME
  local p=$1; while [[ ! -e $p ]]; do p=$(dirname "$p"); done
  [[ $(stat -L -c %d "$p") == $(stat -L -c %d "$VOLUME") ]]
}
mkdir -p "$(dirname "$VENV_DIR")" "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR"
for d in "$VENV_DIR" "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR"; do
  if on_volume "$d"; then
    echo "!! $d resolves onto the network volume ($(readlink -f "$d")); it would eat the volume quota."
    echo "   Point LOCAL_DIR (or VENV_DIR) at the container disk and re-run."
    exit 1
  fi
done

step "GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

step "uv"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv --version

step "Python environment (uv sync --frozen, from ai/uv.lock)"
cd "$REPO_DIR/ai"
uv sync --frozen --python 3.12

step "PyTorch sanity check on the GPU"
uv run --frozen python - <<'EOF'
import torch
assert torch.cuda.is_available(), "CUDA not available"
cap = torch.cuda.get_device_capability()
print(f"torch {torch.__version__} | CUDA {torch.version.cuda} | {torch.cuda.get_device_name()} sm_{cap[0]}{cap[1]}")
assert f"sm_{cap[0]}{cap[1]}" in torch.cuda.get_arch_list(), \
    f"this torch build has no kernels for sm_{cap[0]}{cap[1]}: {torch.cuda.get_arch_list()}"
x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
(x @ x).sum().item()
print("bf16 matmul OK")
EOF

step "YOLO weights"
if [[ ! -f $WEIGHTS ]]; then
  mkdir -p "$(dirname "$WEIGHTS")"
  # yolo26m-sem.pt is an official Ultralytics asset; try fetching it into place.
  (cd "$REPO_DIR/ai" && uv run --frozen python -c \
    "from ultralytics.utils.downloads import attempt_download_asset; attempt_download_asset('model/weights/yolo26m-sem.pt')") || true
fi
if [[ -f $WEIGHTS ]]; then
  ls -lh "$WEIGHTS"
else
  echo "!! $WEIGHTS is missing. Copy it from your machine, e.g.:"
  echo "   scp -P <port> -i ~/.ssh/id_ed25519 ai/model/weights/yolo26m-sem.pt root@<pod-ip>:$WEIGHTS"
fi

step "Dataset -> $DATA_ROOT"
have_split() { [[ -d $DATA_ROOT/$1/$1-resized-img ]] && [[ -n $(ls -A "$DATA_ROOT/$1/$1-resized-img" 2>/dev/null) ]]; }
if have_split train && have_split val; then
  echo "Already present."
elif [[ -n ${HF_DATASET_REPO_ID:-} ]]; then
  echo "Downloading $HF_DATASET_REPO_ID from the Hugging Face Hub..."
  DL_DIR=$VOLUME/data/_hf_download
  HF_HUB_ENABLE_HF_TRANSFER=0 uv run --frozen python - "$HF_DATASET_REPO_ID" "$DL_DIR" <<'EOF'
import os, sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], repo_type="dataset", local_dir=sys.argv[2],
                  token=os.environ.get("HF_TOKEN"), max_workers=16)
EOF
  # Unpack any archives, then find the directory that holds train/train-resized-img.
  find "$DL_DIR" -maxdepth 3 -type f \( -name '*.zip' -o -name '*.tar' -o -name '*.tar.gz' -o -name '*.tgz' \) | while read -r a; do
    echo "Extracting $a"
    case $a in *.zip) unzip -q -o "$a" -d "$(dirname "$a")" ;; *) tar -xf "$a" -C "$(dirname "$a")" ;; esac
    rm -f "$a"
  done
  found=$(find "$DL_DIR" -type d -name train-resized-img -path '*/train/*' | head -1)
  [[ -n $found ]] || { echo "!! Couldn't find train/train-resized-img in the download; arrange it under $DATA_ROOT by hand."; exit 1; }
  mkdir -p "$(dirname "$DATA_ROOT")"
  mv "$(dirname "$(dirname "$found")")" "$DATA_ROOT"
  rm -rf "$DL_DIR"
else
  echo "!! Dataset not found and HF_DATASET_REPO_ID isn't set."
  echo "   Either put HF_TOKEN / HF_DATASET_REPO_ID in $REPO_DIR/.env and re-run, or upload it, e.g.:"
  echo "   (local)  tar -C ai/data -cf - RescueNet | ssh -p <port> root@<pod-ip> 'tar -C $VOLUME/data -xf -'"
fi

if have_split train && have_split val; then
  for s in train val; do
    for d in "$DATA_ROOT/$s"/*/; do printf '  %-45s %6s files\n' "${d#$DATA_ROOT/}" "$(ls "$d" | wc -l)"; done
  done
  du -sh "$DATA_ROOT"
fi

step "Disk usage"
df -h "$VOLUME" / /dev/shm | sed 's/^/  /'
echo
echo "Setup done. Start training with:  bash ai/scripts/runpod_train.sh -e <epochs>"
