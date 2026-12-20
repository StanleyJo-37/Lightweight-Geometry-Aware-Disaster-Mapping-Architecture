#!/usr/bin/env bash
# Launch ai/training/3_training.py on a RunPod pod inside a detached tmux session (default name: train).
#
#   bash ai/scripts/runpod_train.sh -e 150                      # args are passed to 3_training.py
#   bash ai/scripts/runpod_train.sh -e 150 -res true            # resume from ai/ckpts
#   AUTO_TERMINATE=1 bash ai/scripts/runpod_train.sh -e 150     # terminate the pod when training ends
#
# The dataset is copied from the network volume to the fastest local storage that has room
# (/dev/shm, else the container disk), because network-volume reads are slow for the
# thousands of small .npy files read every epoch. Checkpoints/results stay on the volume.
set -euo pipefail

VOLUME=${VOLUME:-/workspace}
REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
DATA_ROOT=${DATA_ROOT:-$VOLUME/data/RescueNet}
LOG_DIR=$VOLUME/logs
SHM_HEADROOM_GB=${SHM_HEADROOM_GB:-12}   # left free for DataLoader worker shared memory

export PATH=$VOLUME/.uv/bin:$PATH
VENV_DIR=${VENV_DIR:-${LOCAL_DIR:-/opt/alasi}/venv}
cd "$REPO_DIR"

[[ -x $VENV_DIR/bin/python ]] || { echo "No venv at $VENV_DIR: run ai/scripts/runpod_setup.sh first (needed once per new pod)."; exit 1; }
[[ -f ai/model/weights/yolo26m-sem.pt ]] || { echo "Missing ai/model/weights/yolo26m-sem.pt (see runpod_setup.sh)."; exit 1; }
[[ -d $DATA_ROOT/train && -d $DATA_ROOT/val ]] || { echo "Dataset not found at $DATA_ROOT."; exit 1; }

free_gb() { df -BG --output=avail "$1" | tail -1 | tr -dc 0-9; }
used_gb() { local n; n=$(du -s -BG "$1" 2>/dev/null | cut -f1 | tr -dc 0-9); echo "${n:-0}"; }
need_gb=$(( $(du -s -BG "$DATA_ROOT/train" "$DATA_ROOT/val" | awk '{s+=$1} END {print s}') + 1 ))

STAGE=""
for cand in /dev/shm/RescueNet /root/RescueNet; do
  parent=$(dirname "$cand")
  headroom=0; [[ $parent == /dev/shm ]] && headroom=$SHM_HEADROOM_GB
  [[ -d $parent ]] || continue
  have=$(( $(free_gb "$parent") + $(used_gb "$cand") ))   # an earlier partial stage counts as available
  if (( have >= need_gb + headroom )); then STAGE=$cand; break; fi
done

if [[ -n $STAGE ]]; then
  echo "Staging dataset (${need_gb}G) -> $STAGE"
  mkdir -p "$STAGE"
  for s in train val; do
    # rsync is optional in the image; cp -ru only copies what's new.
    if command -v rsync >/dev/null; then rsync -a --info=progress2 "$DATA_ROOT/$s" "$STAGE/"
    else cp -ru "$DATA_ROOT/$s" "$STAGE/"; fi
  done
else
  echo "Not enough local space to stage ${need_gb}G; reading straight from the network volume (slower)."
  STAGE=$DATA_ROOT
fi

mkdir -p "$LOG_DIR"
LOG=$LOG_DIR/train-$(date +%Y%m%d-%H%M%S).log
ln -sfn "$LOG" "$LOG_DIR/latest.log"

# Runs in a detached tmux session so it survives a closed SSH/web terminal.
SESSION=${TMUX_SESSION:-train}
if ! command -v tmux >/dev/null; then
  echo "Installing tmux..."
  apt-get update -qq && apt-get install -y -qq tmux >/dev/null
fi
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already exists. Attach with: tmux attach -t $SESSION"
  echo "(or kill it: tmux kill-session -t $SESSION, or pick another name: TMUX_SESSION=train2 ...)"
  exit 1
fi

# Write the command to a small runner script, so the training args need no extra quoting for tmux.
RUNNER=$LOG_DIR/run-$(basename "$LOG" .log).sh
{
  echo '#!/usr/bin/env bash'
  echo 'set -o pipefail'
  printf 'cd %q\n' "$REPO_DIR"
  printf '%q -u ai/training/3_training.py -dd %q' "$VENV_DIR/bin/python" "$STAGE"; printf ' %q' "$@"; printf ' 2>&1 | tee %q\n' "$LOG"
  cat <<EOF
status=\$?
echo "=== training exited with status \$status at \$(date) ===" | tee -a $(printf %q "$LOG")
if [[ ${AUTO_TERMINATE:-0} == 1 ]]; then
  echo "AUTO_TERMINATE=1: terminating pod \$RUNPOD_POD_ID in 60s (Ctrl-C to cancel)"
  sleep 60
  runpodctl remove pod "\$RUNPOD_POD_ID" || \\
    curl -fsS -X DELETE "https://rest.runpod.io/v1/pods/\$RUNPOD_POD_ID" -H "Authorization: Bearer \$RUNPOD_API_KEY" || \\
    echo "!! Could not terminate the pod automatically. Terminate it from the console."
fi
exec bash   # keep the tmux window open so the final output stays readable
EOF
} > "$RUNNER"

tmux new-session -d -s "$SESSION" -c "$REPO_DIR" "bash $(printf %q "$RUNNER")"

echo "Training started in tmux session '$SESSION'. Log: $LOG"
echo "  Watch it:   tmux attach -t $SESSION      (detach again with Ctrl-b then d)"
echo "  Or:         tail -f $LOG_DIR/latest.log"
