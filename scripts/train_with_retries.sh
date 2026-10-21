#!/bin/zsh
# Run dfd.train.train with auto-resume: if the process dies, restart from <run>/last.pt, up to 3 retries.
#   scripts/train_with_retries.sh <config.yaml> [--set k=v ...]
# Each attempt passes --resume auto; resume is exact (the data stream, degradation seeds, LR schedule and the planned
# step count in plan.json are pure functions of the step). Logs attempts to <data_root>/logs/train_retries.log.
set -u
ROOT="${DFD_DATA_ROOT:-/Users/nipunjoisa/dfd-data}"; mkdir -p "$ROOT/logs"
PY="${DFD_PY:-$HOME/.venvs/dfd-v2/bin/python}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
for attempt in 1 2 3 4; do
  print -r -- "$(date '+%F %T') attempt $attempt: $*" >> "$ROOT/logs/train_retries.log"
  (cd "$REPO" && "$PY" -u -m dfd.train.train --config "$@" --resume auto) && { print -r -- "$(date '+%F %T') finished (attempt $attempt)" >> "$ROOT/logs/train_retries.log"; exit 0; }
  rc=$?
  print -r -- "$(date '+%F %T') attempt $attempt exited rc=$rc" >> "$ROOT/logs/train_retries.log"
  [ $attempt -lt 4 ] && sleep 30
done
print -r -- "$(date '+%F %T') giving up after 3 retries" >> "$ROOT/logs/train_retries.log"
exit 1
