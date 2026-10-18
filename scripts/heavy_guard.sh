#!/bin/zsh
# Gate for heavy jobs on the MacBook (extraction, benchmarks, multi-worker tests). Call before each heavy step:
#   scripts/heavy_guard.sh "<step name>" && <heavy command>
# Blocks until: on AC power, lid open, and no thermal / performance warning or CPU speed limit in `pmset -g therm`.
# On battery or lid closed: log and re-check every 60 s. On thermal pressure: log and pause 600 s, then re-check.
# Heavy jobs must cap CPU workers at DFD_MAX_WORKERS (6). Logs to $DFD_DATA_ROOT/logs/heavy_guard.log.
set -u
ROOT="${DFD_DATA_ROOT:-/Users/nipunjoisa/dfd-data}"; mkdir -p "$ROOT/logs"
LOG="$ROOT/logs/heavy_guard.log"; STEP="${1:-unnamed step}"
export DFD_MAX_WORKERS=6
log() { print -r -- "$(date '+%F %T') [$STEP] $*" | tee -a "$LOG" >&2; }

while true; do
  if ! pmset -g batt | grep -q "AC Power"; then log "on battery: waiting for AC"; sleep 60; continue; fi
  if ioreg -r -k AppleClamshellState -d 4 | grep -q '"AppleClamshellState" = Yes'; then log "lid closed: waiting"; sleep 60; continue; fi
  therm=$(pmset -g therm)
  limit=$(print -r -- "$therm" | awk -F= '/CPU_Speed_Limit/{gsub(/ /,"",$2); print $2}')
  if print -r -- "$therm" | grep -qiE "thermal warning level.*(recorded|[1-9])" && ! print -r -- "$therm" | grep -q "No thermal warning level"; then
    log "thermal warning: $(print -r -- "$therm" | tr '\n' ' '); pausing 600 s"; sleep 600; continue; fi
  if print -r -- "$therm" | grep -qi "performance warning level" && ! print -r -- "$therm" | grep -q "No performance warning level"; then
    log "performance warning: $(print -r -- "$therm" | tr '\n' ' '); pausing 600 s"; sleep 600; continue; fi
  if [[ -n "$limit" && "$limit" -lt 100 ]]; then log "CPU_Speed_Limit=$limit (throttling); pausing 600 s"; sleep 600; continue; fi
  log "OK: AC, lid open, no thermal/performance warning, workers capped at $DFD_MAX_WORKERS"
  exit 0
done
