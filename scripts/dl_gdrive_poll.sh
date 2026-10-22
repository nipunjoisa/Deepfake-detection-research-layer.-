#!/bin/zsh
# Retry a quota-blocked Drive download every 30 min for up to 12 h, and watch ~/Downloads for a manual copy.
#   caffeinate -i -s nice -n 10 scripts/dl_gdrive_poll.sh <file_id> <out_path> <expected_bytes> <downloads_glob>
# Each tick:
#   1. if a file matching <downloads_glob> in ~/Downloads has exactly <expected_bytes>: stop any running
#      dl_gdrive.sh, rename an existing partial at <out_path> to <out_path>.partial_<time> (nothing deleted),
#      move the manual copy to <out_path>, check its size, write <out_path>.sha256, exit 0;
#   2. if <out_path> is complete and hashed: exit 0;
#   3. if no dl_gdrive.sh attempt is running: start one in the background (it resumes the partial and stops on
#      quota with the partial intact). Exit codes other than 0 and 3 stop the poller.
# After 12 h no new attempt is started; an attempt that is still transferring is left to finish. Exit 2 = gave up.
set -u
ID="$1"; OUT="$2"; EXPECT="$3"; GLOB="$4"
ROOT="${DFD_DATA_ROOT:-/Users/nipunjoisa/dfd-data}"; LOG="$ROOT/logs/dl_gdrive_poll.log"
DIR="$(cd "$(dirname "$0")" && pwd)"; RC="$ROOT/logs/dl_gdrive_last_rc"
TICK=1800; DEADLINE=$(( $(date +%s) + 12 * 3600 ))
log() { print -r -- "$(date '+%F %T') $*" | tee -a "$LOG"; }
size() { [[ -f "$1" ]] && stat -f %z "$1" || print 0; }
running() { pgrep -f "dl_gdrive.sh $ID" > /dev/null; }

log "poller start: deadline $(date -r $DEADLINE '+%F %T'), tick ${TICK}s, partial $(size "$OUT") B"
while true; do
  for f in ~/Downloads/${~GLOB}(N); do
    s=$(size "$f"); log "found $f ($s B)"
    if (( s == EXPECT )); then
      pkill -f "dl_gdrive.sh $ID"; pkill -f "usercontent.google.com/download?id=$ID"; sleep 5
      if [[ -e "$OUT" ]]; then p="$OUT.partial_$(date +%Y%m%dT%H%M)"; mv -n "$OUT" "$p"; log "partial renamed aside: $p ($(size "$p") B)"; fi
      mv -n "$f" "$OUT" || { log "STOP: move failed"; exit 7; }
      (( $(size "$OUT") == EXPECT )) || { log "STOP: size after move $(size "$OUT") != $EXPECT"; exit 6; }
      log "manual copy moved, size OK; computing SHA-256"
      sha=$(shasum -a 256 "$OUT" | awk '{print $1}'); print -r -- "$sha  $(basename "$OUT")" > "$OUT.sha256"
      log "DONE (manual copy) sha256 $sha"; exit 0
    fi
  done
  if (( $(size "$OUT") == EXPECT )) && [[ -s "$OUT.sha256" ]] && ! running; then log "DONE (download) $(cat "$OUT.sha256")"; exit 0; fi
  if ! running; then
    if [[ -f "$RC" ]]; then rc=$(cat "$RC"); rm -f "$RC"; log "last attempt exit $rc, partial $(size "$OUT") B"
      [[ "$rc" == 0 ]] && continue
      [[ "$rc" != 3 ]] && { log "STOP: attempt exit $rc is not a quota stop"; exit "$rc"; }
      sleep $TICK; continue
    fi
    (( $(date +%s) > DEADLINE )) && { log "GAVE UP: 12 h deadline passed, partial $(size "$OUT") B"; exit 2; }
    log "starting attempt (partial $(size "$OUT") B)"
    ( "$DIR/dl_gdrive.sh" "$ID" "$OUT" "$EXPECT"; print $? > "$RC" ) >> "$ROOT/logs/dl_gdrive_attempts.out" 2>&1 &
    sleep 60; continue   # read the quick quota verdict now rather than 30 min later
  else
    log "attempt running, partial $(size "$OUT") B"
  fi
  sleep $TICK
done
