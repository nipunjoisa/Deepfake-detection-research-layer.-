#!/bin/zsh
# Resumable download of one public Google Drive file (MacBook). Usage:
#   caffeinate -i -s nice -n 10 scripts/dl_gdrive.sh <file_id> <out_path> <expected_bytes>
# Each attempt re-reads Drive's one-time "can't scan for viruses" page for its confirm uuid, then checks with a
# 1-byte range request that the server still returns application/octet-stream with the expected total size.
# Any other reply (quota, login, captcha, agreement page) stops the script (exit 3) instead of being appended.
# Resumes with `curl -C -`; retries connection resets with backoff; logs progress every 10 min.
# On completion: size check, then SHA-256 written to <out_path>.sha256. Never deletes anything.
set -u
ID="$1"; OUT="$2"; EXPECT="$3"
ROOT="${DFD_DATA_ROOT:-/Users/nipunjoisa/dfd-data}"; mkdir -p "$ROOT/logs" "$(dirname "$OUT")"
LOG="$ROOT/logs/dl_gdrive_$(basename "$OUT").log"; PAGE="$(dirname "$OUT")/.confirm_page.html"
MAX_ATTEMPTS=200; FLOOR_GIB=150
log() { print -r -- "$(date '+%F %T') $*" | tee -a "$LOG"; }
size() { [[ -f "$OUT" ]] && stat -f %z "$OUT" || print 0; }
free_gib() { df -k "$(dirname "$OUT")" | awk 'NR==2{printf "%d", $4/1048576}'; }

( while sleep 600; do s=$(size); log "progress $s / $EXPECT B ($(( s * 100 / EXPECT ))%), free $(free_gib) GiB"; done ) &
PROG=$!; trap 'kill $PROG 2>/dev/null' EXIT

attempt=0
while (( $(size) < EXPECT )); do
  (( attempt++ > MAX_ATTEMPTS )) && { log "STOP: $MAX_ATTEMPTS attempts used"; exit 4; }
  (( $(free_gib) < FLOOR_GIB )) && { log "STOP: free disk below $FLOOR_GIB GiB"; exit 5; }
  curl -sS -L --max-time 60 --max-filesize 2000000 -o "$PAGE" \
    "https://drive.usercontent.google.com/download?id=$ID&export=download" || { log "confirm page fetch failed; retry in 60 s"; sleep 60; continue; }
  uuid=$(grep -oE 'name="uuid" value="[^"]+"' "$PAGE" | sed -E 's/.*value="([^"]+)"/\1/')
  if [[ -z "$uuid" ]] || ! grep -q "can't scan this file for viruses" "$PAGE"; then
    log "STOP: Drive returned a page other than the virus-scan confirmation (quota/login/captcha?): $(sed -e 's/<[^>]*>/ /g' "$PAGE" | tr -s ' \n' | grep -oE "[A-Za-z][^{}]{20,200}" | tail -3 | tr '\n' ' ')"
    exit 3
  fi
  URL="https://drive.usercontent.google.com/download?id=$ID&export=download&confirm=t&uuid=$uuid"
  hdr=$(curl -sS -r "$(size)-$(size)" -D - -o /dev/null --max-time 60 "$URL" | tr -d '\r')
  if ! print -r -- "$hdr" | grep -qi '^content-type: application/octet-stream' || ! print -r -- "$hdr" | grep -qi "^content-range: bytes .*/$EXPECT\$"; then
    log "STOP: range probe did not return the expected binary (total $EXPECT): $(print -r -- "$hdr" | grep -iE '^(HTTP|content-type|content-range)' | tr '\n' ' ')"
    exit 3
  fi
  pre=$(size); log "attempt $attempt: resuming at $pre B"
  ctype=$(curl -sS -C - --fail --speed-limit 10240 --speed-time 120 --retry 0 -w '%{content_type}' -o "$OUT" "$URL"); rc=$?
  log "curl exit $rc at $(size) B (content-type '$ctype')"
  # The 1-byte probe can pass while the full GET gets the HTML quota page with HTTP 200 (seen 2026-10-21):
  # roll back whatever a non-binary reply appended, then stop.
  if [[ -n "$ctype" && "$ctype" != application/octet-stream* ]]; then
    tail -c +$(( pre + 1 )) "$OUT" > "$OUT.rejected_reply.html"
    "$HOME/.venvs/dfd-v2/bin/python" -I -c "import os,sys; os.truncate(sys.argv[1], int(sys.argv[2]))" "$OUT" "$pre"
    log "STOP: non-binary reply ($ctype) rolled back to $pre B, saved as $OUT.rejected_reply.html: $(sed -e 's/<[^>]*>/ /g' "$OUT.rejected_reply.html" | tr -s ' \n' | grep -oE "Sorry[^.]*\.|Too many[^.]*\.|[Ss]ign in[^.]*\." | head -2 | tr '\n' ' ')"
    exit 3
  fi
  (( $(size) > EXPECT )) && { log "STOP: file larger than expected"; exit 6; }
  (( $(size) < EXPECT )) && sleep $(( attempt < 5 ? 30 : 120 ))
done
log "size OK: $(size) B; computing SHA-256"
sha=$(shasum -a 256 "$OUT" | awk '{print $1}')
print -r -- "$sha  $(basename "$OUT")" > "$OUT.sha256"
log "DONE sha256 $sha"
rm -f "$PAGE"
