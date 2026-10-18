#!/bin/zsh
# Download watchdog (MacBook). Run so it outlives the session:
#   nohup caffeinate -i -s scripts/dl_watchdog.sh > /dev/null 2>&1 &
# Every 120 s:
#   - (re)starts `hf download` for the next incomplete file in the queue when none is running;
#   - kills and restarts a download whose bytes (disk and network) have not grown for 10 minutes;
#   - after a wall-clock gap > 5 min (the Mac slept), waits for DNS + HTTPS to huggingface.co, then restarts;
#   - verifies each completed file (size + SHA-256 against the HF API values), appends a row to
#     reports/downloads-mac.md and commits/pushes that report only;
#   - exits when every queued file is complete and verified, or on a stop condition
#     (HTTP 401/403, gated repo, repeated 429, free disk below 150 GiB).
# Never deletes .incomplete files. Note: huggingface_hub 2.2.0 cannot resume a partial file, so a restart
# begins that file again; the old partial is left on disk.
# Queue: hd_vg_130m.7z.004, the three 6.7m archives, then the 20 DF40 train zips by ascending size.
set -u
ROOT="${DFD_DATA_ROOT:-/Users/nipunjoisa/dfd-data}"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
REPORT="$REPO_DIR/reports/downloads-mac.md"
HF="$HOME/.venvs/dfd-v2/bin/hf"
PY="$HOME/.venvs/dfd-v2/bin/python"
LOGDIR="$ROOT/logs"; mkdir -p "$LOGDIR"
LOG="$LOGDIR/dl_watchdog.log"; HFLOG="$LOGDIR/dl_watchdog_hf.log"
QUEUE="$LOGDIR/dl_queue.tsv"; VERIFIED="$LOGDIR/dl_verified.tsv"; touch "$VERIFIED"
INTERVAL=120; STALL=600; GAP=300; FLOOR_GIB=150

log() { print -r -- "$(date '+%F %T') $*" >> "$LOG"; }

# ---- queue: repo \t path \t local_dir \t size \t sha256 (from the HF API, LFS metadata)
if [[ ! -s "$QUEUE" ]]; then
  "$PY" -I - "$QUEUE" "$ROOT" <<'EOF'
import sys
from huggingface_hub import HfApi
q, root = sys.argv[1], sys.argv[2]
api = HfApi()
g = {s.rfilename: s for s in api.dataset_info("jian-0/GenVidBench", files_metadata=True).siblings}
d = [s for s in api.dataset_info("ohjoonhee/DF40-Fake-Videos", files_metadata=True).siblings if s.rfilename.startswith("train/")]
rows = []
for p in ["GenVidBench/Pair2/hd_vg_130m.7z.004", "GenVidBench/6.7m/OpenAI_Sora.zip", "GenVidBench/6.7m/keling.zip", "GenVidBench/6.7m/OpenSora_13800.tar.gz"]:
    s = g[p]; rows.append(("jian-0/GenVidBench", p, f"{root}/raw/genvidbench", s.size, s.lfs.sha256))
for s in sorted(d, key=lambda s: s.size):
    rows.append(("ohjoonhee/DF40-Fake-Videos", s.rfilename, f"{root}/raw/df40_hf", s.size, s.lfs.sha256))
with open(q, "w") as f:
    for r in rows:
        f.write("\t".join(map(str, r)) + "\n")
EOF
  log "queue written: $(wc -l < "$QUEUE") files"
fi

free_gib() { df -k "$ROOT" | awk 'NR==2{printf "%d", $4/1048576}'; }
hf_pids() { pgrep -f "hf download (jian-0/GenVidBench|ohjoonhee/DF40-Fake-Videos)"; }
bytes_disk() { du -sk "$ROOT/raw" 2>/dev/null | awk '{print $1}'; }
bytes_net() { local t=0 p b; for p in $(hf_pids); do b=$(nettop -P -L 1 -J bytes_in 2>/dev/null | awk -F, -v p=".$p" 'index($1,p){print $2}'); t=$((t + ${b:-0})); done; print $t; }
net_ok() { "$PY" -I -c "import socket; socket.getaddrinfo('huggingface.co',443); socket.getaddrinfo('us.aws.cdn.hf.co',443)" 2>/dev/null && curl -s -o /dev/null -m 15 -w '%{http_code}' https://huggingface.co | grep -q '^[23]'; }
kill_dl() {  # also stop the older per-stage runner so its own retry loop cannot race the watchdog
  pkill -f "scratch/tools/run_remaining.sh" 2>/dev/null; pkill -f "scratch/tools/dl_stage.py" 2>/dev/null
  for pid in $(hf_pids); do kill "$pid" 2>/dev/null; done; sleep 5
}
is_complete() { [[ -f "$3/$2" && $(stat -f %z "$3/$2") -eq $4 ]]; }
is_verified() { grep -qF -- "$2"$'\t' "$VERIFIED"; }

verify() {  # repo path dir size sha
  local repo=$1 p=$2 dir=$3 size=$4 sha=$5 got ok
  got=$("$PY" -I -c "
import hashlib,sys
h=hashlib.sha256(); f=open(sys.argv[1],'rb')
while b:=f.read(16<<20): h.update(b)
print(h.hexdigest())" "$dir/$p")
  [[ "$got" == "$sha" ]] && ok=yes || ok=NO
  print -r -- "$p	$(stat -f %z "$dir/$p")	$ok	$got" >> "$VERIFIED"
  log "VERIFIED $p size=$(stat -f %z "$dir/$p")/$size sha256_match=$ok"
  if ! grep -q "^## Watchdog verifications" "$REPORT"; then
    print -r -- $'\n## Watchdog verifications (size + SHA-256 only; archive tests and member counts are added separately)\n\n| archive | bytes | expected bytes | sha256 match | sha256 (prefix) | verified at |\n|---|---|---|---|---|---|' >> "$REPORT"
  fi
  print -r -- "| $repo/$p | $(stat -f %z "$dir/$p") | $size | $ok | \`${got[1,16]}…\` | $(date '+%F %T') |" >> "$REPORT"
  ( cd "$REPO_DIR" && git pull --ff-only -q && git add reports/downloads-mac.md \
    && git commit -q -m "downloads-mac: watchdog verified $p" && git push -q ) >> "$LOG" 2>&1 || log "git commit/push of report failed (left for manual commit)"
}

start_next() {
  local line repo p dir size sha
  while IFS=$'\t' read -r -u 3 repo p dir size sha; do
    is_complete "$repo" "$p" "$dir" "$size" && continue
    if (( $(free_gib) - size / 1073741824 < FLOOR_GIB )); then log "STOP free disk would drop below ${FLOOR_GIB} GiB"; exit 3; fi
    log "START hf download $repo $p (attempt $((++ATTEMPTS)))"
    print -r -- "=== $(date '+%F %T') $repo $p" >> "$HFLOG"
    nohup "$HF" download "$repo" "$p" --repo-type dataset --local-dir "$dir" < /dev/null >> "$HFLOG" 2>&1 &
    CUR="$p"; LAST_GROW=$(date +%s)
    return 0
  done 3< "$QUEUE"
  return 1
}

check_stop_conditions() {
  local tail sz; sz=$(stat -f %z "$HFLOG" 2>/dev/null || print 0)
  (( sz < HFOFF )) && HFOFF=0
  tail=$(tail -c +$((HFOFF + 1)) "$HFLOG" 2>/dev/null); HFOFF=$sz
  if print -r -- "$tail" | grep -qE "(HTTP|status|Error)[^0-9]{0,8}(401|403)\b|gated repo|Unauthorized|agreement"; then
    log "STOP auth/gate error in hf output"; exit 3; fi
  if print -r -- "$tail" | grep -qE "(HTTP|status|Error)[^0-9]{0,8}429\b|Too Many Requests"; then
    (( ++N429 > 3 )) && { log "STOP repeated HTTP 429"; exit 3; }
    log "HTTP 429 seen, backing off 600 s ($N429/3)"; kill_dl; sleep 600; PREV=$(date +%s)
  fi
}

log "watchdog start pid=$$ queue=$QUEUE"
ATTEMPTS=0; N429=0; HFOFF=$(stat -f %z "$HFLOG" 2>/dev/null || print 0); CUR=""; LAST_GROW=$(date +%s); PREV=$(date +%s)
LAST_DISK=$(bytes_disk); LAST_NET=$(bytes_net)
while true; do
  NOW=$(date +%s)
  if (( NOW - PREV > GAP )); then
    log "GAP $((NOW - PREV)) s since last iteration (sleep?); waiting for DNS + HTTPS"
    until net_ok; do sleep 30; done
    log "network OK; restarting downloader"
    kill_dl
    LAST_GROW=$NOW
  fi
  PREV=$NOW

  # verify finished files
  while IFS=$'\t' read -r -u 3 repo p dir size sha; do
    if is_complete "$repo" "$p" "$dir" "$size" && ! is_verified "$repo" "$p" "$dir" "$size"; then verify "$repo" "$p" "$dir" "$size" "$sha" < /dev/null; fi
  done 3< "$QUEUE"

  # all done?
  ALL=1
  while IFS=$'\t' read -r -u 3 repo p dir size sha; do is_verified "$repo" "$p" "$dir" "$size" || ALL=0; done 3< "$QUEUE"
  if (( ALL )); then log "DONE: all $(wc -l < "$QUEUE" | tr -d ' ') files complete and verified"; exit 0; fi

  check_stop_conditions
  if (( $(free_gib) < FLOOR_GIB )); then log "STOP free disk below ${FLOOR_GIB} GiB"; kill_dl; exit 3; fi

  D=$(bytes_disk); N=$(bytes_net)
  if [[ -n "$(hf_pids)" ]]; then
    if (( D != LAST_DISK || N > LAST_NET )); then LAST_GROW=$NOW; fi
    if (( NOW - LAST_GROW > STALL )); then
      log "STALL no growth for $((NOW - LAST_GROW)) s; killing hf download"
      kill_dl
    fi
  fi
  if [[ -z "$(hf_pids)" ]]; then
    start_next || log "nothing left to download"
  fi
  LAST_DISK=$(bytes_disk); LAST_NET=$(bytes_net)
  log "tick disk_kib=$LAST_DISK net_bytes=$LAST_NET free_gib=$(free_gib) current=${CUR:-adopted} hf_pids=$(hf_pids | tr '\n' ' ')"
  sleep $INTERVAL
done
