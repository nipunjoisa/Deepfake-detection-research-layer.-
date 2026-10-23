"""Fetch the LAN package from the Mac (local network only) with curl, 8 parallel workers, and verify every file by SHA-256.

python scripts/lan_fetch.py <base_url_with_trailing_slash> <dest_dir> [--workers 8] [--rounds 4]
Resumable at file granularity (the server is Python's SimpleHTTP: no Range support): a file whose SHA-256 already matches
package_sha256.txt is skipped; missing or mismatching files are (re)downloaded in the next round. Never uploads anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_list(dest: Path) -> list[tuple[str, str]]:
    out = []
    for line in (dest / "package_sha256.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, rel = line.split("  ", 1)
            out.append((h, rel))
    return out


def check(dest: Path, entries, workers: int) -> list[tuple[str, str]]:
    """Return the entries that are missing or whose SHA-256 differs."""
    def one(e):
        p = dest / e[1]
        return e if (not p.exists() or sha256(p) != e[0]) else None
    with ThreadPoolExecutor(workers) as ex:
        return [e for e in ex.map(one, entries) if e is not None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("dest")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--rounds", type=int, default=4)
    a = ap.parse_args()
    dest = Path(a.dest); dest.mkdir(parents=True, exist_ok=True)
    base = a.base if a.base.endswith("/") else a.base + "/"
    entries = read_list(dest)
    t0 = time.time()
    todo = [e for e in entries if not (dest / e[1]).exists()]           # round 1: only what is absent (hash check at the end)
    for rnd in range(1, a.rounds + 1):
        print(f"[{time.time() - t0:7.0f}s] round {rnd}: downloading {len(todo)} files", flush=True)
        chunks = [todo[i::a.workers] for i in range(a.workers)]
        procs = []
        for i, ch in enumerate(chunks):
            if not ch:
                continue
            cfg = dest / f"_curl_{i}.cfg"
            cfg.write_text("".join(f'url = "{base}{rel}"\noutput = "{(dest / rel).as_posix()}"\n' for _, rel in ch), encoding="utf-8")
            procs.append(subprocess.Popen(["curl.exe", "-s", "-S", "-f", "--create-dirs", "--retry", "6", "--retry-delay", "2", "--retry-all-errors",
                                           "--connect-timeout", "20", "--max-time", "600", "-K", str(cfg)],
                                          stdout=subprocess.DEVNULL, stderr=open(dest / f"_curl_{i}.err", "w")))
        for p in procs:
            p.wait()
        print(f"[{time.time() - t0:7.0f}s] verifying all files", flush=True)
        todo = check(dest, entries, 6)
        print(f"[{time.time() - t0:7.0f}s] round {rnd}: {len(entries) - len(todo)} verified, {len(todo)} missing or mismatching", flush=True)
        if not todo:
            break
        for _, rel in todo:                                              # remove only partial/mismatching files we downloaded
            p = dest / rel
            if p.exists():
                p.unlink()
    for f in list(dest.glob("_curl_*")):
        f.unlink()
    ok = not todo
    print(json.dumps({"files": len(entries), "verified": len(entries) - len(todo), "failed": [r for _, r in todo][:20], "seconds": round(time.time() - t0)}))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
