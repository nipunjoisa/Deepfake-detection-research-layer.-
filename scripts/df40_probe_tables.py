"""Render $DFD_DATA_ROOT/manifests/df40_probe/summary.json into reports/downloads-mac.md (between markers).

python scripts/df40_probe_tables.py      # re-run after more zips are probed; replaces the marked section
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
REPORT = Path(__file__).resolve().parents[1] / "reports" / "downloads-mac.md"
START, END = "<!-- DF40-PROBE-START -->", "<!-- DF40-PROBE-END -->"


def fmt_dist(d: dict, n: int = 5) -> str:
    items = list(d.items())
    s = ", ".join(f"{k} ({v})" for k, v in items[:n])
    rest = sum(v for _, v in items[n:])
    return s + (f", other ({rest})" if rest else "")


def table(rows, title):
    out = [f"**{title}**", "", "| zip | videos | CRC (7zz t) | resolution | fps | codec / pix_fmt | frames min / p50 / max | duration s min / p50 / max | full frame? |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f, d = r["frames"], r["duration_sec"]
        full = "no: 256x256 face-sized output" if r["square_256"] == r["videos"] else ("yes: native frame sizes" if r["max_side_le_512"] < r["videos"] else "check")
        out.append(f"| {r['zip']} | {r['videos']} | {'OK' if r['crc_test'] == 'Everything is Ok' else r['crc_test']} | {fmt_dist(r['resolution'])} | {fmt_dist(r['fps'], 4)} | "
                   f"{fmt_dist(r['codec'], 2)} | {f['min']:.0f} / {f['p50']:.0f} / {f['max']:.0f} | {d['min']:.2f} / {d['p50']:.2f} / {d['max']:.2f} | {full} |")
    return out


def main():
    summ = json.loads((ROOT / "manifests" / "df40_probe" / "summary.json").read_text())
    fs = sorted((r for r in summ.values() if r["category"] == "face_swap"), key=lambda r: r["zip"])
    fr = sorted((r for r in summ.values() if r["category"] == "face_reenactment"), key=lambda r: r["zip"])
    lines = [START, "", f"### Stage 5 DF40 train/ probe tables ({len(summ)} of 20 zips probed; MEASURED)",
             "Mirror `ohjoonhee/DF40-Fake-Videos` (revision 0f9e21e80fec2f8ef78cc105569b1f39b8feeb3c) is **unofficial and shows no licence** (no dataset card, no licence tag); DF40's and FaceForensics++'s own terms apply and were not checked. "
             "Every video was probed inside its zip without extracting the zip (`scripts/probe_df40_zips.py`: ffprobe with `-count_packets`; frames = exact packet count). Per-video records: `$DFD_DATA_ROOT/manifests/df40_probe/<zip>.jsonl`.", ""]
    lines += table(fr, f"Face reenactment ({len(fr)} of 12 train zips)") + [""]
    lines += table(fs, f"Face swap ({len(fs)} of 8 train zips)") + ["", END]
    text = REPORT.read_text()
    if START in text:
        pre, rest = text.split(START, 1)
        text = pre + "\n".join(lines) + rest.split(END, 1)[1]
    else:
        text = text.rstrip("\n") + "\n\n" + "\n".join(lines) + "\n"
    REPORT.write_text(text)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
