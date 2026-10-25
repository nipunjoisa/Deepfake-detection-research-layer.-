"""Results pack: tables, figures and a README built ONLY from the result files already in the repo (no model is run).

python scripts/make_results_pack.py [--data-dir reports/data] [--out reports/pack]

Rerunnable: every family below is found by scanning `--data-dir` (glob), so new files are picked up; models, sets and seeds are read from
the files, not hard-coded. What is written under `--out`:
  tables.md          one table per evaluation set (rows = models; AUC [95% CI]; frozen probe and metadata-only AUC next to each)
  tables_peft.md     PEFT ablation (ASUS): per variant, per seed, mean and range  (picks up per-seed files automatically)
  tables_paired.md   paired AUC differences (m30_paired.json, m31_paired.json)
  tables_floors.md   frozen-CLIP leave-one-generator-out floors (m12, m18, m22, m27)
  results_long.csv   every number used (model, set, pixels, auc, ci, n, metadata AUC, source file)
  fig1_auc_by_set.png  fig2_zero_shot_heatmap.png  fig3_calibration.png  fig4_format_shortcut.png  fig5_peft.png
  SOURCES.md         which file feeds which table or figure; files missing or unreadable; result files present but not used
  README.md          how to read the pack
FEEDS (family -> files -> used for):
  scene_face_sets   m24_table.json                       GenVidBench + face sets x Runs C, C2, D, E, with the pool-matched frozen probe and metadata AUC
  run_f_sets        m31_tables.md (parsed), m31_paired.json   Run F on the same sets (CIs only from the markdown cells, 2 decimals; AUC only from the paired file)
  xdata             m28_xdata.json, m31_xdata.json       CoCoVideo and DF26 sets (r2 and r1) x Runs C, C2, D, E, F, probes, metadata-only AUC
  format_shortcut   m14_eval_run*.json, m19_eval_run*.json   original vs re-encoded AUC on the balanced 3,000 for Runs A, B, C
  calibration       m31_calibration.json                 ECE and false-positive rate on reals per set (Runs C2, E, F)
  floors            m12_logo_floor.csv, m18_n2_floor.csv, m22_face_floor.csv, m27_floor.csv
  peft              m25_eval_*.json, m29_summary.json, m35*.json   PEFT ablation, per seed
Per-seed hook (m35 and later): `reports/data/m35*.json` of the form {"variant": str, "seed": int, "run": str, "best": {"val_auc": f}, "sets": {...as m25_eval...}}
or any `m25_eval_<run>.json` whose run name ends in `_s<k>`; runs are grouped by their name without the `mNN_` prefix and the `_s<k>` suffix.
"""
from __future__ import annotations

import argparse
import csv
import textwrap
import json
import re
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
MODELS = ["Run C (scene)", "Run C2 (scene, lr 1e-3)", "Run D (face)", "Run E (joint)", "Run F (joint3)"]
M24_NAMES = {"scene-only (Run C)": MODELS[0], "scene-only lr1e-3 (Run C2)": MODELS[1], "face-only (Run D)": MODELS[2], "joint (Run E)": MODELS[3]}
PROBE_OF = {MODELS[0]: "scene", MODELS[1]: "scene", MODELS[2]: "face", MODELS[3]: "joint", MODELS[4]: "joint3"}
MARK = {MODELS[0]: "o", MODELS[1]: "s", MODELS[2]: "^", MODELS[3]: "D", MODELS[4]: "v"}
GRAY = {MODELS[0]: "0.55", MODELS[1]: "0.3", MODELS[2]: "0.75", MODELS[3]: "0.1", MODELS[4]: "0.0"}

STATUS: dict[str, dict] = {}     # file -> {"status": used|missing|unreadable, "feeds": [...]}
RECORDS: list[dict] = []


def note(path: str, status: str, feeds: str = "") -> None:
    e = STATUS.setdefault(path, {"status": status, "feeds": []})
    if status != "used" or e["status"] == "missing":
        e["status"] = status
    if feeds and feeds not in e["feeds"]:
        e["feeds"].append(feeds)


def load_json(d: Path, name: str, feeds: str):
    p = d / name
    if not p.exists():
        note(name, "missing", feeds)
        return None
    try:
        j = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        note(name, f"unreadable ({e.__class__.__name__})", feeds)
        return None
    note(name, "used", feeds)
    return j


def load_csv(d: Path, name: str, feeds: str):
    p = d / name
    if not p.exists():
        note(name, "missing", feeds)
        return None
    try:
        rows = list(csv.DictReader(p.open(encoding="utf-8")))
    except Exception as e:  # noqa: BLE001
        note(name, f"unreadable ({e.__class__.__name__})", feeds)
        return None
    note(name, "used", feeds)
    return rows


def add(model, set_, pixels, auc, lo=None, hi=None, nf=None, nr=None, meta=None, src="", kind="model"):
    RECORDS.append({"kind": kind, "model": model, "set": set_, "pixels": pixels, "auc": auc, "ci_lo": lo, "ci_hi": hi, "n_fake": nf, "n_real": nr, "metadata_auc": meta, "source": src})


# ------------------------------------------------------------------ loaders
def split_label(label: str) -> tuple[str, str]:
    m = re.match(r"^(.*) (r1|r2)$", label)
    return (m.group(1), m.group(2)) if m else (label, "")


def feed_scene_face(d: Path):
    j = load_json(d, "m24_table.json", "scene/face sets x Runs C, C2, D, E (+probes, metadata AUC)")
    if not j:
        return
    for label, cells in j["rows"].items():
        s, px = split_label(label)
        for name, c in cells.items():
            m = M24_NAMES.get(name, name)
            mo, pr = c["model"], c["probe"]
            add(m, s, px, mo["auc"], *mo["ci"], meta=mo["meta"], src="m24_table.json")
            add(f"frozen probe ({PROBE_OF.get(m, '?')})", s, px, pr["auc"], *pr["ci"], meta=pr["meta"], src="m24_table.json", kind="probe")
    m21 = load_json(d, "m21_frozen_baselines.json", "cross-check of the frozen scene probe against m24_table.json")
    if m21:
        pairs = {"test_seen_n2": "scene test_seen r2", "holdout_n2": "scene hold-out Mora r2", "holdout_r1": "scene hold-out Mora r1", "sub3k_n2": "scene sub3k r2", "sub3k_r1": "scene sub3k r1"}
        diffs = []
        for k, label in pairs.items():
            s, px = split_label(label)
            r = next((x for x in RECORDS if x["model"] == "frozen probe (scene)" and x["set"] == s and x["pixels"] == px), None)
            if r and k in m21.get("sets", {}):
                diffs.append(abs(r["auc"] - m21["sets"][k]["frozen_probe"]["auc"]))
        note("m21_frozen_baselines.json", "used", f"cross-check of the frozen scene probe vs m24_table.json: {len(diffs)} sets, max |AUC difference| = {max(diffs):.4f}" if diffs else "cross-check (no matching set)")
    ow = j.get("openworld", {})
    for name, c in ow.items():
        RECORDS.append({"kind": "openworld", "model": M24_NAMES.get(name, name), "set": "open world", "pixels": "r2", "auc": None, "ci_lo": None, "ci_hi": None, "n_fake": None, "n_real": None,
                        "metadata_auc": None, "source": "m24_table.json", "detail": json.dumps(c["n2"])})


CELL = re.compile(r"([0-9.]+)\s*\[([0-9.]+),\s*([0-9.]+)\]")


def feed_run_f(d: Path):
    """Run F on the scene/face sets: CIs from the cells of m31_tables.md (2 decimals), AUC only from m31_paired.json for the rest."""
    p = d / "m31_tables.md"
    cover = set()
    if p.exists():
        try:
            px, sec = "", ""
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.startswith("## r"):
                    px = "r2" if "r2" in line else "r1" if "r1" in line else ""
                elif line.startswith("### "):
                    sec = "face" if line.startswith("### Face") else "scene" if line.startswith("### GenVidBench") else ""
                elif line.startswith("|") and px and sec and not line.startswith("|---") and not line.startswith("| set"):
                    c = [x.strip() for x in line.strip("|").split("|")]
                    if len(c) < 5:
                        continue
                    label = {"test_seen": "test_seen", "Mora hold-out": "hold-out Mora", "balanced 3,000": "sub3k", "simswap hold-out": "hold-out simswap",
                             "all-data secondary": "all-data secondary"}.get(c[0])
                    f, pr = CELL.search(c[3]), CELL.search(c[4])
                    if label and f:
                        s = f"{sec} {label}"
                        add(MODELS[4], s, px, float(f.group(1)), float(f.group(2)), float(f.group(3)), src="m31_tables.md (parsed cell, 2 decimals)")
                        cover.add((s, px))
                        if pr:
                            add("frozen probe (joint3)", s, px, float(pr.group(1)), float(pr.group(2)), float(pr.group(3)), src="m31_tables.md (parsed cell)", kind="probe")
            note("m31_tables.md", "used", "Run F CIs on GenVidBench and face sets (parsed markdown cells)")
        except Exception as e:  # noqa: BLE001
            note("m31_tables.md", f"unreadable ({e.__class__.__name__})", "Run F CIs")
    else:
        note("m31_tables.md", "missing", "Run F CIs on GenVidBench and face sets (parsed markdown cells)")
    j = load_json(d, "m31_paired.json", "Run F AUC on every scene/face/coco/df26 pooled set (no CI)")
    for r in j or []:
        if r["pair"].startswith("F vs"):
            s, px = split_label(r["set"])
            if (s.replace("Mora hold-out", "hold-out Mora").replace("simswap hold-out", "hold-out simswap"), px) in cover:
                continue
            if not any(x["model"] == MODELS[4] and x["set"] == s and x["pixels"] == px for x in RECORDS):
                add(MODELS[4], s, px, r["auc_a"], src="m31_paired.json (AUC only, no CI)")


def feed_xdata(d: Path):
    for name in ("m28_xdata.json", "m31_xdata.json"):
        j = load_json(d, name, "CoCoVideo and DF26 sets x models and probes (r2, r1)")
        if not j:
            continue
        for mname, m in j["models"].items():
            for key, c in m["sets"].items():
                px, s = key.split("|", 1)
                add(mname, s, px, c["auc"], *c["auc_ci95"], j["set_sizes"][key]["n_fake"], j["set_sizes"][key]["n_real"], j["metadata_only_auc"].get(key), src=name)
        for pool, pr in j["probes"].items():
            for key, c in pr["sets"].items():
                px, s = key.split("|", 1)
                add(f"frozen probe ({pool})", s, px, c["auc"], *c["auc_ci95"], j["set_sizes"][key]["n_fake"], j["set_sizes"][key]["n_real"], j["metadata_only_auc"].get(key), src=name, kind="probe")


def feed_format(d: Path):
    out = {}
    for pat in ("m14_eval_run*.json", "m19_eval_run*.json"):
        for p in sorted(d.glob(pat)):
            try:
                j = json.loads(p.read_text(encoding="utf-8"))
                s = j["sets"]
                orig = s.get("c_sub3k_orig") or s.get("c_sub3k_r1")
                enc = s["c_sub3k_n2"]
                run = re.sub(r"^p\d+_", "", j["run"])
                out[run] = {"original": (orig["auc"], *orig["auc_ci95"]), "reencoded": (enc["auc"], *enc["auc_ci95"])}
                note(p.name, "used", "format-shortcut figure (original vs re-encoded AUC, balanced 3,000)")
            except Exception as e:  # noqa: BLE001
                note(p.name, f"unreadable ({e.__class__.__name__})", "format-shortcut figure")
    return out


def feed_calibration(d: Path):
    j = load_json(d, "m31_calibration.json", "calibration figure (ECE, FPR on reals per set)")
    return j or {}


def feed_floors(d: Path) -> list[tuple[str, list[dict]]]:
    out = []
    for name, title in (("m12_logo_floor.csv", "m12: frozen CLIP, GenVidBench leave-one-generator-out (r1)"), ("m18_n2_floor.csv", "m18: frozen CLIP, S-N2 floor (r2)"),
                        ("m22_face_floor.csv", "m22: frozen CLIP, face-side floor"), ("m27_floor.csv", "m27: frozen CLIP, CoCoVideo / cross-dataset floor")):
        r = load_csv(d, name, "floors table")
        if r:
            out.append((title, r))
    return out


def feed_paired(d: Path) -> list[dict]:
    rows = []
    for name in sorted(p.name for p in d.glob("m3[0-9]_paired.json")):
        j = load_json(d, name, "paired-difference table")
        rows += [{**r, "file": name} for r in (j or []) if isinstance(r, dict) and "pair" in r]
    return rows


def render_paired(out: Path, rows):
    lines = ["# Paired AUC differences on the same test videos (generated; paired tests from m30 and m31)", "",
             "delta = AUC(a) - AUC(b) with its 95% bootstrap CI; sign_flip_frac = fraction of resamples whose sign flips (small = stable). Test-sample noise only, one seed per model.", "",
             "| pair | set | n | AUC a | AUC b | delta [95% CI] | sign flips | source |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ci = r.get("delta_ci95") or [float("nan")] * 2
        lines.append(f"| {r['pair']} | {r['set']} | {r.get('n', '')} | {r['auc_a']:.3f} | {r['auc_b']:.3f} | {r['delta']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | {r.get('sign_flip_frac', float('nan')):.3f} | {r['file']} |")
    (out / "tables_paired.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def feed_peft(d: Path) -> list[dict]:
    runs = []
    for p in sorted(list(d.glob("m25_eval_*.json")) + list(d.glob("m35*.json"))):
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            note(p.name, f"unreadable ({e.__class__.__name__})", "PEFT table")
            continue
        if "sets" not in j or "run" not in j:
            note(p.name, "unreadable (no sets/run: not the per-seed format, see make_results_pack.py docstring)", "PEFT table")
            continue
        run = j["run"]
        m = re.match(r"^m\d+_(.*?)(?:_s(\d+))?$", run)
        variant = j.get("variant") or (m.group(1) if m else run)
        seed = j["seed"] if "seed" in j else (int(m.group(2)) if m and m.group(2) else 0)
        runs.append({"run": run, "variant": variant, "seed": int(seed), "val_auc": (j.get("best") or {}).get("val_auc"), "sets": j["sets"], "file": p.name})
        note(p.name, "used", "PEFT table, per-seed rows")
    summ = load_json(d, "m29_summary.json", "PEFT table: trainable parameters and slow-mode shares")
    info = (summ or {}).get("runs", {})
    for r in runs:
        r["trainable"] = (info.get(r["run"]) or {}).get("trainable")
        r["slow_steps"] = (info.get(r["run"]) or {}).get("steps_in_slow_mode")
    return runs


# ------------------------------------------------------------------ rendering
def fmt(r):
    if r is None or r["auc"] is None:
        return "n/a"
    ci = f" [{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]" if r["ci_lo"] is not None else ""
    return f"{r['auc']:.3f}{ci}"


def pick(model, set_, px, kind="model"):
    c = [r for r in RECORDS if r["model"] == model and r["set"] == set_ and r["pixels"] == px and r["kind"] == kind]
    c.sort(key=lambda r: (r["ci_lo"] is None, r["source"].startswith("m31_paired")))
    return c[0] if c else None


def set_order(px):
    sets = []
    for r in RECORDS:
        if r["pixels"] == px and r["kind"] in ("model", "probe") and r["set"] not in sets:
            sets.append(r["set"])
    return sets


def render_tables(out: Path):
    lines = ["# Evaluation tables (generated by scripts/make_results_pack.py; PRELIMINARY: single seed per run unless stated)", "",
             "Cell = AUC [95% CI over test samples]. Frozen probe = logistic regression on frozen mean-pooled CLIP embeddings, fitted on the pool named in the header. Metadata-only AUC = classifier on file metadata alone. `n/a` = not in a result file.", ""]
    models = [m for m in MODELS if any(r["model"] == m for r in RECORDS)] + sorted({r["model"] for r in RECORDS if r["kind"] == "model" and r["model"] not in MODELS})
    probes = [p for p in ("scene", "face", "joint", "joint3") if any(r["model"] == f"frozen probe ({p})" for r in RECORDS)]
    for px in ("r2", "r1"):
        sets = set_order(px)
        if not sets:
            continue
        lines += [f"## {px} pixels" + (" (re-encoded recipe r2)" if px == "r2" else " (original files, recipe r1)"), ""]
        for s in sets:
            have = [m for m in models if pick(m, s, px)]
            hp = [p for p in probes if pick(f"frozen probe ({p})", s, px, "probe")]
            meta = next((r["metadata_auc"] for r in RECORDS if r["set"] == s and r["pixels"] == px and r["metadata_auc"] is not None), None)
            nn = next(((r["n_fake"], r["n_real"]) for r in RECORDS if r["set"] == s and r["pixels"] == px and r["n_fake"] is not None), None)
            lines += [f"### {s} ({px})" + (f", n fake / real = {nn[0]} / {nn[1]}" if nn else ""), "", "| model | AUC [95% CI] | source |", "|---|---|---|"]
            for m in have:
                r = pick(m, s, px)
                lines.append(f"| {m} | {fmt(r)} | {r['source']} |")
            for p in hp:
                r = pick(f"frozen probe ({p})", s, px, "probe")
                lines.append(f"| frozen probe ({p} pool) | {fmt(r)} | {r['source']} |")
            lines.append(f"| metadata-only (file metadata) | {meta:.3f} | |" if meta is not None else "| metadata-only (file metadata) | n/a | |")
            lines.append("")
    (out / "tables.md").write_text("\n".join(lines), encoding="utf-8")


def peft_groups(runs):
    g = {}
    for r in runs:
        g.setdefault(r["variant"], []).append(r)
    for v in g.values():
        v.sort(key=lambda r: r["seed"])
    return g


def render_peft(out: Path, runs):
    if not runs:
        (out / "tables_peft.md").write_text("# PEFT ablation\n\nNo per-run result files found.\n", encoding="utf-8")
        return
    keys = [("a_test_seen_3k", "test_seen 3,000"), ("b_holdout", "Mora hold-out 5,341"), ("c_balanced_3k", "balanced 3,000")]
    lines = ["# PEFT ablation on the ASUS (generated; PRELIMINARY; ASUS-only numbers, not comparable with the Mac's tables)", "",
             "Variant = run name without the `mNN_` prefix and the `_s<k>` suffix. One row per run; AUC with the 95% CI over test videos; mean and range over the seeds that exist.", "",
             "| variant | seed | run | trainable | val AUC | " + " | ".join(k[1] for k in keys) + " |", "|---|---|---|---|---|" + "---|" * len(keys)]
    for var, rs in peft_groups(runs).items():
        for r in rs:
            cells = []
            for k, _ in keys:
                s = r["sets"].get(k)
                cells.append(f"{s['auc']:.3f} [{s['auc_ci95'][0]:.3f}, {s['auc_ci95'][1]:.3f}]" if s and "auc" in s else "n/a")
            lines.append(f"| {var} | {r['seed']} | {r['run']} | {r['trainable'] if r['trainable'] else 'n/a'} | {r['val_auc']:.4f} | " + " | ".join(cells) + " |" if r["val_auc"] is not None else
                         f"| {var} | {r['seed']} | {r['run']} | {r['trainable'] or 'n/a'} | n/a | " + " | ".join(cells) + " |")
    lines += ["", "## Mean and range across seeds", "", "| variant | seeds | val AUC mean (range) | " + " | ".join(k[1] + " mean (range)" for k in keys) + " |", "|---|---|---|" + "---|" * len(keys)]
    for var, rs in peft_groups(runs).items():
        va = [r["val_auc"] for r in rs if r["val_auc"] is not None]
        cells = []
        for k, _ in keys:
            a = [r["sets"][k]["auc"] for r in rs if k in r["sets"] and "auc" in r["sets"][k]]
            cells.append(f"{np.mean(a):.3f} ({min(a):.3f}-{max(a):.3f})" if a else "n/a")
        lines.append(f"| {var} | {','.join(str(r['seed']) for r in rs)} | " + (f"{np.mean(va):.4f} ({min(va):.4f}-{max(va):.4f})" if va else "n/a") + " | " + " | ".join(cells) + " |")
    (out / "tables_peft.md").write_text("\n".join(lines), encoding="utf-8")


def render_floors(out: Path, floors):
    lines = ["# Frozen-CLIP floors (generated; leave-one-generator-out and random-split floors from the m12, m18, m22, m27 reports)", ""]
    for title, rows in floors:
        cols = [c for c in rows[0].keys()][:10]
        lines += [f"## {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in rows[:60]:
            lines.append("| " + " | ".join((f"{float(r[c]):.3f}" if re.fullmatch(r"-?\d+\.\d{3,}", r[c] or "") else (r[c] or "")) for c in cols) + " |")
        lines.append("")
    (out / "tables_floors.md").write_text("\n".join(lines), encoding="utf-8")


def style():
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "0.88", "grid.linewidth": 0.5,
                         "figure.dpi": 100, "savefig.dpi": 200, "font.family": "DejaVu Sans"})


def fig_auc_by_set(out: Path):
    sets = [("test_seen", "scene test_seen", "r2"), ("hold-out Mora", "scene hold-out Mora", "r2"), ("sub3k", "scene sub3k", "r2"), ("face test_seen", "face test_seen", "r2"),
            ("simswap hold-out", "face hold-out simswap", "r2"), ("face secondary", "face all-data secondary", "r2"), ("CoCoVideo test", "coco_test", "r2"),
            ("Jimeng hold-out", "coco_holdout", "r2"), ("Vivago", "coco_holdout_alt", "r2"), ("DF26 open (pooled)", "df26_open", "r2"), ("DF26 closed (pooled)", "df26_closed", "r2"),
            ("Mora hold-out, original files", "scene hold-out Mora", "r1")]
    fig, axes = plt.subplots(3, 4, figsize=(11, 7.6), sharey=True)
    for ax, (title, key, px) in zip(axes.flat, sets):
        meta = next((r["metadata_auc"] for r in RECORDS if r["set"] == key and r["pixels"] == px and r["metadata_auc"] is not None), None)
        x = 0
        for m in MODELS:
            r = pick(m, key, px)
            if r:
                err = [[r["auc"] - r["ci_lo"]], [r["ci_hi"] - r["auc"]]] if r["ci_lo"] is not None else None
                ax.errorbar([x], [r["auc"]], yerr=err, fmt=MARK[m], color=GRAY[m], mfc=GRAY[m], capsize=2, ms=5, lw=1)
                pr = pick(f"frozen probe ({PROBE_OF[m]})", key, px, "probe")
                if pr:
                    ax.plot([x - 0.3, x + 0.3], [pr["auc"]] * 2, color="0.2", lw=1.2, ls=":")
            x += 1
        if meta is not None:
            ax.axhline(meta, color="k", lw=1, ls="--")
        ax.axhline(0.5, color="0.5", lw=0.6)
        ax.set_xticks(range(len(MODELS))); ax.set_xticklabels(["C", "C2", "D", "E", "F"]); ax.set_title(title, fontsize=8); ax.set_ylim(0.2, 1.02)
    for ax in axes[:, 0]:
        ax.set_ylabel("AUC")
    fig.suptitle(textwrap.fill("AUC with 95% CI by evaluation set (PRELIMINARY, single seed). Dashed line: metadata-only AUC. Dotted tick: frozen probe of the model's own pool. Grey line: chance (0.5)", 170), fontsize=8)
    fig.text(0.5, 0.005, "C = scene lr 1e-4, C2 = scene lr 1e-3, D = face, E = joint, F = joint3 (GenVidBench + CoCoVideo + face). Missing marker = not in a result file.", ha="center", fontsize=7)
    fig.tight_layout(rect=[0, 0.02, 1, 0.96]); fig.savefig(out / "fig1_auc_by_set.png"); plt.close(fig)


def fig_heatmap(out: Path):
    cols = [("coco_test", "CoCo test"), ("coco_holdout", "CoCo Jimeng"), ("coco_holdout_alt", "CoCo Vivago")] + \
           [(f"df26_{g}", g.replace("_14b", "").replace("_distilled", "").replace("HunyuanVideo_1.5", "Hunyuan1.5")) for g in ("HunyuanVideo_1.5_14b_i2v", "HunyuanVideo_1.5_14b_t2v", "LTX_2.3_distilled_i2v",
            "LTX_2.3_distilled_t2v", "Wan_2.2_14b_i2v", "Wan_2.2_14b_t2v")] + [(f"df26_{g}", g) for g in ("Grok_Imagine", "Kling_3.0", "Veo_3.1", "Wan_2.6")]
    rows = [m for m in MODELS if any(r["model"] == m and r["pixels"] == "r2" and r["set"].startswith(("coco", "df26")) for r in RECORDS)] + \
           [f"frozen probe ({p})" for p in ("scene", "joint3") if any(r["model"] == f"frozen probe ({p})" and r["set"].startswith("df26") for r in RECORDS)]
    if not rows:
        return
    Z = np.full((len(rows), len(cols)), np.nan)
    for i, m in enumerate(rows):
        for j, (k, _) in enumerate(cols):
            r = pick(m, k, "r2", "probe" if m.startswith("frozen") else "model")
            if r:
                Z[i, j] = r["auc"]
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(rows) + 2.2))
    im = ax.imshow(Z, cmap="Greys", vmin=0.25, vmax=1.0, aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            if not np.isnan(Z[i, j]):
                ax.text(j, i, f"{Z[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if Z[i, j] > 0.7 else "black", fontweight="bold" if Z[i, j] < 0.5 else "normal")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([c[1] for c in cols], rotation=40, ha="right"); ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
    ax.axvline(2.5, color="k", lw=1); ax.axvline(8.5, color="k", lw=1); ax.grid(False)
    ax.set_title("Zero-shot / cross-dataset AUC (r2 pixels). Bold = below chance (AUC < 0.5). Left: CoCoVideo, middle: DF26 open-weight, right: DF26 closed-source\n"
                 "Run F was trained on CoCoVideo except Jimeng (Vivago and the CoCoVideo test split are seen by F); PRELIMINARY", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="AUC"); fig.tight_layout(); fig.savefig(out / "fig2_zero_shot_heatmap.png"); plt.close(fig)


def fig_calibration(out: Path, cal):
    if not cal:
        return
    sets = ["scene test_seen r2", "scene Mora hold-out r2", "face test_seen r2", "face simswap hold-out r2", "CoCoVideo test r2", "CoCoVideo Jimeng hold-out r2", "DF26 open-weight pooled r2", "DF26 closed-source pooled r2"]
    runs = list(cal)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    w = 0.8 / max(len(runs), 1)
    for k, run in enumerate(runs):
        S = cal[run]["sets"]
        xs = np.arange(len(sets)) + k * w
        ece = [S[s]["ece"] if s in S and S[s].get("ece") is not None else np.nan for s in sets]
        fpr = [S[s]["fpr_scene_thr"] if s in S and S[s].get("fpr_scene_thr") is not None else np.nan for s in sets]
        c = ["0.15", "0.5", "0.8"][k % 3]
        ax[0].bar(xs, fpr, w, color=c, edgecolor="k", linewidth=0.5, label=run)
        ax[1].bar(xs, ece, w, color=c, edgecolor="k", linewidth=0.5, label=run)
    for a, t, yl in ((ax[0], "False-positive rate on reals at ONE threshold (the scene-validation 95%-real-TPR threshold)", "FPR on reals"), (ax[1], "Expected calibration error (15 bins, predicted-class confidence)", "ECE")):
        a.set_xticks(np.arange(len(sets)) + w * (len(runs) - 1) / 2); a.set_xticklabels([s.replace(" r2", "").replace("hold-out", "h/o").replace("pooled", "pool") for s in sets], rotation=40, ha="right", fontsize=7)
        a.set_title(t, fontsize=8); a.set_ylabel(yl)
    ax[0].axhline(0.05, color="k", ls="--", lw=0.8); ax[0].legend(fontsize=7, title="model (from m31_calibration.json)", title_fontsize=7)
    fig.suptitle(textwrap.fill("Calibration (r2). Dashed line: the 5% false-positive rate the threshold targets on its own validation set. The threshold does not transfer across datasets. "
                               "A single pooled threshold is not in the result files (no per-video scores in the repo), so the scene-validation threshold is shown.", 170), fontsize=7.5)
    fig.tight_layout(rect=[0, 0, 1, 0.89]); fig.savefig(out / "fig3_calibration.png"); plt.close(fig)


def fig_format(out: Path, fmt_):
    if not fmt_:
        return
    runs = list(fmt_)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for i, r in enumerate(runs):
        for k, (key, mk, c) in enumerate((("original", "o", "0.0"), ("reencoded", "s", "0.55"))):
            a, lo, hi = fmt_[r][key]
            ax.errorbar([i + (k - 0.5) * 0.18], [a], yerr=[[a - lo], [hi - a]], fmt=mk, color=c, capsize=3, ms=6)
            ax.text(i + (k - 0.5) * 0.18 + 0.05, a, f"{a:.2f}", fontsize=7, va="center")
        ax.plot([i - 0.09, i + 0.09], [fmt_[r]["original"][0], fmt_[r]["reencoded"][0]], color="0.6", lw=0.8)
    ax.set_xticks(range(len(runs))); ax.set_xticklabels([r.replace("_", " ") for r in runs], fontsize=7); ax.set_ylabel("AUC on the balanced random 3,000 videos"); ax.set_ylim(0.5, 1.0)
    ax.plot([], [], "ko", label="original files (r1)"); ax.plot([], [], "s", color="0.55", label="re-encoded (r2 / N2)"); ax.legend(fontsize=7, loc="lower left")
    ax.set_title(textwrap.fill("Format shortcut: the same videos, original files vs re-encoded. Runs A, B: trained on r1; Run C: trained on r2 (PRELIMINARY, one seed)", 85), fontsize=7.5)
    fig.tight_layout(); fig.savefig(out / "fig4_format_shortcut.png"); plt.close(fig)


def fig_peft(out: Path, runs):
    if not runs:
        return
    keys = [("a_test_seen_3k", "test_seen 3,000"), ("b_holdout", "Mora hold-out"), ("c_balanced_3k", "balanced 3,000")]
    g = peft_groups(runs)
    names = list(g)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for ax, (k, t) in zip(axes, keys):
        for i, v in enumerate(names):
            pts = [(r["seed"], r["sets"][k]["auc"]) for r in g[v] if k in r["sets"] and "auc" in r["sets"][k]]
            if pts:
                ys = [p[1] for p in pts]
                ax.plot([i] * len(ys), ys, "o", color="0.2", ms=5, mfc="white" if len(ys) == 1 else "0.2")
                if len(ys) > 1:
                    ax.plot([i - 0.15, i + 0.15], [np.mean(ys)] * 2, color="k", lw=1.5)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=40, ha="right", fontsize=7); ax.set_title(t, fontsize=8)
    axes[0].set_ylabel("AUC")
    fig.suptitle(textwrap.fill("PEFT ablation on the ASUS: one point per seed (hollow = single seed), bar = mean over seeds; PRELIMINARY, untuned lr, 1,000 steps", 150), fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.93]); fig.savefig(out / "fig5_peft.png"); plt.close(fig)


UNUSED_WHY = [
    (r"^eval_(p24|face)_.*\.json$", "per-run raw evaluation; its numbers are aggregated in m24_table.json / m28_xdata.json, which the pack uses (per-method face sets are not tabulated)"),
    (r"^eval_(scene|face)_probe_.*\.json$", "per-pool frozen-probe raw evaluation; aggregated in m24_table.json / m28_xdata.json"),
    (r"^m21_frozen_baselines\.json$", "superseded: the same frozen-probe numbers are rows of m24_table.json"),
    (r"^m2[0-9]_prereg\.json$|^m18_prereg\.json$", "pre-registration record (no results)"),
    (r"^m27_floor\.json$", "same content as m27_floor.csv (used)"),
    (r"\.md$", "rendered markdown of JSON that is used"),
    (r"^m(16|20|25)_", "ASUS GPU / PEFT harness record outside the requested reports"),
    (r"^m30_veo_metadata\.json$", "metadata check for one generator (no AUC table)"),
    (r"^p26_lr_choice\.json$", "learning-rate choice record"),
]
EXPECTED_REPORTS = ["m19", "m21", "m22", "m23", "m24", "m27", "m28", "m29", "m30", "m31", "m32", "m33"]


def report_coverage(d: Path) -> list[str]:
    rep_dir = d.parent
    out = []
    for r in EXPECTED_REPORTS:
        md = sorted(rep_dir.glob(f"{r}-*.md"))
        data = sorted(p.name for p in d.glob(f"{r}_*") if p.is_file())
        fed = [n for n in data if STATUS.get(n, {}).get("status") == "used"]
        if not md:
            out.append(f"* **{r}**: no report `{r}-*.md` in the repo (nothing to feed from)")
        elif not data:
            out.append(f"* **{r}** (`{md[0].name}`): no result file `{r}_*` in `reports/data/`, so it feeds no table (its numbers are in the report text only)")
        elif not fed:
            out.append(f"* **{r}**: result files exist ({', '.join(data)}) but none is used by the pack")
        else:
            out.append(f"* {r}: used {', '.join(fed)}")
    return out


def scan_unused(d: Path) -> list[str]:
    used = {k for k, v in STATUS.items() if v["status"] == "used"}
    pat = re.compile(r"^(m(1[2-9]|2[0-9]|3[0-9])_|eval_|p\d+_)")
    names = sorted(p.name for p in d.iterdir() if p.is_file() and p.suffix in (".json", ".csv", ".md") and pat.match(p.name) and p.name not in used and p.name not in STATUS)
    return [(n, next((w for pat_, w in UNUSED_WHY if re.search(pat_, n)), "not recognised by any feed (a new result file? add a loader)")) for n in names]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(REPO / "reports" / "data"))
    ap.add_argument("--out", default=str(REPO / "reports" / "pack"))
    a = ap.parse_args(argv)
    d, out = Path(a.data_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    RECORDS.clear(); STATUS.clear()
    feed_scene_face(d); feed_run_f(d); feed_xdata(d)
    fmt_, cal, floors, peft = feed_format(d), feed_calibration(d), feed_floors(d), feed_peft(d)
    style()
    paired = feed_paired(d)
    render_tables(out); render_peft(out, peft); render_floors(out, floors); render_paired(out, paired)
    fig_auc_by_set(out); fig_heatmap(out); fig_calibration(out, cal); fig_format(out, fmt_); fig_peft(out, peft)
    with (out / "results_long.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["kind", "model", "set", "pixels", "auc", "ci_lo", "ci_hi", "n_fake", "n_real", "metadata_auc", "source", "detail"], extrasaction="ignore")
        w.writeheader(); w.writerows(RECORDS)
    unused = scan_unused(d)
    miss = {k: v for k, v in STATUS.items() if v["status"] != "used"}
    lines = ["# Sources of the results pack (generated)", "", f"Data directory scanned: `{d}`.", "", "## Used (file -> what it feeds)", "", "| file | feeds |", "|---|---|"]
    lines += [f"| {k} | {'; '.join(v['feeds'])} |" for k, v in sorted(STATUS.items()) if v["status"] == "used"]
    lines += ["", "## Missing or unreadable", ""] + ([f"* `{k}`: {v['status']} (would feed: {'; '.join(v['feeds'])})" for k, v in sorted(miss.items())] or ["* none"])
    lines += ["", "## Result files present but not used by the pack (with the reason)", ""] + ([f"* `{n}`: {why}" for n, why in unused] or ["* none"])
    lines += ["", "## Coverage of the requested reports (m19, m21-m24, m27-m33)", ""] + report_coverage(d)
    (out / "SOURCES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "README.md").write_text(README.format(n_rec=len(RECORDS), n_sets=len({(r['set'], r['pixels']) for r in RECORDS}), n_peft=len(peft)), encoding="utf-8")
    print(json.dumps({"records": len(RECORDS), "used": sum(v["status"] == "used" for v in STATUS.values()), "missing_or_unreadable": sorted(miss), "unused": [n for n, _ in unused], "out": str(out)}, indent=1))
    return 0


README = """# Results pack (generated by `python scripts/make_results_pack.py`; rerun it when new result files appear)

**PRELIMINARY.** Every number comes from a result file already in `reports/data/`; nothing is recomputed here. Single seed per model unless a table says otherwise. {n_rec} numbers over {n_sets} (set, pixel recipe) combinations.

## What is here
* `tables.md`: one table per evaluation set (r2 = re-encoded pixels the models are trained on; r1 = original files). Rows are models; each cell is AUC with its 95% CI over test samples; below them the frozen-CLIP probe(s) and the metadata-only AUC of the same set.
* `fig1_auc_by_set.png`: AUC with 95% CI per set and model (C scene lr 1e-4, C2 scene lr 1e-3, D face, E joint, F joint3). Dashed line = metadata-only AUC, dotted tick = the frozen probe of the model's own training pool, thin line = chance.
* `fig2_zero_shot_heatmap.png`: models by datasets and generators (CoCoVideo, DF26 open-weight, DF26 closed-source), AUC printed in each cell, bold = below chance.
* `fig3_calibration.png`: false-positive rate on reals per set at the scene-validation 95%-real-TPR threshold, and ECE per set.
* `fig4_format_shortcut.png`: the same videos as original files vs re-encoded, Runs A, B (trained on original files) and C (trained on re-encoded files).
* `fig5_peft.png` and `tables_peft.md`: PEFT ablation on the ASUS (LayerNorm-only, Effort/SVD, DevFD), per seed; picks up new per-seed files automatically ({n_peft} runs now).
* `tables_paired.md`: paired AUC differences on the same videos (m30, m31).
* `tables_floors.md`: frozen-CLIP leave-one-generator-out floors (what the representation alone gives).
* `results_long.csv`: every number in the tables with its source file. `SOURCES.md`: which file feeds which table, what was missing or unreadable.

## How to read it (and what not to conclude)
* A high AUC on the seen distribution is not evidence of generalisation: the metadata-only AUC (file duration, bitrate, size) is close to 1.0 on most GenVidBench and DF26 sets, so those sets can be solved without looking at pixels. Compare a model with its metadata-only line.
* AUC below 0.5 means the ordering is inverted on that set (reported as is).
* The frozen probe is the floor for a given training pool; a model below its own probe has not added anything beyond the frozen representation on that set.
* CIs cover test-sample noise only, not seed-to-seed or learning-rate variation. Differences of about 0.01 or less between rows should not be read.
* Thresholds do not transfer across datasets: see `fig3_calibration.png`.
* The ASUS PEFT table uses different test subsets and training budgets from the Mac's runs: do not compare across them.
"""

if __name__ == "__main__":
    sys.exit(main())
