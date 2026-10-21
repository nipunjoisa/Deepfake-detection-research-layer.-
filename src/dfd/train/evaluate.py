"""Evaluation: AUC and balanced accuracy per split of the manifest, clean and on the fixed degraded copies."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dfd.data.clip_dataset import ClipDataset, variant_path
from dfd.train.metrics import auc, balanced_accuracy


@torch.no_grad()
def predict(model: torch.nn.Module, ds: ClipDataset, device: torch.device, batch_clips: int = 4, num_workers: int = 0) -> pd.DataFrame:
    """One logit per video (clips are mean-pooled inside the model). Model is put in eval mode and restored."""
    was_training = model.training
    model.eval()
    dl = DataLoader(ds, batch_size=batch_clips, shuffle=False, num_workers=num_workers, persistent_workers=False)
    rows = []
    for b in dl:
        logit = model(b["pixels"].to(device, non_blocking=True)).float().cpu().numpy()
        rows += [{"sample_id": s, "label": float(y), "logit": float(z)} for s, y, z in zip(b["sample_id"], b["label"], logit)]
    model.train(was_training)
    return pd.DataFrame(rows)


def _summarise(pred: pd.DataFrame, meta: pd.DataFrame) -> dict:
    pred = pred.merge(meta[["sample_id", "generator_or_method"]], on="sample_id", how="left")
    out = {"n": int(len(pred)), "n_real": int((pred.label == 0).sum()), "n_fake": int((pred.label == 1).sum()),
           "auc": auc(pred.label, pred.logit), "balanced_accuracy": balanced_accuracy(pred.label, pred.logit)}
    out["recall_by_generator"] = {
        g: float(((d.logit > 0) == (d.label == 1)).mean()) for g, d in pred.groupby("generator_or_method")}  # fake: detected, real: kept real
    return out


def evaluate(model: torch.nn.Module, manifest: pd.DataFrame, root: Path, splits: list[str], variants: list[str],
             device: torch.device, batch_clips: int = 4, num_workers: int = 0, recipe: str = "r1", meta_model=None) -> dict:
    """-> {split: {variant: {n, n_real, n_fake, auc, balanced_accuracy, recall_by_generator}, "metadata_auc": float}}.
    metadata_auc is the metadata-only reference (dfd.train.metadata_ref) of the split when `meta_model` is given.

    'clean' reads the master pixels untouched. Other variants read the fixed degraded copies made once by
    `build_eval_copies`; a sample without a copy for a variant is an error (the copies must exist before evaluating).
    """
    result: dict = {}
    for sp in splits:
        sub = manifest[manifest.split == sp].reset_index(drop=True)
        if sub.empty:
            continue
        result[sp] = {}
        if meta_model is not None:
            from dfd.train.metadata_ref import metadata_auc
            result[sp]["metadata_auc"] = metadata_auc(meta_model, sub)
        for v in variants:
            if v != "clean":
                missing = [s for s in sub.sample_id if not variant_path(Path(root), recipe, v, s).exists()]
                if missing:
                    raise FileNotFoundError(f"{len(missing)} fixed '{v}' copies missing for split {sp} (e.g. {missing[0]}); run build_eval_copies")
            ds = ClipDataset(sub, root, variant=v, recipe=recipe)
            result[sp][v] = _summarise(predict(model, ds, device, batch_clips, num_workers), sub)
    return result
