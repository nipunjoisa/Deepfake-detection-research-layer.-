"""Effort / SVD PEFT (ablation candidate): orthogonal subspace decomposition for the open_clip ViT-B/16 vision tower.

Source. Yan et al., "Orthogonal Subspace Decomposition for Generalizable AI-Generated Image Detection" (ICML 2025;
first arXiv title "Effort: Efficient Orthogonal Modeling for Generalizable AI-Generated Image Detection", arXiv:2411.15633) and
the authors' code, github.com/YZY-stack/Effort-AIGI-Detection, DeepfakeBench/training/detectors/effort_detector.py
(read for the details the paper leaves open). Their backbone is CLIP ViT-L/14 (HF layout); this module re-implements the
method for our CLIP ViT-B/16 (open_clip layout). No code was copied.

What the method does (paper Sec. 3, official code):
  * every adapted weight W (n x n) is decomposed once, W = U S V^T (full SVD). The top r singular triplets form a frozen
    "main" part W_r, the remaining n-r triplets form the residual dW. Only dW is trained, as the factors
    U_res, S_res, V_res (official code: three trainable nn.Parameters per layer; everything else frozen). The layer computes
    x (W_r + U_res diag(S_res) V_res)^T + b.
  * adapted weights: the linear layers of every self-attention block (q, k, v and output projection, all blocks). Not the MLP.
  * the tuned setting is n - r = 1 (one trainable singular component per matrix); official code r = 1023 of 1024.
  * the head is a plain trainable linear layer.
  * paper loss: L = L_cls + l1 * mean L_orth + l2 * mean L_ksv, with L_orth = ||Uh^T Uh - I||_F^2 + ||Vh^T Vh - I||_F^2 for
    Uh = [U_r, U_res], Vh = [V_r, V_res] and L_ksv = | ||W_eff||_F^2 - ||W||_F^2 |.

What is adapted here (ViT-B/16, d = 768): 12 blocks x {q, k, v, out_proj}, each 768 x 768 = 48 matrices. With n - r = 1 each
matrix adds 768 + 768 + 1 = 1,537 trainable values: 73,776 in the backbone, plus the 513-parameter head = 74,289 trainable.

Choices where the paper or code is unclear (and why):
  1. Which end of the spectrum is "residual": the smallest singular values (indices r.. of the sorted SVD), as in the code.
  2. Exact initial equivalence. The official code builds the frozen part from the top-r factors. Here the frozen part is
     W_main = W - dW computed in float64 and rounded once to fp32, so W_main + dW reproduces W up to one fp32 rounding. This
     is the same decomposition (W_main equals the top-r reconstruction up to float error) but makes the unit-test equality
     hold to ~1e-6 instead of the ~1e-5 an fp32 SVD reconstruction gives.
  3. open_clip packs q, k, v in `in_proj_weight` (3d x d). It is split into three d x d matrices for the SVD (each is a
     separate matrix in the paper's HF model) and the three effective weights are concatenated again for one GEMM.
  4. Biases are frozen (the official code freezes everything except the residual factors and the head).
  5. Losses: the paper gives lambda1, lambda2 nowhere, and the official `get_losses` has both terms commented out
     (training is cross-entropy only). So `lam_orth = lam_ksv = 0` by default and the regularisers are implemented and unit
     tested but off. With lam > 0 the trainer adds `model.peft_aux_loss(labels)` to the BCE loss. L_orth uses the
     exact identity ||Uh^T Uh - I||^2 = 2 ||U_r^T U_res||^2 + ||U_res^T U_res - I||^2 (U_r is orthonormal and frozen), which
     needs U_r and V_r in memory (about 4.7 MB per matrix); they are stored only when lam_orth > 0.
  6. No weight decay or learning-rate prescription is applied here (paper: Adam, 2e-4 fixed); that stays a harness setting.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SVDResidualLinear(nn.Module):
    """y = x (W_main + U_res diag(S_res) Vh_res)^T + b with W_main frozen and (U_res, S_res, Vh_res) trainable."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None, residual_rank: int = 1, keep_main_factors: bool = False):
        super().__init__()
        out_f, in_f = weight.shape
        k = int(residual_rank)
        if not 1 <= k <= min(out_f, in_f):
            raise ValueError(f"residual_rank must be in [1, {min(out_f, in_f)}]")
        w64 = weight.detach().double()
        u, s, vh = torch.linalg.svd(w64, full_matrices=False)
        u_res, s_res, vh_res = u[:, -k:], s[-k:], vh[-k:]
        delta = (u_res * s_res) @ vh_res
        self.weight_main = nn.Parameter((w64 - delta).to(weight.dtype), requires_grad=False)
        self.bias = None if bias is None else nn.Parameter(bias.detach().clone(), requires_grad=False)
        self.U_residual = nn.Parameter(u_res.to(weight.dtype).contiguous())
        self.S_residual = nn.Parameter(s_res.to(weight.dtype).contiguous())
        self.V_residual = nn.Parameter(vh_res.to(weight.dtype).contiguous())          # rows of V^T, shape (k, in)
        self.residual_rank, self.rank_main = k, min(out_f, in_f) - k
        self.register_buffer("fro2_original", (w64 ** 2).sum().to(weight.dtype), persistent=False)
        if keep_main_factors:
            self.register_buffer("U_main", u[:, :-k].to(weight.dtype).contiguous(), persistent=False)
            self.register_buffer("V_main", vh[:-k].to(weight.dtype).contiguous(), persistent=False)
        else:
            self.U_main = self.V_main = None

    def delta_weight(self) -> torch.Tensor:
        return (self.U_residual * self.S_residual) @ self.V_residual

    def effective_weight(self) -> torch.Tensor:
        return self.weight_main + self.delta_weight()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_weight(), self.bias)

    def orthogonal_loss(self) -> torch.Tensor:
        """||[U_r U_res]^T [U_r U_res] - I||_F^2 + same for V (paper Eq.), using that U_r, V_r are orthonormal and frozen."""
        if self.U_main is None:
            raise RuntimeError("module was built without main factors (keep_main_factors=False)")
        eye = torch.eye(self.residual_rank, device=self.U_residual.device, dtype=self.U_residual.dtype)
        lu = 2 * (self.U_main.T @ self.U_residual).pow(2).sum() + (self.U_residual.T @ self.U_residual - eye).pow(2).sum()
        lv = 2 * (self.V_main @ self.V_residual.T).pow(2).sum() + (self.V_residual @ self.V_residual.T - eye).pow(2).sum()
        return lu + lv

    def keep_sv_loss(self) -> torch.Tensor:
        """| ||W_eff||_F^2 - ||W_original||_F^2 | (paper L_ksv)."""
        return (self.effective_weight().pow(2).sum() - self.fro2_original).abs()


class EffortMHA(nn.Module):
    """Self-attention (batch_first, no mask, no dropout) whose q, k, v and output projections are SVDResidualLinear.

    Same function as `ContiguousMHA` / `nn.MultiheadAttention` at initialisation.
    """

    def __init__(self, mha: nn.Module, residual_rank: int = 1, keep_main_factors: bool = False):
        super().__init__()
        d = mha.embed_dim
        self.embed_dim, self.num_heads, self.head_dim, self.batch_first = d, mha.num_heads, d // mha.num_heads, True
        w, b = mha.in_proj_weight, mha.in_proj_bias
        mk = lambda i: SVDResidualLinear(w[i * d:(i + 1) * d], b[i * d:(i + 1) * d], residual_rank, keep_main_factors)  # noqa: E731
        self.q_proj, self.k_proj, self.v_proj = mk(0), mk(1), mk(2)
        self.out_proj = SVDResidualLinear(mha.out_proj.weight, mha.out_proj.bias, residual_rank, keep_main_factors)

    def svd_layers(self) -> dict[str, SVDResidualLinear]:
        return {"q_proj": self.q_proj, "k_proj": self.k_proj, "v_proj": self.v_proj, "out_proj": self.out_proj}

    def forward(self, query, key=None, value=None, need_weights=False, attn_mask=None, **_):
        if attn_mask is not None:
            raise ValueError("mask-free vision tower only")
        if key is not None and key is not query or value is not None and value is not query:
            raise ValueError("self-attention only")
        n, l, d = query.shape
        w = torch.cat([self.q_proj.effective_weight(), self.k_proj.effective_weight(), self.v_proj.effective_weight()])
        b = torch.cat([self.q_proj.bias, self.k_proj.bias, self.v_proj.bias])
        qkv = F.linear(query, w, b).view(n, l, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2]).transpose(1, 2).reshape(n, l, d)
        return self.out_proj(out), None


def apply_effort_svd_peft(model: nn.Module, backbone: nn.Module, head: nn.Module, residual_rank: int = 1,
                          lam_orth: float = 0.0, lam_ksv: float = 0.0, **_ignored) -> dict:
    """Freeze `model`, replace every block's self-attention by EffortMHA, train only the residual factors and the head.

    Returns the same report as the LayerNorm mode plus the Effort details (layers adapted, rank split)."""
    from dfd.models.peft.layernorm import trainable_report

    model.requires_grad_(False)
    keep = lam_orth > 0
    layers = []
    for i, blk in enumerate(backbone.transformer.resblocks):
        blk.attn = EffortMHA(blk.attn, residual_rank, keep_main_factors=keep)
        layers += [(f"transformer.resblocks.{i}.attn.{n}", m) for n, m in blk.attn.svd_layers().items()]
    for _, m in layers:
        for nme in ("U_residual", "S_residual", "V_residual"):
            getattr(m, nme).requires_grad_(True)
    head.requires_grad_(True)
    svd_mods = [m for _, m in layers]

    def aux_loss(labels=None) -> torch.Tensor:
        ref = svd_mods[0].U_residual
        out = ref.new_zeros(())
        if lam_orth > 0:
            out = out + lam_orth * torch.stack([m.orthogonal_loss() for m in svd_mods]).mean()
        if lam_ksv > 0:
            out = out + lam_ksv * torch.stack([m.keep_sv_loss() for m in svd_mods]).mean()
        return out

    model.peft_aux_loss = aux_loss if (lam_orth > 0 or lam_ksv > 0) else None
    rep = trainable_report(model, backbone, head)
    n = svd_mods[0].weight_main.shape[0]
    res_ids = {id(getattr(m, k)) for m in svd_mods for k in ("U_residual", "S_residual", "V_residual")}
    rep.update({
        "mode": "effort_svd", "residual_rank": residual_rank, "rank_main": n - residual_rank, "matrix_size": n,
        "adapted_matrices": [name for name, _ in layers], "n_adapted_matrices": len(layers),
        "residual_trainable": sum(p.numel() for p in model.parameters() if id(p) in res_ids),
        "lam_orth": lam_orth, "lam_ksv": lam_ksv,
    })
    rep["other_trainable"] = rep["trainable"] - rep["residual_trainable"] - rep["head_trainable"] - rep["layernorm_trainable"]
    return rep
