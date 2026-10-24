"""DevFD PEFT (ablation candidate): Real-LoRA + Fake-LoRA experts in the FFN of the CLIP ViT-B/16 vision tower.

Source. Zhang, Gao, Peng, Zhu, Lei, "DevFD: Developmental Face Forgery Detection by Learning Shared and Orthogonal LoRA
Subspaces", NeurIPS 2025, arXiv:2509.19230 (read: arXiv HTML v3, main text and Appendix C.2 / D.3). The paper says it will
release code but I found no repository (searched arXiv, the NeurIPS page and the web); this is therefore an implementation
from the paper text alone, and several details are not given in the paper. No code was copied.

Identification: the name, a CLIP-pretrained ViT-B/16 backbone (Appendix D.3: "we choose the ViT-B/16 as our backbone"), a frozen
backbone with LoRA experts (a Real-LoRA and one Fake-LoRA per forgery type) in the FFN of every block. NOTE the mismatch with
how this project uses it: DevFD is a CONTINUAL-learning method (tasks arrive one by one, earlier Fake-LoRAs are frozen,
a new one is orthogonal to them). Here it is used as a PEFT variant trained jointly. `n_fake` is the number of Fake-LoRA slots;
with the default `n_fake=1` the orthogonality loss is empty (there is no earlier Fake-LoRA) and the variant reduces to
"Real-LoRA + one Fake-LoRA with soft routing and the label-guided balancing loss".

Implemented from the paper:
  * frozen backbone; LoRA dW = A B on the FFN weights of every block; expert 0 = Real-LoRA, experts 1..n_fake = Fake-LoRAs.
  * the FFN output is the frozen FFN output plus a response-weighted sum of the expert outputs, e = FFN(x) + sum_k w_k o_k(x)
    (paper Eq. 3, 10, 11; the paper gives no router parameters, it says the router aggregates all LoRA outputs).
  * orthogonal loss between the newest Fake-LoRA B_t and earlier ones: L_ort = 1/(t-1) sum_i ||B_t^T B_i||_F^2 (paper Eq. 5, 9,
    subspace term; B_i is the (d_out x r) factor).
  * label-guided localized balancing loss (Eq. 10, 12, 13): response matrix I (experts x samples, per-token softmax over experts
    summed over tokens), C = 1 - delta where the expert type matches the sample label (real label -> Real-LoRA, fake label ->
    Fake-LoRAs) and 1 + delta elsewhere, L_llb = var(I o C) / mean(I o C). Paper values: delta = 0.15, lambda3 = 0.2.
  * total loss L = L_cls + lam_orth * L_ort + lam_llb * L_llb, added by the trainer through `model.peft_aux_loss(labels)`.

Choices where the paper is unclear (and why):
  1. LoRA is put on BOTH FFN matrices (open_clip c_fc 768->3072 and c_proj 3072->768) in all 12 blocks; the paper only says "FFN weights".
  2. Rank r = 8, alpha = r (scale 1). The paper chose r by an InfLoRA-style grid search and the value is not in the text.
     LoRA init: A ~ the nn.Linear default init, B = 0, so the output at initialisation equals the unmodified model exactly.
  3. The scalar "response" of an expert for a token (the paper writes omega, "the output of expert k") is taken as the L2 norm of
     the expert's output, omega_k = ||B_k A_k x||. It is computed through the r x r Gram matrix B_k^T B_k without
     materialising the d_out-sized expert outputs (6 GB GPU). Softmax temperature tau = 1.
  4. Weights in the mixture: w_k = (n_fake + 1) * softmax_k(omega / tau), so uniform responses give weight 1 for every expert
     (a plain sum). The paper's Eq. 11 does not fix this normalisation.
  5. I sums the per-token softmax over tokens in the paper; here it is the token MEAN (a constant factor 1/L, which cancels in
     var/mean). Frame-level responses use the clip's video label repeated for its frames.
  6. NOT implemented: the gradient-orthogonality term G_{i,t} = (V_t)_r B_i (needs an SVD of each layer's batch input features),
     and the lambda1/lambda2 epoch schedule (0.5/0.5, then 1/0.1, then 1/0.01). `lam_orth` is a constant (default 0.5, the
     paper's first-phase value). Previous Fake-LoRAs are frozen by detaching their slice of the stacked parameter
     (`set_active_fake`); the optimiser still holds the full tensors, so use weight_decay = 0 (harness default) in that mode.
  7. The paper's backbone is pre-trained on FF++ reals with self-blended images in the main text; here it is the OpenAI CLIP
     ViT-B/16 of the project (Appendix D.3 describes a CLIP ViT).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class DevFDLinear(nn.Module):
    """y = base(x) + sum_k w_k(x) B_k A_k x, experts k = 0 (Real) .. n_fake (Fake-LoRAs), base frozen."""

    def __init__(self, base: nn.Linear, n_fake: int = 1, rank: int = 8, tau: float = 1.0):
        super().__init__()
        self.base = base
        self.n_exp, self.rank, self.tau = n_fake + 1, rank, tau
        out_f, in_f = base.weight.shape
        a = torch.empty(self.n_exp, rank, in_f)
        for k in range(self.n_exp):
            nn.init.kaiming_uniform_(a[k], a=math.sqrt(5))          # nn.Linear default
        self.A = nn.Parameter(a)                                      # (E, r, in)
        self.B = nn.Parameter(torch.zeros(self.n_exp, out_f, rank))   # (E, out, r)
        self.register_buffer("expert_trainable", torch.ones(self.n_exp, dtype=torch.bool), persistent=False)
        self._resp: torch.Tensor | None = None

    def _eff(self) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.expert_trainable
        if bool(m.all()):
            return self.A, self.B
        mm = m.view(-1, 1, 1)
        return torch.where(mm, self.A, self.A.detach()), torch.where(mm, self.B, self.B.detach())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self._eff()
        h = torch.einsum("...i,eri->...er", x, a)                              # (..., E, r)
        gram = torch.einsum("eor,eos->ers", b, b)                               # (E, r, r)
        omega = (torch.einsum("...er,ers,...es->...e", h, gram, h) + 1e-8).sqrt()   # ||B_k A_k x||
        p = torch.softmax(omega / self.tau, dim=-1)                              # (..., E) per-token softmax over experts
        if self.training:
            self._resp = p
        hw = (p * self.n_exp).unsqueeze(-1) * h                                  # (..., E, r)
        lora = hw.flatten(-2) @ b.permute(1, 0, 2).reshape(b.shape[1], -1).T    # (..., E*r) @ (E*r, out)
        return self.base(x) + lora

    def response_matrix(self) -> torch.Tensor:
        """(E, N): per-token softmax response averaged over tokens, from the last training forward."""
        if self._resp is None:
            raise RuntimeError("no training forward has run yet")
        p = self._resp
        return p.flatten(1, -2).mean(1).T if p.dim() > 3 else p.mean(1).T


def _ffn_linears(backbone: nn.Module):
    for i, blk in enumerate(backbone.transformer.resblocks):
        yield i, blk.mlp


def apply_devfd_peft(model: nn.Module, backbone: nn.Module, head: nn.Module, n_fake: int = 1, rank: int = 8,
                     tau: float = 1.0, lam_orth: float = 0.5, lam_llb: float = 0.2, delta: float = 0.15,
                     active_fake: int | None = None, blocks: list[int] | None = None, **_ignored) -> dict:
    """Freeze `model`, wrap both FFN linears of every block (or only those in `blocks`, for capacity matching, m29) in DevFDLinear,
    train only the LoRA experts and the head."""
    from dfd.models.peft.layernorm import trainable_report

    model.requires_grad_(False)
    mods: list[DevFDLinear] = []
    for i, mlp in _ffn_linears(backbone):
        if blocks is not None and i not in blocks:
            continue
        for name in ("c_fc", "c_proj"):
            lin = DevFDLinear(getattr(mlp, name), n_fake=n_fake, rank=rank, tau=tau)
            setattr(mlp, name, lin)
            mods.append(lin)
    for m in mods:
        m.A.requires_grad_(True)
        m.B.requires_grad_(True)
    head.requires_grad_(True)

    def set_active_fake(t: int | None) -> None:
        """Developmental mode: Fake-LoRAs 1..t-1 are frozen, Real-LoRA, Fake-LoRA t and later stay trainable. None = all trainable."""
        for m in mods:
            m.expert_trainable.fill_(True)
            if t is not None:
                m.expert_trainable[1:t] = False

    def orth_loss() -> torch.Tensor:
        """1/(t-1) sum_i ||B_t^T B_i||_F^2 for the newest Fake-LoRA t = n_fake against earlier Fake-LoRAs, mean over layers."""
        ref = mods[0].B
        if n_fake < 2:
            return ref.new_zeros(())
        t = n_fake
        # earlier Fake-LoRAs are fixed references (detached): the new one is pushed away from them, not the reverse
        terms = [torch.stack([(m.B[t].T @ m.B[i].detach()).pow(2).sum() for i in range(1, t)]).mean() for m in mods]
        return torch.stack(terms).mean()

    def llb_loss(labels: torch.Tensor) -> torch.Tensor:
        """var(I o C) / mean(I o C), I = response matrix (experts x frames), C = 1-delta on type match else 1+delta; mean over layers."""
        vals = []
        for m in mods:
            i_mat = m.response_matrix()                                         # (E, N)
            n = i_mat.shape[1]
            y = labels.repeat_interleave(n // labels.shape[0]).to(i_mat.device)  # frame labels (fake = 1)
            fake_expert = torch.arange(m.n_exp, device=i_mat.device).view(-1, 1) >= 1
            match = fake_expert == (y.view(1, -1) > 0.5)
            c = torch.where(match, 1.0 - delta, 1.0 + delta).to(i_mat.dtype)
            ic = i_mat * c
            vals.append(ic.var() / ic.mean())
        return torch.stack(vals).mean()

    def aux_loss(labels: torch.Tensor) -> torch.Tensor:
        out = mods[0].A.new_zeros(())
        if lam_orth > 0:
            out = out + lam_orth * orth_loss()
        if lam_llb > 0:
            out = out + lam_llb * llb_loss(labels)
        return out

    model.peft_aux_loss = aux_loss
    model.devfd_set_active_fake = set_active_fake
    model.devfd_losses = lambda labels: {"orth": orth_loss(), "llb": llb_loss(labels)}
    set_active_fake(active_fake)
    rep = trainable_report(model, backbone, head)
    lora_ids = {id(p) for m in mods for p in (m.A, m.B)}
    rep.update({
        "mode": "devfd", "n_fake": n_fake, "n_experts": n_fake + 1, "rank": rank, "tau": tau, "lam_orth": lam_orth, "lam_llb": lam_llb,
        "delta": delta, "adapted_linears": len(mods), "blocks": sorted(blocks) if blocks is not None else list(range(12)),
        "adapted_where": "FFN c_fc and c_proj of " + ("all 12 blocks" if blocks is None else f"blocks {sorted(blocks)}"),
        "lora_trainable": sum(p.numel() for p in model.parameters() if id(p) in lora_ids),
    })
    rep["other_trainable"] = rep["trainable"] - rep["lora_trainable"] - rep["head_trainable"] - rep["layernorm_trainable"]
    return rep
