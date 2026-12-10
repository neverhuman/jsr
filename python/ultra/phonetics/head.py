"""Compositional ARPA-X auxiliary phoneme head with exact dense folding & repeat-aware CTC loss.

Design properties:
  1. Strictly parallel / removable: does NOT feed back into the encoder residual stream, so
     text-only exports carry ZERO extra FLOPs and ZERO extra parameters.
  2. Compositional factor sharing: parameterises the `[V, d_hid]` output projection as
     `W = M @ E` (+ optional residual `R`), where `E` has only ~69 factor rows (segment, stress,
     release, position, blank). `export_folded_state_dict()` folds `W` into a plain `fc2.weight`
     compatible bit-for-bit with `v5.2.0`'s zero-alloc SIMD `PhoneHead`.
  3. Exact repeat-aware CTC feasibility (`T >= U + R`) and zero-support DDP safety: returns
     `(loss_sum, valid_tokens)` so `train.ddp_loss.global_loss` reduces exact global denominators
     across ranks without NaN/inf or rank hangs when a microbatch has 0 valid phone targets.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from phonetics.arpax import BLANK, factor_matrix
from phonetics.build_labels_v2 import ctc_min_frames


class CompositionalArpaxHead(nn.Module):
    """2-layer MLP CTC head (`d_in -> d_hid -> V`) with factorized output embeddings."""

    def __init__(
        self,
        d_in: int,
        vocab: list[str],
        d_hid: int = 256,
        *,
        use_residual: bool = False,
    ):
        super().__init__()
        if not vocab or vocab[0] != BLANK:
            raise ValueError(f"vocab[0] must be {BLANK!r}")
        self.d_in = int(d_in)
        self.d_hid = int(d_hid)
        self.vocab = list(vocab)
        self.vocab_size = len(self.vocab)
        self.factor_names, rows = factor_matrix(self.vocab)
        self.n_factors = len(self.factor_names)

        # Fixed binary incidence matrix M: [V, n_factors]
        inc = torch.zeros(self.vocab_size, self.n_factors, dtype=torch.float32)
        for tok_idx, facs in enumerate(rows):
            for f_idx in facs:
                inc[tok_idx, f_idx] = 1.0
        self.register_buffer("factor_incidence", inc, persistent=False)

        self.fc1 = nn.Linear(self.d_in, self.d_hid)
        self.norm = nn.LayerNorm(self.d_hid)
        self.factor_emb = nn.Parameter(torch.empty(self.n_factors, self.d_hid))
        self.fc2_bias = nn.Parameter(torch.zeros(self.vocab_size))
        self.residual: nn.Parameter | None = (
            nn.Parameter(torch.zeros(self.vocab_size, self.d_hid)) if use_residual else None
        )
        # Scale factor_emb so folded W = M @ E matches Kaiming/Xavier fan-in variance
        nn.init.normal_(self.factor_emb, mean=0.0, std=1.0 / math.sqrt(self.d_hid * 4.0))

    def folded_weight(self) -> torch.Tensor:
        """Compute exact dense `[V, d_hid]` projection matrix `W = M @ E (+ R)`."""
        w = self.factor_incidence.to(dtype=self.factor_emb.dtype) @ self.factor_emb
        if self.residual is not None:
            w = w + self.residual
        return w

    def forward(self, enc: torch.Tensor) -> torch.Tensor:
        """Forward `[B, T, d_in]` -> FP32 logits `[B, T, V]`."""
        h = self.norm(F.silu(self.fc1(enc)))
        w = self.folded_weight().to(dtype=h.dtype)
        b = self.fc2_bias.to(dtype=h.dtype)
        return F.linear(h, w, b).float()

    @torch.no_grad()
    def export_folded_state_dict(self) -> dict[str, torch.Tensor]:
        """Export plain `fc1 / norm / fc2` FP32 weights loadable by `ultra-engine`'s `PhoneHead`."""
        return {
            "fc1.weight": self.fc1.weight.detach().float().cpu(),
            "fc1.bias": self.fc1.bias.detach().float().cpu(),
            "norm.weight": self.norm.weight.detach().float().cpu(),
            "norm.bias": self.norm.bias.detach().float().cpu(),
            "fc2.weight": self.folded_weight().detach().float().cpu(),
            "fc2.bias": self.fc2_bias.detach().float().cpu(),
        }


def arpax_ctc_loss_sum(
    logits: torch.Tensor,
    enc_lens: torch.Tensor,
    targets: list[torch.Tensor | None],
    *,
    blank: int = 0,
) -> tuple[torch.Tensor, int]:
    """Repeat-aware feasibility-masked CTC loss sum and valid target count.

    Utterances with `target is None`, empty target, or `T < U + R` are excluded cleanly rather
    than relying on `zero_infinity=True`. When no utterance in the batch is feasible, returns
    `(logits.sum() * 0.0, 0)` so autograd & DDP all-reduce stay graph-connected and finite.
    """
    device = logits.device
    valid_b: list[int] = []
    valid_t: list[torch.Tensor] = []
    valid_in_lens: list[int] = []
    valid_tgt_lens: list[int] = []
    total_tokens = 0

    for b, tgt in enumerate(targets):
        if tgt is None or tgt.numel() == 0:
            continue
        t_len = int(enc_lens[b].item())
        tgt_cpu = tgt.detach().cpu().numpy()
        if ctc_min_frames(tgt_cpu) > t_len:
            continue
        valid_b.append(b)
        valid_t.append(tgt.to(device=device, dtype=torch.long))
        valid_in_lens.append(t_len)
        u_len = int(tgt.numel())
        valid_tgt_lens.append(u_len)
        total_tokens += u_len

    if not valid_b:
        return logits.sum() * 0.0, 0

    sel_logits = logits[valid_b].float()
    logp = F.log_softmax(sel_logits, dim=-1).transpose(0, 1)  # (T, B', V)
    flat_targets = torch.cat(valid_t, dim=0)
    in_lens = torch.tensor(valid_in_lens, device=device, dtype=torch.long)
    tgt_lens = torch.tensor(valid_tgt_lens, device=device, dtype=torch.long)
    loss_sum = F.ctc_loss(
        logp,
        flat_targets,
        in_lens,
        tgt_lens,
        blank=blank,
        reduction="sum",
        zero_infinity=False,
    )
    return loss_sum, total_tokens


def lattice_ctc_loss_k2(
    logits: torch.Tensor,
    enc_lens: torch.Tensor,
    lattices: list,
    vocab: dict[str, int],
) -> tuple[torch.Tensor, int]:
    """Differentiable GPU/CPU k2 Lattice-CTC NLL sum over a batch of ARPA-X `Lattice` objects.

    Builds the exact same graph as `phonetics.lattice_ctc.forward_score` via `Lattice.to_openfst(vocab)`
    composed with `k2.ctc_topo`. Returns `(nll_sum, valid_utterances)`.
    """
    import k2

    device = logits.device
    valid_b: list[int] = []
    fsas = []
    for b, lat in enumerate(lattices):
        if lat is None:
            continue
        fst_text = lat.to_openfst(vocab)
        fsa = k2.Fsa.from_openfst(fst_text, acceptor=True)
        fsa = k2.remove_epsilon(fsa)
        fsa = k2.arc_sort(fsa)
        fsas.append(fsa)
        valid_b.append(b)

    if not valid_b:
        return logits.sum() * 0.0, 0

    max_sym = max(vocab.values())
    ctc_topo = k2.ctc_topo(max_sym, modified=False, device=device)
    lat_vec = k2.create_fsa_vec(fsas).to(device)
    decoding_graph = k2.compose(ctc_topo, lat_vec, treat_epsilons_specially=True)
    decoding_graph = k2.connect(decoding_graph)

    logp = F.log_softmax(logits[valid_b].float(), dim=-1)
    # Supervise with exact frame lengths
    b_prime = len(valid_b)
    supervision_segments = torch.zeros((b_prime, 3), dtype=torch.int32)
    supervision_segments[:, 0] = torch.arange(b_prime, dtype=torch.int32)
    supervision_segments[:, 2] = enc_lens[valid_b].detach().cpu().to(torch.int32)
    dense_fsa_vec = k2.DenseFsaVec(logp, supervision_segments)
    lats = k2.intersect_dense(decoding_graph, dense_fsa_vec, output_beam=10.0)
    tot_scores = lats.get_tot_scores(use_double_scores=True, log_semiring=True)
    nll_sum = -tot_scores.sum().float()
    return nll_sum, b_prime
