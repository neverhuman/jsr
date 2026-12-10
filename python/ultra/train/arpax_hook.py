"""Clean, trainer-agnostic plug-in for Compositional ARPA-X v2 auxiliary phonetic supervision.

Allows any Conformer training loop (`trainer.py`, `h73_train.py`, etc.) to attach our removable
parallel `CompositionalArpaxHead` (243-class stress + syllable-position + coarticulation CTC) with:
  - 0.00% live inference overhead (strictly parallel, stripped on export via `strip_arpax_keys`)
  - safe mixed-corpus batching (MLS / unlabeled utterances are masked out with zero crash/NaN)
  - exact repeat-aware CTC feasibility filtering (`T >= U + R`) even under speed perturbation
  - optional intermediate-block tap (`tap_block`) or top-encoder supervision
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from phonetics.build_labels_v2 import PhoneLabelsV2
from phonetics.head import CompositionalArpaxHead, arpax_ctc_loss_sum


@dataclass(frozen=True)
class ArpaxLossResult:
    loss: torch.Tensor
    valid_utts: int
    valid_tokens: int


class ArpaxAuxPlugIn(nn.Module):
    """Stateful wrapper pairing `PhoneLabelsV2` lookup with `CompositionalArpaxHead`."""

    def __init__(
        self,
        labels_path: str,
        d_in: int,
        d_hid: int = 256,
        *,
        use_residual: bool = False,
    ) -> None:
        super().__init__()
        self.labels = PhoneLabelsV2(labels_path)
        self.head = CompositionalArpaxHead(
            d_in=d_in,
            vocab=self.labels.vocab,
            d_hid=d_hid,
            use_residual=use_residual,
        )

    @property
    def vocab_size(self) -> int:
        return self.labels.vocab_size

    @property
    def labels_sha256(self) -> str:
        return self.labels.sha256

    def compute_loss(
        self,
        enc: torch.Tensor,
        enc_lens: torch.Tensor,
        uids: list[str] | tuple[str, ...],
    ) -> ArpaxLossResult:
        """Compute mean per-token repeat-aware ARPA-X CTC loss on labeled utterances in `uids`.

        If no utterance in the microbatch has a phone label (e.g., pure MLS microbatch), returns a
        graph-connected zero tensor (`0.0 * logits.sum()`) so DDP/autograd never stalls or diverges.
        """
        device = enc.device
        targets: list[torch.Tensor] = []
        keep_idx: list[int] = []
        for i, uid in enumerate(uids):
            # Support both bare LibriSpeech UIDs ("103-1240-0000") and corpus-prefixed UIDs.
            ids = self.labels.get_ids(uid)
            if ids is None and ":" in uid:
                ids = self.labels.get_ids(uid.split(":", 1)[1])
            if ids is not None and len(ids) > 0:
                keep_idx.append(i)
                targets.append(torch.as_tensor(ids, dtype=torch.long))

        if not keep_idx:
            # Touch head parameters with 0 weight to keep DDP reducer happy.
            zero = self.head(enc[:1, :1]).sum() * 0.0
            return ArpaxLossResult(loss=zero, valid_utts=0, valid_tokens=0)

        idx_t = torch.tensor(keep_idx, dtype=torch.long, device=device)
        sub_enc = enc.index_select(0, idx_t)
        sub_lens = enc_lens.index_select(0, idx_t)
        logits = self.head(sub_enc)
        loss_sum, n_toks = arpax_ctc_loss_sum(logits, sub_lens, targets)
        if n_toks <= 0:
            zero = logits[:1, :1].sum() * 0.0
            return ArpaxLossResult(loss=zero, valid_utts=0, valid_tokens=0)
        return ArpaxLossResult(
            loss=loss_sum / float(n_toks),
            valid_utts=len(keep_idx),
            valid_tokens=n_toks,
        )


def strip_arpax_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return a shallow copy of `state_dict` with all training-only `arpax_*` weights removed."""
    return {k: v for k, v in state_dict.items() if not (k.startswith("arpax_") or ".arpax_" in k)}
