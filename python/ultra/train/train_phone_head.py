#!/usr/bin/env python3
"""Train a compact 460 KB drop-in sidecar `phone_head.safetensors` CTC Phoneme Head on the
EXACT frozen 25 Hz INT8 encoder states extracted from released `isosyll-model v5.0.0`.

Architecture (0.03 ms / 160 ms chunk on CPU, 100% orthogonal to BPE RNN-T LM bias):
    h_25hz (384) -> Linear(384, 256) -> SiLU -> LayerNorm(256) -> Linear(256, 71) -> CTC

Vocabulary (71 classes):
    0: <blank>
    1..70: exact 70 ARPAbet MFA phones from `mfa_phones_train960_v1.npz`
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import struct
import subprocess
import time

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

MFA_PHONES = (
    "AA0", "AA1", "AA2", "AE0", "AE1", "AE2", "AH0", "AH1", "AH2",
    "AO0", "AO1", "AO2", "AW0", "AW1", "AW2", "AY0", "AY1", "AY2",
    "B", "CH", "D", "DH", "EH0", "EH1", "EH2", "ER0", "ER1", "ER2",
    "EY0", "EY1", "EY2", "F", "G", "HH", "IH0", "IH1", "IH2",
    "IY0", "IY1", "IY2", "JH", "K", "L", "M", "N", "NG",
    "OW0", "OW1", "OW2", "OY0", "OY1", "OY2", "P", "R", "S", "SH",
    "T", "TH", "UH0", "UH1", "UH2", "UW0", "UW1", "UW2", "V", "W",
    "Y", "Z", "ZH", "spn",
)
VOCAB_SIZE = 1 + len(MFA_PHONES)  # 71 (0 = blank)


class PhoneCtcHead(nn.Module):
    def __init__(self, d_in: int = 384, d_hid: int = 256, n_out: int = VOCAB_SIZE):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ln = nn.LayerNorm(d_hid)
        self.fc2 = nn.Linear(d_hid, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.ln(F.silu(self.fc1(x))))


def write_safetensors_f32(path: str, tensors: dict[str, torch.Tensor], meta: dict[str, str]) -> None:
    header: dict = {"__metadata__": meta}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        arr = tensors[name].detach().cpu().float().contiguous().numpy()
        raw = arr.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for c in chunks:
            fh.write(c)
    os.replace(tmp, path)


def edit_dist(a: list[int], b: list[int]) -> int:
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if a[i - 1] == b[j - 1] else 1))
            prev = cur
    return dp[m]


def greedy_ctc_collapse(ids: list[int]) -> list[int]:
    out: list[int] = []
    prev = 0
    for idx in ids:
        if idx != 0 and idx != prev:
            out.append(idx)
        prev = idx
    return out


def prepare_and_extract(
    parquet_root: str,
    mfa_npz: str,
    model_dir: str,
    dump_enc_bin: str,
    work_dir: str,
    max_utts: int = 14000,
    threads: int = 48,
) -> tuple[str, str]:
    enc_bin = os.path.join(work_dir, "enc_i16.bin")
    enc_idx = os.path.join(work_dir, "enc_index.tsv")
    if os.path.exists(enc_bin) and os.path.exists(enc_idx):
        return enc_bin, enc_idx

    os.makedirs(os.path.join(work_dir, "pcm"), exist_ok=True)
    z = np.load(mfa_npz, allow_pickle=False)
    mfa_uids = {u.decode("ascii") for u in z["uids"]}

    shards = sorted(glob.glob(os.path.join(parquet_root, "train.clean.100", "*.parquet")))
    shards += sorted(glob.glob(os.path.join(parquet_root, "train.clean.360", "*.parquet")))[:8]
    manifest = os.path.join(work_dir, "manifest.tsv")
    n = 0
    with open(manifest, "w", encoding="utf-8") as mf:
        for sp in shards:
            tbl = pq.read_table(sp, columns=["id", "audio"])
            for uid, aud in zip(tbl.column("id").to_pylist(), tbl.column("audio").to_pylist(), strict=True):
                if uid not in mfa_uids:
                    continue
                raw = aud["bytes"] if isinstance(aud, dict) else aud
                pcm, sr = sf.read(io.BytesIO(raw), dtype="int16")
                if sr != 16000 or pcm.ndim != 1 or len(pcm) < 16000 or len(pcm) > 15 * 16000:
                    continue
                p_out = os.path.join(work_dir, "pcm", f"{uid}.pcm")
                pcm.tofile(p_out)
                mf.write(f"{uid}\t{p_out}\n")
                n += 1
                if n >= max_utts:
                    break
            if n >= max_utts:
                break
    print(f"[train_phone_head] Prepared {n} PCM files -> running dump_enc ({threads} threads)...", flush=True)
    subprocess.run([dump_enc_bin, model_dir, manifest, work_dir, str(threads)], check=True)
    # Clean raw PCMs to free /dev/shm immediately
    subprocess.run(["rm", "-rf", os.path.join(work_dir, "pcm")], check=True)
    return enc_bin, enc_idx


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", default="/mnt/xbabe3-external/xsr/tools/isosyll/model/isosyll-model")
    ap.add_argument("--dump-enc-bin", required=True)
    ap.add_argument("--parquet-root", default="/mnt/xbabe3-external/jsr/corpora/librispeech/hf_parquet/all")
    ap.add_argument("--mfa", default="/mnt/xbabe3-external/jsr/h48-latency/data/mfa_train960_v1/mfa_phones_train960_v1.npz")
    ap.add_argument("--work-dir", default="/dev/shm/jsr_phone")
    ap.add_argument("--out", required=True, help="Output phone_head.safetensors path")
    ap.add_argument("--max-utts", type=int, default=12000)
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--d-hid", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    a = ap.parse_args()

    t0 = time.time()
    enc_bin, enc_idx = prepare_and_extract(
        a.parquet_root, a.mfa, a.model_dir, a.dump_enc_bin, a.work_dir, a.max_utts, a.threads
    )

    z = np.load(a.mfa, allow_pickle=False)
    mfa_map = {u.decode("ascii"): i for i, u in enumerate(z["uids"])}
    mfa_off = z["phone_offsets"]
    mfa_pid = z["phone_id"]

    # Memory-map exact INT8-dumped 25 Hz encoder features
    feats_mm = np.memmap(enc_bin, dtype=np.int16, mode="r").reshape(-1, a.d_model)
    records: list[tuple[str, int, int, np.ndarray, str]] = []
    for line in open(enc_idx, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 3:
            continue
        uid, off, nf = parts[0], int(parts[1]), int(parts[2])
        bpe_txt = parts[3] if len(parts) > 3 else ""
        mi = mfa_map.get(uid)
        if mi is None:
            continue
        pids = mfa_pid[int(mfa_off[mi]) : int(mfa_off[mi + 1])].astype(np.int64) + 1  # 1..70 (0=blank)
        if len(pids) == 0 or nf < len(pids) + 2:
            continue
        records.append((uid, off, nf, pids, bpe_txt))

    # Speaker-disjoint 95/5 train/val split (LibriSpeech uid format: <spk>-<chap>-<utt>)
    spks = sorted({r[0].split("-")[0] for r in records})
    val_spks = set(spks[::20])
    train_recs = [r for r in records if r[0].split("-")[0] not in val_spks]
    val_recs = [r for r in records if r[0].split("-")[0] in val_spks]
    print(f"[train_phone_head] Loaded {len(train_recs)} train / {len(val_recs)} val utts ({len(val_spks)} held-out speakers)", flush=True)

    dev = torch.device("cuda" if (a.device == "cuda" or (a.device == "auto" and torch.cuda.is_available())) else "cpu")
    torch.set_num_threads(min(8, a.threads))
    print(f"[train_phone_head] Training on device={dev}", flush=True)
    head = PhoneCtcHead(a.d_model, a.d_hid, VOCAB_SIZE).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-4)
    total_steps = a.epochs * max(1, len(train_recs) // a.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-4)
    rng = np.random.default_rng(42)

    def _collate(batch_recs):
        B = len(batch_recs)
        max_t = max(r[2] for r in batch_recs)
        x = torch.zeros((B, max_t, a.d_model), dtype=torch.float32)
        in_lens = torch.zeros(B, dtype=torch.long)
        tgt_list = []
        tgt_lens = torch.zeros(B, dtype=torch.long)
        for i, (_, off, nf, pids, _) in enumerate(batch_recs):
            x[i, :nf] = torch.from_numpy(feats_mm[off : off + nf].astype(np.float32) / 1024.0)
            in_lens[i] = nf
            tgt_list.append(torch.from_numpy(pids))
            tgt_lens[i] = len(pids)
        return x, in_lens, torch.cat(tgt_list), tgt_lens

    best_per = 100.0
    best_sd = None
    for ep in range(1, a.epochs + 1):
        head.train()
        order = rng.permutation(len(train_recs))
        losses = []
        for i0 in range(0, len(order), a.batch_size):
            batch = [train_recs[int(j)] for j in order[i0 : i0 + a.batch_size]]
            if len(batch) < 4:
                continue
            x, in_l, tgts, tgt_l = _collate(batch)
            lp = F.log_softmax(head(x.to(dev)), dim=-1).transpose(0, 1)
            loss = F.ctc_loss(lp, tgts.to(dev), in_l.to(dev), tgt_l.to(dev), blank=0, zero_infinity=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            opt.step()
            sched.step()
            losses.append(float(loss.item()))

        head.eval()
        ed_tot, ref_tot = 0, 0
        samples = []
        with torch.no_grad():
            for i0 in range(0, len(val_recs), 64):
                batch = val_recs[i0 : i0 + 64]
                x, in_l, _, _ = _collate(batch)
                preds = head(x.to(dev)).argmax(dim=-1).cpu().tolist()
                for rec, pred_seq, nf in zip(batch, preds, in_l.tolist(), strict=True):
                    hyp = greedy_ctc_collapse(pred_seq[:nf])
                    ref = rec[3].tolist()
                    ed_tot += edit_dist(ref, hyp)
                    ref_tot += len(ref)
                    if len(samples) < 2:
                        samples.append((rec[0], rec[4], " ".join(MFA_PHONES[p - 1] for p in hyp[:18])))
        per = 100.0 * ed_tot / max(1, ref_tot)
        print(f"[train_phone_head] ep={ep:02d}/{a.epochs} ctc_loss={np.mean(losses):.4f} val_PER={per:.2f}% elapsed={time.time()-t0:.1f}s", flush=True)
        if per < best_per:
            best_per = per
            best_sd = {k: v.detach().clone() for k, v in head.state_dict().items()}

    assert best_sd is not None
    meta = {
        "schema": "ultra.phone-head/v1",
        "d_in": str(a.d_model),
        "d_hid": str(a.d_hid),
        "n_out": str(VOCAB_SIZE),
        "val_per_pct": f"{best_per:.2f}",
        "vocab": " ".join(["<blank>", *MFA_PHONES]),
    }
    write_safetensors_f32(a.out, best_sd, meta)
    print(f"[train_phone_head] Exported {a.out} ({os.path.getsize(a.out)/1024:.1f} KiB) best_val_PER={best_per:.2f}%", flush=True)
    for uid, txt, ph in samples:
        print(f"  SAMPLE {uid} | text={txt[:60]!r} | phones=/{ph}/", flush=True)


if __name__ == "__main__":
    main()
