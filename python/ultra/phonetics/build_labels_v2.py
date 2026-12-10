#!/usr/bin/env python3
"""Stage L1 of the ARPA-X labeling process (`ultra.phone-labels/v2`).

Converts `mfa_phones_<name>_v1.npz` (`ultra.mfa-phones/v1`) into structural ARPA-X composite labels
with hardened `uint32` ms/frame timestamps (no 65.5 s wraparound) and `uint16` canonical indices
(`65535` = pause sentinel), plus a fast reader (`PhoneLabelsV2`) and exact repeat-aware CTC
feasibility check (`T >= U + R`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter

import numpy as np

from phonetics.arpax import BLANK, EVENTS, composite_universe, syllabify
from phonetics.arpax import SCHEMA as LANG_SCHEMA

SCHEMA = "ultra.phone-labels/v2"
SRC_SCHEMA = "ultra.mfa-phones/v1"
PAUSE_CANON_SENTINEL = 65535
FRAME_MS, STEM_RIGHT_MS = 40, 25
FRAME_RULE = "frame = max(0, ceil((tau_ms * den / num - 25) / 40)), speed = num / den"


def evidence_frame(t_ms: np.ndarray, num: int, den: int) -> np.ndarray:
    x = np.asarray(t_ms, dtype=np.int64) * den - STEM_RIGHT_MS * num
    return np.maximum(0, -((-x) // (FRAME_MS * num)))


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ctc_min_frames(ids: list[int] | np.ndarray) -> int:
    """Exact repeat-aware minimum CTC frame count: U + count(adjacent equal tokens)."""
    arr = np.asarray(ids, dtype=np.int64)
    n = int(arr.size)
    if n <= 1:
        return n
    return n + int(np.sum(arr[1:] == arr[:-1]))


def ctc_feasible(ids: list[int] | np.ndarray, t_len: int) -> bool:
    """True iff a non-empty target sequence is CTC-feasible in `t_len` frames (`T >= U + R`)."""
    n = len(ids)
    return n > 0 and ctc_min_frames(ids) <= int(t_len)


def label_utterance(names: list[str], start: np.ndarray, end: np.ndarray, word: np.ndarray,
                    sp_ms: int, sil_ms: int):
    """One utterance's aligned phones -> [(token, canon index or -1, start, end, word, syl, src row)]."""
    out = []
    n = len(names)
    i = 0
    while i < n:
        j = i + 1
        if word[i] >= 0 and names[i] != "spn":
            while j < n and word[j] == word[i] and names[j] != "spn":
                j += 1
        if i > 0:
            gap = int(start[i]) - int(end[i - 1])
            if gap >= sp_ms:
                out.append(("SIL" if gap >= sil_ms else "SP", -1, int(end[i - 1]), int(start[i]), -1, -1, -1))
        if names[i] == "spn":
            out.append(("SPN", i, int(start[i]), int(end[i]), int(word[i]), 0, i))
        else:
            segs = syllabify(names[i:j])
            if [s.canon for s in segs] != names[i:j]:
                raise ValueError(f"structural labels changed the phones: {names[i:j]}")
            for k, s in enumerate(segs):
                r = i + k
                out.append((s.name, r, int(start[r]), int(end[r]), int(word[r]), s.syl, r))
        i = j
    return out


def build(phones_npz: str, out_dir: str, name: str = "train960", sp_ms: int = 80,
          sil_ms: int = 300) -> dict:
    with np.load(phones_npz, allow_pickle=False) as z:
        if str(z["schema"]) != SRC_SCHEMA:
            raise ValueError(f"{phones_npz}: schema {z['schema']} != {SRC_SCHEMA}")
        if str(z["frame_rule"]) != FRAME_RULE:
            raise ValueError("the source file uses a different frame rule; update evidence_frame")
        uids = z["uids"]
        off = z["phone_offsets"]
        inv = [str(x) for x in z["phone_inventory"]]
        pid = z["phone_id"]
        p_start, p_end = z["phone_start_ms"], z["phone_end_ms"]
        p_word = z["phone_word"]
        p_frame = z["phone_end_frame"]
        speeds = z["speeds"]
        ratios = z["speed_num_den"]

    universe = set(composite_universe())
    rows, tok_off = [], np.zeros(len(uids) + 1, np.int64)
    counts: Counter = Counter()
    feas = {float(s): {"utterances": 0, "infeasible": 0} for s in speeds}
    max_rate = 0.0
    for u in range(len(uids)):
        a, b = int(off[u]), int(off[u + 1])
        names = [inv[k] for k in pid[a:b]]
        toks = label_utterance(names, p_start[a:b], p_end[a:b], p_word[a:b], sp_ms, sil_ms)
        for t in toks:
            if t[0] not in universe:
                raise ValueError(f"{uids[u]!r}: {t[0]} is outside the composite universe")
            counts[t[0]] += 1
            rows.append((t[0], -1 if t[1] < 0 else int(pid[a + t[1]]), t[2], t[3], t[4], t[5],
                         -1 if t[6] < 0 else a + t[6]))
        tok_off[u + 1] = len(rows)
        if toks:
            ids = [t[0] for t in toks]
            need = len(ids) + sum(1 for x, y in zip(ids, ids[1:], strict=False) if x == y)
            for k, s in enumerate(speeds):
                num, den = int(ratios[k][0]), int(ratios[k][1])
                t_min = int(evidence_frame(np.array([toks[-1][3]]), num, den)[0]) + 1
                feas[float(s)]["utterances"] += 1
                feas[float(s)]["infeasible"] += int(need > t_min)
                if float(s) == 1.0:
                    max_rate = max(max_rate, need / max(1, t_min))

    inventory = sorted(counts)
    idx = {nm: i for i, nm in enumerate(inventory)}
    if len(inventory) >= 65535:
        raise ValueError("inventory exceeds uint16")
    n = len(rows)
    tok_id = np.fromiter((idx[r[0]] for r in rows), np.uint16, n)
    canon = np.fromiter((PAUSE_CANON_SENTINEL if r[1] < 0 else r[1] for r in rows), np.uint16, n)
    start = np.fromiter((r[2] for r in rows), np.uint32, n)
    end = np.fromiter((r[3] for r in rows), np.uint32, n)
    word = np.fromiter((r[4] for r in rows), np.int32, n)
    syl = np.fromiter((r[5] for r in rows), np.int16, n)
    end_frame = np.zeros((n, len(speeds)), np.uint32)
    src = np.fromiter((r[6] for r in rows), np.int64, n)
    has_src = src >= 0
    end_frame[has_src] = p_frame[src[has_src]].astype(np.uint32)
    for k in range(len(speeds)):
        num, den = int(ratios[k][0]), int(ratios[k][1])
        end_frame[~has_src, k] = evidence_frame(end[~has_src], num, den).astype(np.uint32)

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"phone_labels_{name}_v2.npz")
    tmp = path + ".tmp.npz"
    np.savez(
        tmp,
        schema=np.array(SCHEMA),
        lang_schema=np.array(LANG_SCHEMA),
        speeds=speeds,
        speed_num_den=ratios,
        frame_rule=np.array(FRAME_RULE),
        uids=uids,
        inventory=np.array(inventory),
        tok_offsets=tok_off,
        tok_id=tok_id,
        tok_canon=canon,
        tok_start_ms=start,
        tok_end_ms=end,
        tok_word=word,
        tok_syl=syl,
        tok_end_frame=end_frame,
        sp_ms=np.array(sp_ms),
        sil_ms=np.array(sil_ms),
        pause_canon_sentinel=np.array(PAUSE_CANON_SENTINEL, dtype=np.uint16),
    )
    os.replace(tmp, path)
    report = {
        "schema": SCHEMA,
        "lang_schema": LANG_SCHEMA,
        "source": {"file": os.path.basename(phones_npz), "sha256": sha256_file(phones_npz)},
        "file": {"name": os.path.basename(path), "sha256": sha256_file(path), "bytes": os.path.getsize(path)},
        "utterances": int(len(uids)),
        "tokens": int(n),
        "source_phones": int(len(pid)),
        "inventory_size": len(inventory),
        "events": {e: int(counts.get(e, 0)) for e in EVENTS},
        "pause_thresholds_ms": {"SP": sp_ms, "SIL": sil_ms},
        "ctc_feasibility_lower_bound": feas,
        "max_tokens_per_frame_speed_1.0": round(max_rate, 4),
        "rarest_tokens": sorted(counts.items(), key=lambda kv: kv[1])[:20],
    }
    with open(os.path.join(out_dir, f"phone_labels_{name}_v2.report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    return report


class PhoneLabelsV2:
    """Dynamic manifest-validated reader for `ultra.phone-labels/v2` NPZ files.

    Output token IDs are 1-based (`0` = `<blank>`, `i + 1` = `inventory[i]`) so callers never
    rely on a hardcoded phone table.
    """

    def __init__(self, path: str):
        with np.load(path, allow_pickle=False) as z:
            got_schema = str(z["schema"])
            if got_schema != SCHEMA:
                raise ValueError(f"{path}: schema {got_schema!r} != {SCHEMA!r}")
            self.lang_schema = str(z["lang_schema"])
            self.inventory: list[str] = [str(x) for x in z["inventory"]]
            if len(set(self.inventory)) != len(self.inventory):
                raise ValueError(f"{path}: duplicate symbols in inventory")
            uids = z["uids"]
            self.tok_offsets: np.ndarray = np.asarray(z["tok_offsets"], dtype=np.int64)
            self.tok_id: np.ndarray = np.asarray(z["tok_id"], dtype=np.int64)
        self.vocab: list[str] = [BLANK] + self.inventory
        self.vocab_size: int = len(self.vocab)
        self.index: dict[str, int] = {
            (u.decode("utf-8") if isinstance(u, (bytes, np.bytes_)) else str(u)): i
            for i, u in enumerate(uids)
        }
        if len(self.index) != len(uids):
            raise ValueError(f"{path}: duplicate utterance ids")
        self.path = path
        self.sha256 = sha256_file(path)

    def __len__(self) -> int:
        return len(self.index)

    def get_ids(self, uid: str) -> np.ndarray | None:
        """Return 1-based ARPA-X composite IDs (blank = 0) for `uid`, or None if missing."""
        idx = self.index.get(uid)
        if idx is None:
            return None
        a, b = int(self.tok_offsets[idx]), int(self.tok_offsets[idx + 1])
        return self.tok_id[a:b] + 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--phones", required=True, help="mfa_phones_<name>_v1.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="train960")
    ap.add_argument("--sp-ms", type=int, default=80, help="shortest gap labelled SP (2 encoder frames)")
    ap.add_argument("--sil-ms", type=int, default=300, help="shortest gap labelled SIL")
    a = ap.parse_args()
    rep = build(a.phones, a.out, a.name, a.sp_ms, a.sil_ms)
    print(json.dumps({k: v for k, v in rep.items() if k != "rarest_tokens"}, indent=1))


if __name__ == "__main__":
    main()
