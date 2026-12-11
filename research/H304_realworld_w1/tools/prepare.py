"""Extract the Open ASR Leaderboard AMI and VoxPopuli test sets into a session-disjoint dev/test split.

Output per set and half: OUT/<set>/<half>/refs.jsonl (uid, speaker, subset, ref, samples, session,
ref_whisper) and OUT/<set>/<half>/wav/<uid>.wav, the layout ultra-score and tools.qualify read.

Split unit (speaker-disjoint where the corpus allows it):
- AMI: the meeting series (ES2004, IS1009, TS3003, EN2002; the same four people attend a-d).
  sha256("H304:" + series) decides the half; the rule is fixed in PREREG.md.
- VoxPopuli: the plenary session (date + session number). MEPs can speak in several sessions, so
  this split is session-disjoint, not speaker-disjoint.

usage: python prepare.py SRC_DIR OUT_DIR
"""

import glob
import hashlib
import json
import os
import re
import sys

import io

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from whisper_normalizer.english import EnglishTextNormalizer

NORM = EnglishTextNormalizer()


def ami_key(uid):
    # AMI_IS1009b_H03_FIO089_0023485_0026102
    m = re.match(r"AMI_([A-Z]{2}\d{4})([a-d])_H\d+_([A-Z]{3}\d{3,4}[A-Z]*)_", uid)
    return m.group(1), m.group(1) + m.group(2), m.group(3)


def vox_key(uid):
    # 20180613-0900-PLENARY-24-en_20180613-21:40:52_2
    session = uid.split("-en_")[0]
    return session, session, "unknown"


def half(unit):
    return "dev" if hashlib.sha256(("H304:" + unit).encode()).digest()[0] % 2 == 0 else "test"


def main(src, out):
    for name, key in (("ami", ami_key), ("voxpopuli", vox_key)):
        rows = {"dev": [], "test": []}
        for f in sorted(glob.glob(os.path.join(src, name, "*.parquet"))):
            t = pq.read_table(f, columns=["id", "text", "audio"])
            for uid, text, audio in zip(*(t.column(c).to_pylist() for c in ("id", "text", "audio"))):
                unit, session, speaker = key(uid)
                h = half(unit)
                d = os.path.join(out, name, h, "wav")
                os.makedirs(d, exist_ok=True)
                safe = re.sub(r"[^A-Za-z0-9_.-]", "_", uid)
                # Sources are 32-bit float WAV; written as 16-bit PCM mono 16 kHz (the DEV-set format).
                data, rate = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=False)
                assert rate == 16000 and data.ndim == 1, uid
                sf.write(os.path.join(d, safe + ".wav"), np.clip(data, -1.0, 1.0), 16000, subtype="PCM_16")
                samples = len(data)
                rows[h].append({"uid": safe, "speaker": speaker, "subset": name, "session": session,
                                "split_unit": unit, "ref": text, "ref_whisper": NORM(text), "samples": samples})
        for h, rs in rows.items():
            rs.sort(key=lambda r: r["uid"])
            with open(os.path.join(out, name, h, "refs.jsonl"), "w") as w:
                for r in rs:
                    w.write(json.dumps(r) + "\n")
            units = sorted({r["split_unit"] for r in rs})
            hours = sum(r["samples"] for r in rs) / 16000 / 3600
            print(f"{name} {h}: {len(rs)} utts {hours:.2f} h units={len(units)} {units[:6]}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
