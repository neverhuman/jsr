"""Build the H304 selection sets from the public, unsealed dev splits (owner-delegated ruling, 2026-12-11).

- AMI IHM validation (edinburghcstr/ami, CC BY 4.0): 18 meetings, 21 speakers, no meeting shared with the
  O15-sealed AMI test. Cluster = speaker.
- VoxPopuli EN validation (facebook/voxpopuli, CC0): no utterance shared with the O15-sealed VoxPopuli test.
  Cluster = speaker; ``accent`` is kept for slicing.

Writes OUT/<set>/refs.jsonl (uid, speaker, subset, session, accent, ref, ref_whisper, samples) and
OUT/<set>/wav/<uid>.wav (16-bit PCM, 16 kHz mono), the layout tools.qualify and baseline.py read.

usage: python prepare_dev.py SRC_DIR OUT_DIR   (SRC_DIR holds ami_ihm_validation/ and voxpopuli_en_validation/)
"""

import glob
import io
import json
import os
import re
import sys

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from whisper_normalizer.english import EnglishTextNormalizer

NORM = EnglishTextNormalizer()


def audio16(a):
    if a.get("bytes"):
        x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=False)
    else:
        x, sr = np.asarray(a["array"], dtype="float32"), a["sampling_rate"]
    assert sr == 16000 and x.ndim == 1
    return x


def write(out, name, rows):
    d = os.path.join(out, name, "wav")
    os.makedirs(d, exist_ok=True)
    meta = []
    for uid, x, r in rows:
        sf.write(os.path.join(d, uid + ".wav"), np.clip(x, -1.0, 1.0), 16000, subtype="PCM_16")
        meta.append(dict(r, uid=uid, ref_whisper=NORM(r["ref"]), samples=len(x)))
    meta.sort(key=lambda r: r["uid"])
    with open(os.path.join(out, name, "refs.jsonl"), "w") as w:
        for r in meta:
            w.write(json.dumps(r) + "\n")
    print(f"{name}: {len(meta)} utts {sum(r['samples'] for r in meta) / 16000 / 3600:.2f} h "
          f"speakers={len({r['speaker'] for r in meta})}")


def main(src, out):
    rows = []
    for f in sorted(glob.glob(os.path.join(src, "ami_ihm_validation", "ihm", "*.parquet"))):
        t = pq.read_table(f, columns=["audio_id", "meeting_id", "speaker_id", "text", "audio"])
        for aid, mid, spk, text, a in zip(*(t.column(c).to_pylist() for c in t.column_names)):
            rows.append((re.sub(r"[^A-Za-z0-9_.-]", "_", aid), audio16(a),
                         {"speaker": spk, "subset": "ami", "session": mid, "accent": "", "ref": text}))
    write(out, "ami", rows)
    rows = []
    for f in sorted(glob.glob(os.path.join(src, "voxpopuli_en_validation", "en", "*.parquet"))):
        t = pq.read_table(f, columns=["audio_id", "speaker_id", "accent", "raw_text", "normalized_text", "audio"])
        for aid, spk, acc, raw, norm, a in zip(*(t.column(c).to_pylist() for c in t.column_names)):
            text = raw if (raw or "").strip() else norm  # 58 gold rows have an empty raw_text
            rows.append((re.sub(r"[^A-Za-z0-9_.-]", "_", aid), audio16(a),
                         {"speaker": str(spk), "subset": "voxpopuli", "session": aid.split("-en_")[0],
                          "accent": acc or "", "ref": text}))
    write(out, "voxpopuli", rows)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
