"""W3 training splits from the public AMI-IHM and VoxPopuli-EN *train* splits (H306).

Writes LibriSpeech-schema parquet shards (id, text, audio = {bytes: 16 kHz PCM16 WAV}, as train.data reads it, plus speaker, session,
seconds) that train.data.ParquetBatches reads through --extra-splits, one directory per corpus:

    OUT/ami_ihm/part-NNNNN.parquet      OUT/voxpopuli_en/part-NNNNN.parquet      OUT/manifest.json

Leakage guards (fail closed):
- only files named train-*.parquet are read; any other split name aborts;
- every row whose speaker, or AMI meeting / VoxPopuli session, appears in a held-out set is dropped: the
  realworld_dev selection sets and both O15 halves (sealed test halves via refs.notext.jsonl, which holds
  ids only; a missing list aborts);
- on a host without the lists, --heldout-ids takes an ids-only export (--export-heldout) holding each
  list's sha256 and its (subset, speaker, session) triples;
- a shard where more than 1% of clips are all-zero PCM aborts the build (an unscaled float->int16
  conversion silences everything);
- the manifest records the excluded counts, the sha256 of each held-out id list, and of every shard.

Text: folded to the LibriSpeech form the tokenizer trains on (upper case, apostrophes kept, hyphens and
sentence punctuation [.,?!;:] to spaces, the period after a spelled letter removed).
Stereo clips are downmixed to mono and counted. Rows with digits or other symbols left after folding, empty text, or audio outside [0.3, 20] s are dropped
and counted. VoxPopuli uses normalized_text (numbers spelled out, sentence punctuation stripped); AMI text is already spelled.

usage: python prepare_w3.py SRC_DIR OUT_DIR [ami_ihm|voxpopuli_en ...] [--workers N]   (SRC_DIR holds ami_ihm_train/ihm and voxpopuli_en_train/en)
"""

import argparse
import glob
import hashlib
import io
import json
import os
import re
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

D = "/mnt/xbabe3-external/jsr"
HELD_OUT = [f"{D}/realworld_dev/ami", f"{D}/realworld_dev/voxpopuli", f"{D}/realworld/ami/dev",
            f"{D}/realworld/ami/test", f"{D}/realworld/voxpopuli/dev", f"{D}/realworld/voxpopuli/test"]
ROWS_PER_SHARD = 4000
ROWS_PER_GROUP = 128
MAX_SILENT = 0.01  # an H306 build once wrote 3,980/4,000 all-zero clips; real corpora have almost none
OK_TEXT = re.compile(r"^[A-Z']+( [A-Z']+)*$")


def fold(text: str) -> str:
    t = (text or "").upper().replace("-", " ")
    t = re.sub(r"\b([A-Z])\.", r"\1", t)  # spelled letters: AMI writes X. M. L., LibriSpeech writes X M L
    t = re.sub(r"[.,?!;:]", " ", t)  # strip sentence punctuation (VoxPopuli normalized_text keeps . ? ; !)
    return re.sub(r"\s+", " ", t).strip()


def held_out() -> tuple[set, set, dict]:
    """(subset, speaker) and (subset, session) pairs of every held-out set, read from the id lists on the
    data host. Also returns the ids-only export that --heldout-ids takes on a host without those lists."""
    spk, sess, export = set(), set(), {}
    for d in HELD_OUT:
        # sealed halves keep ids only (refs.notext.jsonl); opened halves and the dev sets keep refs.jsonl
        p = next((f"{d}/{n}" for n in ("refs.notext.jsonl", "refs.jsonl") if os.path.isfile(f"{d}/{n}")), None)
        if p is None:
            raise SystemExit(f"held-out set {d} has no id list; refusing to build without it")
        raw = open(p, "rb").read()
        rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
        export[p] = dict(sha256=hashlib.sha256(raw).hexdigest(),
                         pairs=sorted({(r["subset"], str(r["speaker"]), str(r.get("session", ""))) for r in rows}))
    for v in export.values():
        for subset, speaker, session in v["pairs"]:
            spk.add((subset, speaker))
            sess.add((subset, session))
    return spk, sess, export


def held_out_from(path: str) -> tuple[set, set, dict]:
    """The same pairs from an ids-only export (no transcript text), for building on another host."""
    export = json.load(open(path))
    if len(export) != len(HELD_OUT):
        raise SystemExit(f"{path} has {len(export)} held-out lists, expected {len(HELD_OUT)}; refusing")
    spk = {(a, b) for v in export.values() for a, b, _ in v["pairs"]}
    sess = {(a, c) for v in export.values() for a, _, c in v["pairs"]}
    return spk, sess, export


def wav_bytes(a) -> tuple[bytes, float, bool]:
    if a.get("bytes"):
        x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=False)
    else:
        x, sr = np.asarray(a["array"], dtype="float32"), a["sampling_rate"]
    if sr != 16000:
        raise SystemExit(f"expected 16 kHz, got {sr}")
    if x.dtype != np.float32 or (x.size and float(np.abs(x).max()) > 1.0 + 1e-6):
        raise SystemExit("audio did not decode to float in [-1, 1]; refusing (an unscaled int cast is all zeros)")
    downmixed = x.ndim == 2
    if downmixed:  # a few AMI headset clips are stored as 2 channels
        x = x.mean(axis=1)
    b = io.BytesIO()
    sf.write(b, np.clip(x, -1.0, 1.0), 16000, subtype="PCM_16", format="WAV")
    return b.getvalue(), len(x) / 16000.0, downmixed


def _silent(wav: bytes) -> bool:
    x, _ = sf.read(io.BytesIO(wav), dtype="int16")
    return not x.size or int(np.abs(x).max()) == 0


def ami_row(r):
    return (re.sub(r"[^A-Za-z0-9_.-]", "_", r["audio_id"]), str(r["speaker_id"]), r["meeting_id"],
            r["text"], r["audio"])


def vox_row(r):
    aid = r["audio_id"]
    return (re.sub(r"[^A-Za-z0-9_.-]", "_", aid), str(r["speaker_id"]), aid.split("-en_")[0],
            r["normalized_text"], r["audio"])


def write_shard(rows: list, path: str) -> dict:
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=ROWS_PER_GROUP)
    return dict(path=os.path.basename(path), rows=len(rows), sha256=hashlib.sha256(open(path, "rb").read()).hexdigest())


def build_file(job):
    """One source shard -> part-<src index>-<k>.parquet; deterministic for a given input."""
    idx, f, cols, subset, rowfn, outdir, spk, sess = job
    if not os.path.basename(f).startswith("train-"):
        raise SystemExit(f"refusing non-train shard {f}")
    c, secs, speakers, rows, shards = Counter(), 0.0, set(), [], []
    pf = pq.ParquetFile(f)
    for batch in pf.iter_batches(batch_size=256, columns=cols):
        for vals in zip(*(batch.column(k).to_pylist() for k in cols)):
            uid, speaker, session, text, a = rowfn(dict(zip(cols, vals)))
            c["seen"] += 1
            if (subset, speaker) in spk:
                c["drop_heldout_speaker"] += 1
                continue
            if (subset, session) in sess:
                c["drop_heldout_session"] += 1
                continue
            text = fold(text)
            if not text:
                c["drop_empty_text"] += 1
                continue
            if not OK_TEXT.match(text):
                c["drop_symbols"] += 1
                continue
            audio, dur, downmixed = wav_bytes(a)
            c["downmixed_stereo"] += downmixed
            c["silent"] += _silent(audio)
            if not 0.3 <= dur <= 20.0:
                c["drop_duration"] += 1
                continue
            rows.append(dict(id=uid, text=text, audio={"bytes": audio}, speaker=speaker, session=session, seconds=dur))
            c["kept"] += 1
            secs += dur
            speakers.add(speaker)
            if len(rows) >= ROWS_PER_SHARD:
                shards.append(write_shard(rows, os.path.join(outdir, f"part-{idx:05d}-{len(shards):03d}.parquet")))
                rows = []
    if rows:
        shards.append(write_shard(rows, os.path.join(outdir, f"part-{idx:05d}-{len(shards):03d}.parquet")))
    print(f"{os.path.basename(outdir)} {os.path.basename(f)} {dict(c)} {secs / 3600:.2f} h", flush=True)
    if c["silent"] > MAX_SILENT * max(c["seen"], 1):
        raise SystemExit(f"{f}: {c['silent']} of {c['seen']} clips are all-zero PCM; refusing (broken conversion?)")
    return c, secs, speakers, shards


def build(name, files, cols, subset, rowfn, out, spk, sess, workers):
    outdir = os.path.join(out, name)
    os.makedirs(outdir, exist_ok=True)
    jobs = [(i, f, cols, subset, rowfn, outdir, spk, sess) for i, f in enumerate(files)]
    c, secs, speakers, shards = Counter(), 0.0, set(), []
    with Pool(workers) as pool:
        for fc, fs, fsp, fsh in pool.imap(build_file, jobs):
            c.update(fc)
            secs += fs
            speakers |= fsp
            shards += fsh
    return dict(counts=dict(c), hours=round(secs / 3600, 3), speakers=len(speakers), shards=shards)


def main(src: str, out: str, names: list[str], workers: int, ids: str | None, export: str | None) -> None:
    spk, sess, held = held_out_from(ids) if ids else held_out()
    if export:
        with open(export, "w") as fh:
            json.dump(held, fh)
        print(f"wrote ids-only held-out export {export}")
        return
    man = dict(schema="isosyll.w3-train/v1", held_out_sha256={p: v["sha256"] for p, v in held.items()},
               held_out_pairs=sum(len(v["pairs"]) for v in held.values()), splits={})
    jobs = [("ami_ihm", sorted(glob.glob(f"{src}/ami_ihm_train/ihm/*.parquet")),
             ["audio_id", "meeting_id", "speaker_id", "text", "audio"], "ami", ami_row),
            ("voxpopuli_en", sorted(glob.glob(f"{src}/voxpopuli_en_train/en/*.parquet")),
             ["audio_id", "speaker_id", "normalized_text", "audio"], "voxpopuli", vox_row)]
    for name, files, cols, subset, fn in jobs:
        if names and name not in names:
            continue
        if not files:
            raise SystemExit(f"no train shards for {name} under {src}")
        man["splits"][name] = build(name, files, cols, subset, fn, out, spk, sess, workers)
        with open(os.path.join(out, f"manifest.{name}.json"), "w") as fh:
            json.dump(dict(man, splits={name: man["splits"][name]}), fh, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("names", nargs="*", help="ami_ihm and/or voxpopuli_en (default: both)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--heldout-ids", help="ids-only held-out export (from --export-heldout) for a host without the lists")
    ap.add_argument("--export-heldout", metavar="FILE", help="write the ids-only held-out export and exit")
    a = ap.parse_args()
    main(a.src, a.out, a.names, a.workers, a.heldout_ids, a.export_heldout)
