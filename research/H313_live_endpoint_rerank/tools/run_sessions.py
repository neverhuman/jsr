"""H313 (copied from H309 with an `--extra` flag pass-through): decode a DEV set session by session.

    python3 run_sessions.py --isosyll BIN --model DIR --mode live|final --set ami|voxpopuli|librispeech \
        --refs DIR/refs.jsonl --wav-dir DIR/wav --out OUT.jsonl [--session-bias] [--jobs N] [--extra="FLAGS"]

Sessions and order follow H309 PREREG.md section 3. Default decoding is per-file independent (H309: 0 diffs). Writes one JSON line per utterance in ultra-score's input form
(id, speaker, dataset, ref, hyp, duration_s). For realworld sets the reference is `ref_whisper`, and the hypothesis
is normalised with the pinned whisper_normalizer (EnglishTextNormalizer), as in H306.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def session_key(row: dict, kind: str) -> tuple[str, tuple]:
    """(session id, sort key) per PREREG section 3."""
    uid = row["uid"]
    if kind == "ami":
        parts = uid.split("_")  # AMI_<meeting>_H00_<speaker>_<start>_<end>
        return row["session"], (int(parts[-2]), uid)
    if kind == "voxpopuli":
        return row["session"], (uid,)
    spk, chap, idx = uid.split("-")  # LibriSpeech <speaker>-<chapter>-<index>
    return f"{spk}-{chap}", (int(idx), uid)


def group_sessions(rows: list[dict], kind: str) -> dict[str, list[dict]]:
    sessions: dict[str, list[tuple]] = {}
    for r in rows:
        sid, key = session_key(r, kind)
        sessions.setdefault(sid, []).append((key, r))
    return {sid: [r for _, r in sorted(items, key=lambda x: x[0])] for sid, items in sessions.items()}


def decode_session(isosyll: str, model: str, mode: str, wavs: list[str], session_bias: bool, extra: list[str]) -> dict[str, str]:
    cmd = [isosyll, "transcribe", "--json", "--mode", mode, "--model", model]
    if session_bias:
        cmd.append("--session-bias")
    cmd += extra
    p = subprocess.run(cmd + wavs, capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"isosyll exited {p.returncode}: {p.stderr.strip()[-400:]}")
    out = {}
    for line in p.stdout.splitlines():
        if line.startswith("{"):
            o = json.loads(line)
            out[o["file"]] = o.get("text", "")
    missing = [w for w in wavs if w not in out]
    if missing:
        raise SystemExit(f"isosyll returned no text for {len(missing)} files, e.g. {missing[0]}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--isosyll", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", required=True, choices=("live", "final"))
    ap.add_argument("--set", dest="kind", required=True, choices=("ami", "voxpopuli", "librispeech"))
    ap.add_argument("--refs", type=Path, required=True)
    ap.add_argument("--wav-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--session-bias", action="store_true")
    ap.add_argument("--extra", default="", help="extra isosyll transcribe flags as one string, e.g. --extra='--live-rerank FIT'")
    ap.add_argument("--jobs", type=int, default=32)
    a = ap.parse_args(argv)

    rows = [json.loads(line) for line in a.refs.read_text().splitlines() if line.strip()]
    sessions = group_sessions(rows, a.kind)
    wav = {r["uid"]: str(a.wav_dir / f"{r['uid']}.wav") for r in rows}
    # Longest sessions first so the pool drains evenly.
    order = sorted(sessions, key=lambda s: -len(sessions[s]))
    hyp: dict[str, str] = {}
    with ThreadPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(decode_session, a.isosyll, a.model, a.mode, [wav[r["uid"]] for r in sessions[s]],
                          a.session_bias, shlex.split(a.extra)) for s in order]
        for f in futs:
            hyp.update(f.result())

    realworld = a.kind != "librispeech"
    norm = None
    if realworld:
        from whisper_normalizer.english import EnglishTextNormalizer  # pinned 1.0.1, as in H306
        norm = EnglishTextNormalizer()
    with a.out.open("w") as f:
        for r in rows:
            # H304 leaderboard rule: an utterance whose normalised reference is empty (pure filler) is decoded
            # (it is part of the session the model hears) but not scored.
            if realworld and not r["ref_whisper"].strip():
                continue
            text = hyp[wav[r["uid"]]].strip()
            f.write(json.dumps({
                "id": r["uid"], "speaker": str(r["speaker"]),
                "dataset": r.get("subset", a.kind),
                "ref": r["ref_whisper"] if realworld else r["ref"],
                "hyp": norm(text) if norm else text,
                "duration_s": r["samples"] / 16000,
            }) + "\n")
    lens = sorted(len(v) for v in sessions.values())
    print(json.dumps({"rows": len(rows), "sessions": len(sessions), "median_session_utts": lens[len(lens) // 2],
                      "session_bias": a.session_bias, "mode": a.mode, "set": a.kind}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
