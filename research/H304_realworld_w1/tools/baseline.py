"""H304 W1: decode a real-world half with a released isosyll and score it (dev halves only).

Decoding is ``tools.qualify.decode`` (the shipped binary, the same path that judges candidates). Each
mode is scored twice by ``ultra-score``:
- ``whisper``: reference ``ref_whisper`` and hypothesis through whisper_normalizer's
  EnglishTextNormalizer (the Open ASR Leaderboard normaliser; fillers dropped, numbers/spelling
  unified). Primary: comparable with published leaderboard numbers.
  Utterances whose normalised reference is empty are excluded from it (leaderboard rule) and reported
  as ``<mode>_empty_ref`` (how often the system emits words on a pure filler/backchannel).
- ``v1``: raw reference and hypothesis (``ultra-en-wer-norm/v1`` inside ultra-score).
Comparison rows are final (system a) vs live (system b) on the same utterances.

usage: python baseline.py --set ami=DIR --set voxpopuli=DIR --isosyll BIN --model DIR
           --ultra-score BIN --out OUT_DIR --hyps HYP_DIR [--jobs N]
Refuses a directory named ``test`` (sealed halves are read once, by the registered confirm step).
"""

import argparse
import json
import sys
from pathlib import Path

from whisper_normalizer.english import EnglishTextNormalizer

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python" / "ultra"))
from tools.qualify import decode, load_set, score, sha256_file, summarise, write_jsonl  # noqa: E402

NORM = EnglishTextNormalizer()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--isosyll", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--ultra-score", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="summary json/md (in the repo)")
    ap.add_argument("--hyps", type=Path, required=True, help="per-utterance hypotheses (data drive)")
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--tag", default="v600", help="output name: baseline_<tag>.json/.md")
    ap.add_argument("--reuse-hyps", action="store_true",
                    help="re-score saved <set>.<mode>.v1.jsonl hypotheses against the current refs (no decode)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    a.hyps.mkdir(parents=True, exist_ok=True)
    summary = {"isosyll_sha256": sha256_file(a.isosyll), "model_manifest_sha256": sha256_file(a.model / "MANIFEST"),
               "normalisers": {"whisper": "whisper_normalizer EnglishTextNormalizer", "v1": "ultra-en-wer-norm/v1"},
               "sets": {}}
    for spec in a.set:
        name, d = spec.split("=", 1)
        root = Path(d)
        if root.name == "test":
            raise SystemExit(f"refusing sealed half {root}")
        rows = load_set(root)
        for r in rows:  # bootstrap clusters: AMI speaker; VoxPopuli has no speaker ids, so its session
            if r["speaker"] == "unknown":
                r["speaker"] = r["session"]
        refs = {r["uid"]: r for r in rows}
        audio_s = sum(r["samples"] for r in rows) / 16000
        res = {"refs_sha256": sha256_file(root / "refs.jsonl"), "utterances": len(rows), "audio_hours": audio_s / 3600}
        files = {}
        for mode in ("final", "live"):
            v1 = a.hyps / f"{name}.{mode}.v1.jsonl"
            if a.reuse_hyps:
                saved = {r["id"]: r for r in map(json.loads, v1.read_text().splitlines())}
                scored = [dict(saved[r["uid"]], ref=r["ref"], speaker=str(r["speaker"])) for r in rows]
                res[f"{mode}_cpu_s_per_audio_s"] = float("nan")
            else:
                scored, cpu = decode(a.isosyll, a.model, mode, rows, a.jobs)
                res[f"{mode}_cpu_s_per_audio_s"] = cpu / audio_s
            wh = a.hyps / f"{name}.{mode}.whisper.jsonl"
            write_jsonl(v1, scored)
            normed = [dict(r, ref=refs[r["id"]]["ref_whisper"], hyp=NORM(r["hyp"])) for r in scored]
            # Leaderboard rule: utterances whose normalised reference is empty (pure fillers such as
            # "Hmm.") have no WER; they are scored separately as phantom output (words emitted on them).
            empty = [r for r in normed if not r["ref"].strip()]
            write_jsonl(wh, [r for r in normed if r["ref"].strip()])
            res[f"{mode}_empty_ref"] = {
                "utterances": len(empty),
                "with_output": sum(1 for r in empty if r["hyp"].split()),
                "words": sum(len(r["hyp"].split()) for r in empty)}
            files[mode] = (v1, wh)
        for k, idx in (("v1", 0), ("whisper", 1)):
            rep = score(a.ultra_score, files["final"][idx], files["live"][idx])
            res[k] = summarise(rep)
            (a.hyps / f"{name}.{k}.score.json").write_text(json.dumps(rep, indent=1))
        summary["sets"][name] = res
        print(name, json.dumps(res), flush=True)
    (a.out / f"baseline_{a.tag}.json").write_text(json.dumps(summary, indent=1) + "\n")
    lines = ["| set | utts | hours | final WER (whisper norm) | live WER (whisper norm) | final (v1) | live (v1) | final CPU s/s | live CPU s/s |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    lines_e = []
    for name, r in summary["sets"].items():
        lines.append(f"| {name} dev | {r['utterances']} | {r['audio_hours']:.2f} | {100 * r['whisper']['a_pooled']:.2f}% "
                     f"| {100 * r['whisper']['b_pooled']:.2f}% | {100 * r['v1']['a_pooled']:.2f}% | {100 * r['v1']['b_pooled']:.2f}% "
                     f"| {r['final_cpu_s_per_audio_s']:.4f} | {r['live_cpu_s_per_audio_s']:.4f} |")
        for mode in ("final", "live"):
            e = r[f"{mode}_empty_ref"]
            if e["utterances"]:
                lines_e.append(f"- {name} {mode}: words emitted on {e['with_output']} of {e['utterances']} filler-only utterances "
                               f"({e['words']} words)")
    (a.out / f"baseline_{a.tag}.md").write_text("\n".join(lines) + "\n\nPooled WER. CPU is total decode CPU over audio seconds "
                                             "(niced, shared host; not an energy measurement).\n\n"
                                             + "Phantom output on filler-only utterances (excluded from WER):\n" + "\n".join(lines_e) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
