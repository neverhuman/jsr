"""Qualify a model candidate through the shipped decoder: the one verdict every candidate gets.

    python -m tools.qualify --mode final --export EXPORT_DIR --out research/H<N>/qualify/<name> [options]
    python -m tools.qualify --mode live --bundle BUNDLE_DIR --out ...

Why this exists: in the H303 cycle the 730-utterance panel was used to pick the best of ~15 exports and
showed 4.14% vs 4.24%; through the shipped decoder on full DEV the same model scored 4.31% vs 4.32% and
was significantly worse on the registered S half. Bare-decoder (Python) scores were also read as wins
that the shipped reranker then erased. This tool decides on the shipped `isosyll transcribe` path only:

1. build a self-contained candidate bundle from an export (``ultra-engine-prepare --int8-pack-fp32-kinds``)
   on a copy of the released bundle: only the candidate's mode directory changes (``final/`` for final,
   the bundle root for live) and MANIFEST is rewritten after unlinking it, never through a hardlink;
2. decode each DEV set (S half = selection, C half = description) with the released binary, candidate
   and baseline alike, caching the baseline by (binary, MANIFEST, mode, set) hashes;
3. score with ``ultra-score`` (paired, 10,000 speaker-cluster replicates, seed 20261122, one-sided 95%);
4. verdict, on the macro delta (candidate - baseline):
   - ``win``: S-half upper < 0 and full-DEV upper < 0;
   - ``regression``: S-half lower > 0 or full-DEV lower > 0;
   - ``no-win`` otherwise.
   CPU seconds per audio second (sum of the decode processes' user+sys) is reported as a proxy only;
   energy claims need the R-protocol and the Mac campaign. When the baseline decode comes from the
   cache its CPU was measured at another time and load, so that ratio is marked not comparable
   (a cached 32-job baseline against a fresh 64-job candidate once read 1.757x for a 1.03x model).
5. optional ``--pin-core N``: a cost screen on one pinned core. The first ``--pin-utts`` S-half
   utterances (by uid) are decoded by baseline and candidate in ABBA order, ``--pin-rounds`` times
   each, one process per run, CPU from that process's rusage; the median per-pair ratio is reported.
   It is a screen before an energy campaign, not an energy claim.

Writes only ``qualify.json`` and ``qualify.md`` to ``--out`` (bundles and decodes stay under ``--cache``). The panel is not an input: it is a smoke test,
never selection evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SEED = 20261122
MODEL_FILES = ("arch.json", "weights.int8.safetensors", "mel_fbank.f32", "bpe.model", "tokens.txt")
VERDICTS = ("win", "no-win", "regression")


class QualifyError(RuntimeError):
    """A refusal with the reason and the repair."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verdict(s_half: dict, full: dict) -> str:
    """Registered rule on the macro deltas (``lower``/``upper`` from ``ultra-score``'s comparison)."""
    if s_half["upper"] < 0 and full["upper"] < 0:
        return "win"
    if s_half["lower"] > 0 or full["lower"] > 0:
        return "regression"
    return "no-win"


def mode_dir(bundle: Path, mode: str) -> Path:
    if mode == "final":
        return bundle / "final"
    if mode == "live":
        return bundle
    raise QualifyError(f"--mode must be final or live (got {mode!r})")


def write_manifest(bundle: Path, baseline_manifest: Path, mode: str) -> Path:
    """Rewrite ``bundle/MANIFEST`` with fresh sha256 sums.

    Keeps the baseline's path list and order, adds files new to the candidate's mode directory, and
    unlinks the old MANIFEST first so a hardlinked copy of the release's MANIFEST is never written
    through (that corrupted the shipped bundle twice in H303)."""
    paths = [line.split(None, 1)[1].strip() for line in baseline_manifest.read_text().splitlines() if line.strip()]
    prefix = "" if mode == "live" else "final/"
    for f in sorted(mode_dir(bundle, mode).iterdir()):
        rel = prefix + f.name
        if f.is_file() and rel != "MANIFEST" and rel not in paths:
            paths.append(rel)
    missing = [p for p in paths if not (bundle / p).is_file()]
    if missing:
        raise QualifyError(f"candidate bundle lacks {missing}; repair: export all of {MODEL_FILES}")
    out = bundle / "MANIFEST"
    if out.exists() or out.is_symlink():
        out.unlink()
    out.write_text("".join(f"{sha256_file(bundle / p)}  {p}\n" for p in paths))
    return out


def _link_or_copy(src: str, dst: str) -> None:
    try:
        os.link(src, dst)
    except OSError:  # another filesystem
        shutil.copy2(src, dst)


def assemble_bundle(export: Path, baseline: Path, mode: str, work: Path, prepare: Path) -> Path:
    """Candidate bundle = released bundle with the candidate's prepared weights in its mode directory."""
    if not (export / "arch.json").is_file():
        raise QualifyError(f"{export} has no arch.json; repair: point --export at an exported model dir")
    prepared = work / "prepared"
    shutil.rmtree(prepared, ignore_errors=True)
    subprocess.run([str(prepare), "--weights", str(export), "--out", str(prepared), "--int8-pack-fp32-kinds"],
                   check=True, stdout=subprocess.DEVNULL)
    bundle = work / "bundle"
    shutil.rmtree(bundle, ignore_errors=True)
    # Hardlink the unchanged release files (they are only read); MANIFEST and the mode dir are replaced.
    shutil.copytree(baseline, bundle, copy_function=_link_or_copy)
    target = mode_dir(bundle, mode)
    for name in MODEL_FILES:
        (target / name).unlink(missing_ok=True)
    for f in prepared.iterdir():
        dst = target / f.name
        dst.unlink(missing_ok=True)
        shutil.copy2(f, dst)
    write_manifest(bundle, baseline / "MANIFEST", mode)
    return bundle


def load_set(root: Path) -> list[dict]:
    """A DEV set directory: ``refs.jsonl`` (uid, speaker, subset, ref, samples) and ``wav/<uid>.wav``."""
    refs = root / "refs.jsonl"
    if not refs.is_file():
        raise QualifyError(f"{root} has no refs.jsonl; repair: pass --set NAME=DIR with refs.jsonl and wav/")
    rows = [json.loads(line) for line in refs.read_text().splitlines() if line.strip()]
    for r in rows:
        r["wav"] = str(root / "wav" / f"{r['uid']}.wav")
    return rows


def decode(isosyll: Path, bundle: Path, mode: str, rows: list[dict], jobs: int) -> tuple[list[dict], float]:
    """Decode with the shipped binary; returns score-input rows and total decode CPU seconds."""
    order = sorted(range(len(rows)), key=lambda i: -os.path.getsize(rows[i]["wav"]))
    shards = [order[k::jobs] for k in range(jobs)]

    def run(idx: list[int]) -> dict:
        if not idx:
            return {}
        p = subprocess.run(["nice", "-n", "10", str(isosyll), "transcribe", "--json", "--mode", mode,
                            "--model", str(bundle), *[rows[i]["wav"] for i in idx]],
                           capture_output=True, text=True)
        if p.returncode:
            raise QualifyError(f"isosyll exited {p.returncode}: {p.stderr.strip()[-400:]}")
        res = {json.loads(line)["file"]: json.loads(line) for line in p.stdout.splitlines()}
        return {i: res[rows[i]["wav"]] for i in idx}

    hyp: dict[int, dict] = {}
    # subprocess reaps each decode with waitpid, so their CPU lands in this process's children times.
    before = os.times()
    with ThreadPoolExecutor(jobs) as ex:
        for part in ex.map(run, shards):
            hyp.update(part)
    after = os.times()
    cpu_total = (after.children_user - before.children_user) + (after.children_system - before.children_system)
    scored = [dict(id=r["uid"], speaker=str(r["speaker"]), dataset=r["subset"], ref=r["ref"],
                   duration_s=r["samples"] / 16000, hyp=hyp[i]["text"].strip()) for i, r in enumerate(rows)]
    return scored, cpu_total


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def score(ultra_score: Path, a: Path, b: Path) -> dict:
    out = subprocess.run([str(ultra_score), str(a), str(b), "--seed", str(SEED)],
                         check=True, capture_output=True, text=True).stdout
    report = json.loads(out)
    if report.get("schema") != "ultra.score-report/v1":
        raise QualifyError(f"unexpected ultra-score schema {report.get('schema')!r}")
    return report


def summarise(report: dict) -> dict:
    d = report["comparison"]["macro_delta"]
    return {
        "a_pooled": report["system_a"]["pooled_wer"], "b_pooled": report["system_b"]["pooled_wer"],
        "a_macro": report["system_a"]["macro_wer"], "b_macro": report["system_b"]["macro_wer"],
        "delta": d["delta"], "lower": d["lower"], "upper": d["upper"],
        "utterances": report["system_a"]["utterances"],
    }


def run_pinned(isosyll: Path, bundle: Path, mode: str, wavs: list[str], core: int) -> float:
    """One decode process on one core; returns its user+sys CPU seconds (from wait4's rusage).

    stdout is discarded and stderr goes to a temporary file, never a pipe: a pipe nobody reads while
    we block in wait4 would deadlock once the child wrote more than the pipe buffer.
    """
    with tempfile.TemporaryFile() as err:
        p = subprocess.Popen(["taskset", "-c", str(core), str(isosyll), "transcribe", "--json", "--threads", "1",
                              "--mode", mode, "--model", str(bundle), *wavs],
                             stdout=subprocess.DEVNULL, stderr=err)
        _, status, ru = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(status)
        if p.returncode:
            err.seek(0)
            tail = err.read().decode(errors="replace").strip()[-400:]
            raise QualifyError(f"pinned isosyll exited {p.returncode}: {tail}")
    return ru.ru_utime + ru.ru_stime


def pinned_screen(run, rounds: int) -> dict:
    """ABBA pairs: ``run('a')``/``run('b')`` return CPU seconds; the median of per-pair b/a ratios."""
    if rounds < 1:
        raise QualifyError(f"--pin-rounds must be at least 1 (got {rounds})")
    pairs = []
    for k in range(rounds):
        order = ("a", "b") if k % 2 == 0 else ("b", "a")
        got = {who: run(who) for who in order}
        if got["a"] <= 0:
            raise QualifyError("baseline pinned run reported no CPU time; repair: check taskset and the binary")
        pairs.append({"order": "".join(order).upper(), "a": got["a"], "b": got["b"], "ratio": got["b"] / got["a"]})
    ratios = sorted(x["ratio"] for x in pairs)
    mid = len(ratios) // 2
    median = ratios[mid] if len(ratios) % 2 else (ratios[mid - 1] + ratios[mid]) / 2
    return {"pairs": pairs, "median_ratio": median}


def baseline_decode(args, rows, set_name: str, refs_sha: str) -> tuple[list[dict], float, bool]:
    key = hashlib.sha256("|".join([sha256_file(args.isosyll), sha256_file(args.baseline / "MANIFEST"),
                                    args.mode, set_name, refs_sha]).encode()).hexdigest()[:24]
    cache = args.cache / f"{key}.json"
    if cache.is_file():
        d = json.loads(cache.read_text())
        return d["rows"], d["cpu_s"], True
    scored, cpu = decode(args.isosyll, args.baseline, args.mode, rows, args.jobs)
    args.cache.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps({"rows": scored, "cpu_s": cpu}))
    tmp.replace(cache)
    return scored, cpu, False


def pct(x: float) -> str:
    return f"{100 * x:.2f}"


def pp(x: float) -> str:
    return f"{100 * x:+.3f}"


def render_md(res: dict) -> str:
    lines = [f"# qualify: {res['candidate']} ({res['mode']})", "",
             f"**Verdict: {res['verdict']}** (rule: win = S-half and full-DEV upper < 0; "
             "regression = either lower > 0). Shipped decoder, paired vs the released bundle, seed 20261122.", "",
             "| set | utts | baseline pooled | candidate pooled | macro delta pp | one-sided 95% bounds |",
             "|---|---:|---:|---:|---:|---|"]
    for name, s in res["sets"].items():
        lines.append(f"| {name} | {s['utterances']} | {pct(s['a_pooled'])} | {pct(s['b_pooled'])} | "
                     f"{pp(s['delta'])} | [{pp(s['lower'])}, {pp(s['upper'])}] |")
    c = res["cpu_proxy"]
    note = ("baseline from cache, measured at another time and load: ratio NOT comparable"
            if c.get("baseline_cached") else "both decoded in this run")
    lines += ["", f"CPU proxy (sum of decode-process CPU s / audio s, parallel, unpinned; not an energy claim; {note}): "
              f"baseline {c['baseline']:.4f}, candidate {c['candidate']:.4f}, ratio {c['ratio']:.3f}.", ""]
    if "pinned_cpu" in res:
        pc = res["pinned_cpu"]
        lines += [f"Pinned single-core CPU screen (core {pc['core']}, {pc['utterances']} S-half utts, "
                  f"{pc['audio_s']:.0f} audio-s, ABBA x{len(pc['pairs'])}): median candidate/baseline "
                  f"**{pc['median_ratio']:.4f}** (pairs: {', '.join(format(x['ratio'], '.4f') for x in pc['pairs'])}).", ""]
    lines += [
              f"Binary `{res['isosyll_sha256'][:12]}`, baseline MANIFEST `{res['baseline_manifest_sha256'][:12]}`, "
              f"candidate MANIFEST `{res['candidate_manifest_sha256'][:12]}`.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", required=True, choices=("final", "live"))
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--export", type=Path, help="exported model dir (arch.json, weights...)")
    src.add_argument("--bundle", type=Path, help="ready candidate bundle")
    ap.add_argument("--baseline", type=Path, required=True, help="released model bundle (isosyll-model/)")
    ap.add_argument("--isosyll", type=Path, required=True, help="released isosyll binary")
    ap.add_argument("--ultra-score", type=Path, required=True)
    ap.add_argument("--prepare", type=Path, help="ultra-engine-prepare (needed with --export)")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=DIR",
                    help="DEV sets; must include s (selection half) and c (description half)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "ultra-qualify")
    ap.add_argument("--pin-core", type=int, help="run the pinned single-core ABBA CPU screen on this core")
    ap.add_argument("--pin-utts", type=int, default=96, help="S-half utterances (first by uid) in the screen")
    ap.add_argument("--pin-rounds", type=int, default=4, help="ABBA pairs in the screen")
    args = ap.parse_args(argv)

    sets = dict(s.split("=", 1) for s in args.set)
    if not {"s", "c"} <= set(sets):
        raise QualifyError("--set s=DIR and --set c=DIR are both required (selection and description halves)")
    args.out.mkdir(parents=True, exist_ok=True)
    cand_name = (args.export or args.bundle).name
    # Bundles and decodes are large: they live under the cache, never in --out (an H-folder in the repo).
    work = args.cache / "work" / f"{cand_name}.{args.mode}"
    work.mkdir(parents=True, exist_ok=True)
    if args.export:
        if not args.prepare:
            raise QualifyError("--export needs --prepare PATH/ultra-engine-prepare")
        bundle = assemble_bundle(args.export, args.baseline, args.mode, work, args.prepare)
        name = args.export.name
    else:
        bundle, name = args.bundle, args.bundle.name

    res: dict = {"schema": "ultra.qualify/v1", "candidate": name, "mode": args.mode,
                 "isosyll_sha256": sha256_file(args.isosyll),
                 "baseline_manifest_sha256": sha256_file(args.baseline / "MANIFEST"),
                 "candidate_manifest_sha256": sha256_file(bundle / "MANIFEST"), "sets": {}}
    all_a: list[dict] = []
    all_b: list[dict] = []
    cpu_a = cpu_b = audio = 0.0
    cached = False
    for set_name in ("s", "c"):
        rows = load_set(Path(sets[set_name]))
        refs_sha = sha256_file(Path(sets[set_name]) / "refs.jsonl")
        a_rows, ca, hit = baseline_decode(args, rows, set_name, refs_sha)
        cached = cached or hit
        b_rows, cb = decode(args.isosyll, bundle, args.mode, rows, args.jobs)
        cpu_a, cpu_b = cpu_a + ca, cpu_b + cb
        audio += sum(r["duration_s"] for r in a_rows)
        pa, pb = work / f"baseline.{set_name}.jsonl", work / f"candidate.{set_name}.jsonl"
        write_jsonl(pa, a_rows)
        write_jsonl(pb, b_rows)
        res["sets"][set_name] = summarise(score(args.ultra_score, pa, pb))
        all_a += a_rows
        all_b += b_rows
    pa, pb = work / "baseline.full.jsonl", work / "candidate.full.jsonl"
    write_jsonl(pa, all_a)
    write_jsonl(pb, all_b)
    res["sets"]["full"] = summarise(score(args.ultra_score, pa, pb))
    res["verdict"] = verdict(res["sets"]["s"], res["sets"]["full"])
    res["cpu_proxy"] = {"baseline": cpu_a / audio, "candidate": cpu_b / audio,
                        "ratio": (cpu_b / cpu_a) if cpu_a else float("nan"), "baseline_cached": cached}
    if args.pin_core is not None:
        sub = sorted(load_set(Path(sets["s"])), key=lambda r: r["uid"])[:args.pin_utts]
        wavs = [r["wav"] for r in sub]
        bundles = {"a": args.baseline, "b": bundle}
        scr = pinned_screen(lambda who: run_pinned(args.isosyll, bundles[who], args.mode, wavs, args.pin_core),
                            args.pin_rounds)
        res["pinned_cpu"] = {"core": args.pin_core, "utterances": len(sub),
                             "audio_s": sum(r["samples"] for r in sub) / 16000, **scr}
    (args.out / "qualify.json").write_text(json.dumps(res, indent=1) + "\n")
    (args.out / "qualify.md").write_text(render_md(res))
    print(render_md(res))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except QualifyError as e:
        print(f"qualify refused: {e}", file=sys.stderr)
        sys.exit(2)
