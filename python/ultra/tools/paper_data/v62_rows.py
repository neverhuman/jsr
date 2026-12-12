"""Evidence rows of the v6.2.0 live default from the R14 paired campaign and the v6.2.0 DEV look.

Inputs (all pinned in raw/MANIFEST.txt):
  raw/release_v62/r14/b{1..8}-r14-<arm>.json            one cold full-panel pass per block per arm, same reserved core
  raw/versus/v620/zip-vs-v62-live.panel730.score.json    DEV WER of the same 730-utterance panel (paired with Zipformer INT8)

R14 (H313 K5) ran the R13 protocol on xbabe0's reserved bench CCX:
- six arms in eight rotated blocks on the full 730-utterance panel;
- the arms are v6.1.0 and v6.2.0 live and final, plus the v3.1.0 live +LM and Zipformer INT8 anchors.

**Validity:** R13/R14's registered rule (research/H306_w3_conversational/r13/PREREG.md) is that each anchor's
8-block median reproduces R6 within ±5%. R8's rule tested block 1 only.
- Both rules are evaluated and recorded.
- The row is admitted on the registered median rule.
- R14's block-1 v3.1.0 live anchor reads +5.6% and is printed with the row, not hidden.

**Statistics:**
- CPU and wall time are medians of all eight blocks.
- Energy and peak RSS use the arm's core-clean blocks.
- Ratios to Zipformer INT8 are medians of within-block ratios over blocks where both arms are core-clean.

`python -m tools.paper_data.v62_rows` rewrites data/evidence/xbabe0-v62-release.jsonl; a test checks the committed file
against these receipts.
"""

from __future__ import annotations

from pathlib import Path
import json
import statistics

from .common import DATA, RAW, PaperDataError, sha256_file

T = RAW / "release_v62" / "r14"
VS = RAW / "versus" / "v620"
BLOCKS = tuple(range(1, 9))
AUDIO_S = 5259.56
DIGEST = "010aa985e8c677d4daf43561dd9600d1ad27429494e88b74c177825a8cbc3963"
SESSION = "2026-12-12 xbabe0 R14 paired (H313 K5) f70694bb"
WEIGHTS_BYTES = 59558368  # weights.int8.safetensors, unchanged signed v4.2.0 live weights
HARDWARE = ("AMD Ryzen Threadripper PRO 3995WX; one pinned core of the reserved bench CCX (CPU 54, its SMT sibling kept idle), "
            "arms rotated in eight blocks, each arm alone on the measured core")
ANCHOR_R6 = {"anchor730-live": 0.328, "anchor730-zip": 0.573}  # R6 core J per audio-second (raw/release_v31)
ANCHOR_TOL = 0.05
ZIP = "anchor730-zip"
ARM = "rc-live-730"
VARIANT = "v62-live"
PAIRED = "zip-vs-v62-live.panel730.score.json"
VS42 = RAW / "versus" / "v420"
# arm -> (variant, system, configuration, paired score (system_b = this arm's text), identity check or None)
ARMS = {
    ARM: (VARIANT, "Isosyll v6.2.0 (live, +LM, end-of-file rerank)",
          "v6.2.0 live default: unchanged v4.2.0 INT8 live weights, beam 12 (margin 4), M5 LM, blank penalty 0.24, "
          "chunk 4 = 160 ms, end-of-file H261 content rerank (lm/live-content-fit.json)",
          VS / PAIRED, None),
    "rc-final-730": ("v62-final", "Isosyll v6.2.0 (final, seg.)",
                     "v6.2.0 final default: commit-only utterance-end pass (W0.1) on the unchanged signed v4.2.0 F3 soup INT8 weights, "
                     "c32 B16 with M5 LM and LODR, gated B48 on the 30% least-confident utterances, exact H261 content-word t2 rerank",
                     VS42 / "zip-vs-v42-final.panel730.score.json",
                     # R14 final text must equal v4.2.0 final by utterance id (730/730) for the v4.2.0 paired score to apply
                     (VS / "v62-final.panel730.score-input.jsonl", VS42 / "v42-final.panel730.score-input.jsonl")),
}


def _load(root: Path, block: int, arm: str) -> dict:
    return json.loads((root / T / f"b{block}-r14-{arm}.json").read_text(encoding="utf-8"))


def _med(values: list[float]) -> float:
    return statistics.median(values)


def anchors(root: Path) -> dict:
    """R13/R14 rule: each anchor's 8-block median within 5% of R6. Block 1's deviation (R8's rule) is recorded too."""
    out = {}
    for arm, r6 in ANCHOR_R6.items():
        recs = [_load(root, b, arm) for b in BLOCKS]
        joules = [r["joules_per_audio_s"] for r in recs]
        dev = [100.0 * (j / r6 - 1.0) for j in joules]
        med_dev = 100.0 * (_med(joules) / r6 - 1.0)
        out[arm] = {"r6": r6, "blocks": joules, "deviation_pct": [round(d, 2) for d in dev],
                    "median_deviation_pct": round(med_dev, 2), "block1_within_5pct": abs(dev[0]) <= 100 * ANCHOR_TOL,
                    "core_clean": [r["clean_repetitions"]["core"] == 1 for r in recs],
                    "rule": "R13/R14 registered: 8-block median within 5% of R6",
                    "verdict": "VALID" if abs(med_dev) <= 100 * ANCHOR_TOL else "VOID"}
    return out


def _same_text(root: Path, mine: Path, ref: Path) -> None:
    load = lambda p: {r["id"]: " ".join(r["hyp"].split()) for r in map(json.loads, (root / p).read_text(encoding="utf-8").splitlines())}
    a, b = load(mine), load(ref)
    same = sum(a[k] == b.get(k) for k in a)
    if len(a) != 730 or same != 730:
        raise PaperDataError(f"{mine.name}: {same}/{len(a)} transcripts equal {ref.name}; its paired score does not apply")


def rows(root: Path) -> list[dict]:
    check = anchors(root)
    void = [a for a, c in check.items() if c["verdict"] != "VALID"]
    if void:
        raise PaperDataError(f"R14 campaign is void: anchor medians outside +-5% of R6: {void}")
    out: list[dict] = []
    for arm in ARMS:
        out += _arm_rows(root, arm, check)
    return out


def _arm_rows(root: Path, ARM: str, check: dict) -> list[dict]:  # noqa: N803 - arm id, shadows the live default
    VARIANT, system, configuration, paired, ident = ARMS[ARM]  # noqa: N806
    if ident is not None:
        _same_text(root, *ident)
    recs = [_load(root, b, ARM) for b in BLOCKS]
    zrecs = [_load(root, b, ZIP) for b in BLOCKS]
    clean = [i for i, r in enumerate(recs) if r["clean_repetitions"]["core"] == 1]
    both = [i for i in clean if zrecs[i]["clean_repetitions"]["core"] == 1]
    if len(clean) < 2 or len(both) < 2:
        raise PaperDataError(f"R14 {ARM}: too few core-clean blocks (arm {clean}, with Zipformer {both})")
    if any(r["host"]["hostname"] != "xbabe0" or r["audio_manifest_sha256"] != DIGEST for r in recs + zrecs):
        raise PaperDataError("R14 receipts are not the xbabe0 730-utterance panel")
    reps = [r["reps"][0] for r in recs]
    cpu_all = [r["cpu_s_per_audio_s"] for r in recs]
    wall_all = [x["wall_seconds"] / AUDIO_S for x in reps]
    joules = [r["joules_per_audio_s"] for r in recs]
    cj = [joules[i] for i in clean]
    rss = [reps[i]["peak_rss_bytes"] for i in clean]
    score = json.loads((root / paired).read_text(encoding="utf-8"))["system_b"]
    if score["utterances"] != 730:
        raise PaperDataError(f"{paired.name}: expected 730 utterances, got {score['utterances']}")
    ds = score["datasets"]
    stem = f"{VARIANT}-zen2-t1"
    ssha = sha256_file(root / T / f"b1-r14-{ARM}.json")
    out: list[dict] = [{
        "id": stem, "variant": VARIANT, "system": system,
        "runtime": "isosyll 6.2.0 (f70694bb glibc; v6.2.0 tag 00b38c75 differs only in docs)",
        "role": "ours", "class": "streaming", "machine": "zen2", "host": "xbabe0", "hardware": HARDWARE, "threads": 1,
        "parallel": "intra_op",
        "configuration": configuration,
        "arm": ARM, "workload": "DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)", "workload_digest": DIGEST,
        "audio_seconds": AUDIO_S, "timing_panel": "full", "scope": "cold_process_tree_launch_to_exit",
        "cpu_s_per_audio_s": _med(cpu_all), "cpu_reps": cpu_all, "wall_s_per_audio_s": _med(wall_all), "wall_reps": wall_all,
        "core_clean_blocks": [i + 1 for i in clean],
        "peak_rss_bytes": int(_med(rss)), "artifact_bytes": WEIGHTS_BYTES,
        "n_busy_cores_reps": [1] * len(BLOCKS), "label": "exploratory", "session": SESSION,
        "source": f"docs/paper/data/raw/release_v62/r14/b*-r14-{ARM}.json", "receipt_sha256": ssha,
        "wer_pct": round(100.0 * score["pooled_wer"], 4), "wer_clean_pct": round(100.0 * ds["dev-clean"]["wer"], 4),
        "wer_other_pct": round(100.0 * ds["dev-other"]["wer"], 4),
        "wer_source": f"{paired.as_posix()} system_b",
        "xrt_median_audited": round(_med([1.0 / c for c in cpu_all]), 4),
        "paired_vs_anchor": {
            "speed": _med([zrecs[i]["cpu_s_per_audio_s"] / recs[i]["cpu_s_per_audio_s"] for i in both]),
            "energy": _med([recs[i]["joules_per_audio_s"] / zrecs[i]["joules_per_audio_s"] for i in both]),
            "rss": _med([recs[i]["reps"][0]["peak_rss_bytes"] / zrecs[i]["reps"][0]["peak_rss_bytes"] for i in both]),
            "blocks": [i + 1 for i in both]},
    }]
    flags = sorted({f for r in recs for f in r["flags"]})
    out.append({
        "kind": "energy", "row": stem, "host": "xbabe0", "energy_method": "core_msr_active",
        "joules_per_audio_s": _med(cj), "watts_per_stream": _med(cj), "energy_reps": joules,
        "energy_active_w": _med([reps[i]["core"]["joules_per_cpu_s"] for i in clean]), "energy_receipt_sha256": ssha,
        "energy_host": "xbabe0",
        "energy_tool": "jsr.energy-bench/v1 (AMD core energy MSR, idle-subtracted, exact phase boundaries)",
        "energy_flags": flags, "session": SESSION, "kwh_per_stream_year": round(_med(cj) * 8.76, 3),
        "energy_receipts": [f"b{b}-r14-{ARM}.json" for b in BLOCKS],
        "energy_note": "median of the core-clean blocks' core-register joules per audio-second; anchor 8-block medians "
                       "(v3.1.0 live +LM, Zipformer INT8) within 5% of R6 (R13/R14 registered rule); block-1 and per-block "
                       "deviations in the r7_energy row",
    })
    mid = min(clean, key=lambda i: (abs(joules[i] - _med(cj)), i))
    out.append({
        "kind": "r7_energy", "id": stem, "protocol": "R14", "panel": "p730", "anchor_check": "VALID",
        "anchors": check, "energy_method": "core_idle_subtracted", "energy_j_per_audio_s": _med(cj),
        "n_clean": len(clean), "blocks": joules, "clean_blocks": [i + 1 for i in clean],
        "block_core_clean": [r["clean_repetitions"]["core"] == 1 for r in recs],
        "block_spread_pct": round(100.0 * (max(cj) - min(cj)) / _med(cj), 2),
        "cpu_s_per_audio_s": _med(cpu_all), "class": "streaming", "host": "xbabe0", "machine": "zen2", "label": "exploratory",
        "receipt": f"b{BLOCKS[mid]}-r14-{ARM}.json", "receipt_sha256": sha256_file(root / T / f"b{BLOCKS[mid]}-r14-{ARM}.json"),
    })
    return out


def text(root: Path) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows(root))


if __name__ == "__main__":
    from .common import REPO
    (REPO / DATA / "evidence" / "xbabe0-v62-release.jsonl").write_text(text(REPO), encoding="utf-8")
