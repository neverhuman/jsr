"""Evidence rows of the Isosyll v6.0.0 live and final passes from the R11 quiet-host campaign.

Inputs (all pinned in raw/MANIFEST.txt once R11 + frozen finalist scores land):
  docs/paper/data/raw/release_v60/timing_interleaved/block{1,2,3}/<arm>.json
  docs/paper/data/raw/versus/v600/zip-vs-v60-{final,live}.panel730.score.json

Aggregation matches R8/R9 (`v42_rows.py`) verbatim:
  - Block-1 anchors (`anchor730-live`, `anchor730-zip`) must land within +-5% of R6 and be core-clean.
  - CPU and wall time are medians across all three counterbalanced blocks.
  - Core energy (idle-subtracted J/audio-s) and peak RSS use only core-clean blocks (>= 2 required).
  - Paired ratios (vs Zipformer INT8, vs shipped v5.2.0, vs v6 engine-only control) are medians of
    within-block ratios over blocks where both arms are core-clean.

Running `python -m tools.paper_data.v60_rows` writes `docs/paper/data/evidence/xbabe0-v60-release.jsonl`.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from .common import DATA, RAW, PaperDataError, fmt, sha256_file
from .words import signed as _sg, tex

R = RAW / "release_v60"
T = R / "timing_interleaved"
VS = RAW / "versus" / "v600"
BLOCKS = ("block1", "block2", "block3")
AUDIO_S = 5259.5599375
DIGEST = "010aa985e8c677d4daf43561dd9600d1ad27429494e88b74c177825a8cbc3963"
SESSION = "2026-12-10 xbabe0 R11 paired isosyll v6.0.0"
HARDWARE = (
    "AMD Ryzen Threadripper PRO 3995WX; one pinned core (CPU 16, its SMT sibling kept idle), "
    "arms interleaved in three counterbalanced blocks, each arm alone on the measured core"
)
ANCHOR_R6 = {"anchor730-live": 0.328, "anchor730-zip": 0.573}
ANCHOR_TOL = 0.05
ZIP = "anchor730-zip"

# arm -> (variant, system, config, paired_wer_json, baseline_arm, eng_only_arm, default_artifact_bytes)
ARMS = {
    "v60s20-final-730": (
        "v60-final",
        "Isosyll v6.0.0 (final, seg.)",
        "isosyll v6.0.0 final: S-20 mixed W4+INT8 (K2 AVX2 / i8mm NEON) + W0.1 commit-only pass "
        "c32 B16/gated-B48 with M5 LM, LODR, learned sparse Mel filterbank, and H261 content-word rerank",
        "zip-vs-v60-final.panel730.score.json",
        "v52-final-730",
        "v60eng-final-730",
        38_000_000,
    ),
    "v60w4-live-730": (
        "v60-live",
        "Isosyll v6.0.0 (live, 160 ms +LM)",
        "isosyll v6.0.0 live: S-16 mixed W4+INT8 (K2 AVX2 / i8mm NEON), 160 ms chunk, beam 12, "
        "compact M5 live LM, learned sparse Mel filterbank, slimmed W4 oracles",
        "zip-vs-v60-live.panel730.score.json",
        "v52-live-730",
        "v60eng-live-730",
        30_500_000,
    ),
}


def _load(root: Path, rel: Path) -> dict:
    return json.loads((root / rel).read_text(encoding="utf-8"))


def _med(values: list[float]) -> float:
    return statistics.median(values)


def anchors(root: Path) -> dict:
    """PREREG anchor check: block 1 anchors within +-5% of R6 and core-clean."""
    out = {}
    for arm, r6 in ANCHOR_R6.items():
        recs = [_load(root, T / b / f"{arm}.json") for b in BLOCKS]
        dev = [100.0 * (r["joules_per_audio_s"] / r6 - 1.0) for r in recs]
        clean = [r["clean_repetitions"]["core"] == 1 for r in recs]
        ok = abs(dev[0]) <= 100 * ANCHOR_TOL and clean[0]
        out[arm] = {
            "r6": r6,
            "blocks": [r["joules_per_audio_s"] for r in recs],
            "deviation_pct": [round(d, 2) for d in dev],
            "core_clean": clean,
            "verdict": "VALID" if ok else "VOID",
        }
    return out


def _paired_cost(root: Path, recs: list[dict], other_arm: str, label: str) -> dict:
    other = [_load(root, T / b / f"{other_arm}.json") for b in BLOCKS]
    both = [
        i
        for i in range(len(BLOCKS))
        if recs[i]["clean_repetitions"]["core"] == 1 and other[i]["clean_repetitions"]["core"] == 1
    ]
    if len(both) < 2:
        raise PaperDataError(f"R11 {label}: fewer than two both-clean blocks vs {other_arm} ({both})")
    return {
        "cpu": _med([recs[i]["cpu_s_per_audio_s"] / other[i]["cpu_s_per_audio_s"] for i in range(len(BLOCKS))]),
        "cpu_blocks": [recs[i]["cpu_s_per_audio_s"] / other[i]["cpu_s_per_audio_s"] for i in range(len(BLOCKS))],
        "energy": _med([recs[i]["joules_per_audio_s"] / other[i]["joules_per_audio_s"] for i in both]),
        "rss": _med([recs[i]["reps"][0]["peak_rss_bytes"] / other[i]["reps"][0]["peak_rss_bytes"] for i in both]),
        "other_cpu_s_per_audio_s": _med([r["cpu_s_per_audio_s"] for r in other]),
        "other_joules_per_audio_s": _med([other[i]["joules_per_audio_s"] for i in both]),
        "energy_blocks": [i + 1 for i in both],
    }


def rows(root: Path, *, require_wer: bool = True) -> list[dict]:
    check = anchors(root)
    void = [a for a, c in check.items() if c["verdict"] != "VALID"]
    if void:
        raise PaperDataError(f"R11 campaign is void: anchors outside +-5% of R6 or core-unclean: {void}")
    zrecs = [_load(root, T / b / f"{ZIP}.json") for b in BLOCKS]
    out: list[dict] = []
    for arm, (variant, system, config, paired, base_arm, eng_arm, art_bytes) in ARMS.items():
        wer_path = root / VS / paired
        if not wer_path.is_file():
            if require_wer:
                raise PaperDataError(f"R11 {arm}: missing paired WER receipt {VS / paired}")
            continue
        recs = [_load(root, T / b / f"{arm}.json") for b in BLOCKS]
        clean = [i for i, r in enumerate(recs) if r["clean_repetitions"]["core"] == 1]
        if len(clean) < 2:
            raise PaperDataError(f"R11 {arm}: fewer than two core-clean blocks ({clean})")
        both = [i for i in clean if zrecs[i]["clean_repetitions"]["core"] == 1]
        if len(both) < 2:
            raise PaperDataError(f"R11 {arm}: fewer than two blocks core-clean with Zipformer ({both})")

        reps = [r["reps"][0] for r in recs]
        cpu_all = [r["cpu_s_per_audio_s"] for r in recs]
        wall_all = [x["wall_seconds"] / AUDIO_S for x in reps]
        joules = [r["joules_per_audio_s"] for r in recs]
        rss = [reps[i]["peak_rss_bytes"] for i in clean]
        cj = [joules[i] for i in clean]

        score = _load(root, VS / paired)["system_b"]
        if score["utterances"] != 730:
            raise PaperDataError(f"{paired}: expected 730 utterances, got {score['utterances']}")
        ds = score["datasets"]
        stem = f"{variant}-zen2-t1"
        ssha = sha256_file(root / T / BLOCKS[0] / f"{arm}.json")

        cost_map = {
            "vs_shipped": _paired_cost(root, recs, base_arm, arm),
            "vs_engine_only": _paired_cost(root, recs, eng_arm, arm),
        }
        out.append(
            {
                "id": stem,
                "variant": variant,
                "system": system,
                "runtime": "isosyll v6.0.0 release build (x86_64 glibc, mixed W4+INT8 K2 + W0.1)",
                "role": "ours",
                "class": "streaming",
                "machine": "zen2",
                "host": "xbabe0",
                "hardware": HARDWARE,
                "threads": 1,
                "parallel": "intra_op",
                "configuration": config,
                "arm": arm,
                "workload": "DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
                "workload_digest": DIGEST,
                "audio_seconds": AUDIO_S,
                "timing_panel": "full",
                "scope": "cold_process_tree_launch_to_exit",
                "cpu_s_per_audio_s": _med(cpu_all),
                "cpu_reps": cpu_all,
                "wall_s_per_audio_s": _med(wall_all),
                "wall_reps": wall_all,
                "core_clean_blocks": [i + 1 for i in clean],
                "peak_rss_bytes": int(_med(rss)),
                "artifact_bytes": art_bytes,
                "n_busy_cores_reps": [1, 1, 1],
                "label": "exploratory",
                "session": SESSION,
                "source": f"docs/paper/data/raw/release_v60/timing_interleaved/block*/{arm}.json",
                "receipt_sha256": ssha,
                "wer_pct": round(100.0 * score["pooled_wer"], 4),
                "wer_clean_pct": round(100.0 * ds["dev-clean"]["wer"], 4),
                "wer_other_pct": round(100.0 * ds["dev-other"]["wer"], 4),
                "wer_source": f"docs/paper/data/raw/versus/v600/{paired} system_b",
                "xrt_median_audited": round(_med([1.0 / c for c in cpu_all]), 4),
                "paired_vs_anchor": {
                    "speed": _med([zrecs[i]["cpu_s_per_audio_s"] / recs[i]["cpu_s_per_audio_s"] for i in both]),
                    "energy": _med([recs[i]["joules_per_audio_s"] / zrecs[i]["joules_per_audio_s"] for i in both]),
                    "rss": _med([recs[i]["reps"][0]["peak_rss_bytes"] / zrecs[i]["reps"][0]["peak_rss_bytes"] for i in both]),
                    "blocks": [i + 1 for i in both],
                },
                "cost": cost_map,
            }
        )
        flags = sorted({f for r in recs for f in r["flags"]})
        out.append(
            {
                "kind": "energy",
                "row": stem,
                "host": "xbabe0",
                "energy_method": "core_msr_active",
                "joules_per_audio_s": _med(cj),
                "watts_per_stream": _med(cj),
                "energy_reps": joules,
                "energy_active_w": _med([reps[i]["core"]["joules_per_cpu_s"] for i in clean]),
                "energy_receipt_sha256": ssha,
                "energy_host": "xbabe0",
                "energy_tool": "jsr.energy-bench/v1 (AMD core energy MSR, idle-subtracted, exact phase boundaries)",
                "energy_flags": flags,
                "session": SESSION,
                "kwh_per_stream_year": round(_med(cj) * 8.76, 3),
                "energy_receipts": [f"{b}/{arm}.json" for b in BLOCKS],
                "energy_note": (
                    "median of core-clean blocks' core-register joules per audio-second (R11); "
                    "block-1 anchors (v3.1.0 live +LM, Zipformer INT8) verified within +-5% of R6"
                ),
            }
        )
        mid = min(clean, key=lambda i: (abs(joules[i] - _med(cj)), i))
        out.append(
            {
                "kind": "r7_energy",
                "id": stem,
                "protocol": "R11",
                "panel": "p730",
                "anchor_check": "VALID",
                "anchors": check,
                "energy_method": "core_idle_subtracted",
                "energy_j_per_audio_s": _med(cj),
                "n_clean": len(clean),
                "blocks": joules,
                "clean_blocks": [i + 1 for i in clean],
                "block_core_clean": [r["clean_repetitions"]["core"] == 1 for r in recs],
                "block_spread_pct": round(100.0 * (max(cj) - min(cj)) / _med(cj), 2),
                "cpu_s_per_audio_s": _med(cpu_all),
                "class": "streaming",
                "host": "xbabe0",
                "machine": "zen2",
                "label": "exploratory",
                "receipt": f"{BLOCKS[mid]}/{arm}.json",
                "receipt_sha256": sha256_file(root / T / BLOCKS[mid] / f"{arm}.json"),
            }
        )
    return out


def text(root: Path) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows(root))


def add_cost60(root: Path, rec) -> None:
    """Emit \\V6* macros comparing v6.0.0 live/final against shipped v5.2.0 and engine-only controls (R11)."""
    if not (root / T).is_dir():
        return
    ev_rows = rows(root, require_wer=False)
    for variant, prefix in (("v60-final", "VsixFin"), ("v60-live", "VsixLive")):
        row = next((r for r in ev_rows if r.get("variant") == variant and "cost" in r), None)
        if row is None:
            continue
        src = f"docs/paper/data/raw/release_v60/timing_interleaved/block*/{row['arm']}.json"
        for tag, key, what in (
            ("VsShip", "vs_shipped", "published v5.2.0"),
            ("VsEng", "vs_engine_only", "v6 engine-only control"),
        ):
            c = row["cost"][key]
            for k, name, unit in (("cpu", "CpuPct", "CPU-s per audio-s"), ("energy", "EnergyPct", "core J per audio-s")):
                pct = 100.0 * (c[k] - 1.0)
                rec.add(
                    f"{prefix}{tag}{name}",
                    tex(_sg(pct, 1)),
                    raw=pct,
                    unit="%",
                    label="exploratory",
                    configuration=f"{variant} vs {what}: median within-block ratio of {unit} minus 1 (R11)",
                    workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
                    workload_digest=DIGEST,
                    source=src,
                )
            rec.add(
                f"{prefix}{tag}CpuX",
                fmt(c["cpu"], 2),
                raw=c["cpu"],
                unit="ratio",
                label="exploratory",
                configuration=f"{variant} vs {what}: median within-block CPU ratio (R11)",
                workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
                workload_digest=DIGEST,
                source=src,
            )


if __name__ == "__main__":
    from .common import REPO

    (REPO / DATA / "evidence" / "xbabe0-v60-release.jsonl").write_text(text(REPO), encoding="utf-8")
