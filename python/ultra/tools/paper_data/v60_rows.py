"""Evidence rows of the Isosyll v6.0.0 live and final passes from R12 x86 and Mac M3 Ultra campaigns.

Supports two receipt layouts:
  1. x86-64 quiet-core interleaved blocks (`docs/paper/data/raw/release_v60/timing_interleaved/block{1..N}/<arm>.json`,
     schema `jsr.energy-bench/v1`, N >= 3 for provisional or N >= 8 for full R12):
     - Shipped v6.0.0 engine arms: `v60eng-final-730` and `v60eng-live-730` (v6.0.0 binary on the
       unchanged signed v4.2.0 INT8 bundle, 730/730 byte-identical 16 kHz text -> v4.2.0 / v4.1.0 WER).
     - Block-1 anchors (`anchor730-live`, `anchor730-zip`) must land within +-5% of R6 and be core-clean.
     - CPU and wall time are medians across all blocks; core energy (idle-subtracted AMD core MSR)
       and peak RSS use core-clean blocks only.
  2. Apple Silicon M3 Ultra AB/BA receipts (`docs/paper/data/raw/release_v60/mac_m3ultra/receipts.jsonl`
     or committed `research/H303_v6_program/release_v60/mac_m3ultra/`):
     - Per-process kernel energy (`proc_pid_rusage(RUSAGE_INFO_V6)` -> `energy_mJ_per_audio_s`),
       labelled strictly as "Apple M3 Ultra, OS process-energy estimate" (never core-MSR energy).
     - Paired ratios are medians of within-block ratios over all counterbalanced blocks.
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

from .common import DATA, RAW, PaperDataError, fmt, sha256_file
from .words import signed as _sg, tex

R = RAW / "release_v60"
T_X86 = R / "timing_interleaved"
MAC_RECEIPTS = R / "mac_m3ultra" / "receipts.jsonl"
RESEARCH_V60 = Path("research/H303_v6_program/release_v60")
RESEARCH_MAC_8BLOCK = RESEARCH_V60 / "mac_m3ultra" / "r11mac_8block_receipts.jsonl"
RESEARCH_MAC_ANALYSIS = RESEARCH_V60 / "mac_m3ultra" / "r11mac_8block_analysis.json"
RESEARCH_MAC_REL4 = RESEARCH_V60 / "mac_m3ultra" / "rel_4block_receipts.jsonl"
RESEARCH_MAC_DIAG6 = RESEARCH_V60 / "mac_m3ultra" / "live_diag_6block_receipts.jsonl"
RESEARCH_X86_PAIRED = RESEARCH_V60 / "x86_zen2" / "paired_final_live.txt"
RESEARCH_X86_LIVE6 = RESEARCH_V60 / "x86_zen2" / "live_diag_6block.txt"
RESEARCH_RESAMP_44F = RESEARCH_V60 / "x86_zen2" / "cmp-44100-final.md"
RESEARCH_RESAMP_48F = RESEARCH_V60 / "x86_zen2" / "cmp-48000-final.md"
RESEARCH_RESAMP_48L = RESEARCH_V60 / "x86_zen2" / "cmp-48000-live.md"
RESEARCH_G10 = Path("research/H303_v6_program/g10/g10_parity.json")
RESEARCH_V61_MAC = Path("research/H306_w3_conversational/results/r13mac_v61/r13mac_8block_analysis.json")
RESEARCH_V61_VOCAB = Path("research/H307_w4_context_bias/results/voxpopuli_live_vocab125.score.json")
RESEARCH_V62_DIR = Path("research/H313_live_endpoint_rerank/results")
RELEASE_V50_DOC = Path("docs/ultra/releases/v5.0.0.md")
VS_V60 = RAW / "versus" / "v600"
VS_V42 = RAW / "versus" / "v420"
VS_V41 = RAW / "versus" / "v410"

AUDIO_S = 5259.5599375
DIGEST = "010aa985e8c677d4daf43561dd9600d1ad27429494e88b74c177825a8cbc3963"
STANDARD_HTK_FBANK_SHA256 = "a6215a2153a395aade579c42ba01beb61561da1fb506a0abb7c63ed65adc6439"
WEIGHTS_BYTES = 59_558_368  # signed v4.2.0 INT8 model archive shipped unchanged in v6.0.0
ANCHOR_R6 = {"anchor730-live": 0.328, "anchor730-zip": 0.573}
ANCHOR_TOL = 0.05
ZIP = "anchor730-zip"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

# Shipped v6.0.0 R12 x86 arms (v6.0.0 engine + unchanged signed v4.2.0 INT8 bundle, 730/730 byte-identical 16 kHz text).
# arm -> (variant, system, base_desc, paired_wer_rel, baseline_arm, eng_only_arm, default_artifact_bytes)
X86_ARMS = {
    "v60eng-final-730": (
        "v60-final",
        "Isosyll v6.0.0 (final, seg.)",
        "isosyll v6.0.0 final: W0.1 commit-only pass on the signed v4.2.0 F3 soup INT8 bundle "
        "(c32 B16 with M5 LM and LODR, gated B48 on 30% least-confident utterances, exact H261 content-word t2 rerank; "
        "730/730 byte-identical to v4.2.0 on 16 kHz input)",
        VS_V42 / "zip-vs-v42-final.panel730.score.json",
        "v52-final-730",
        None,
        WEIGHTS_BYTES,
    ),
    "v60eng-live-730": (
        "v60-live",
        "Isosyll v6.0.0 (live +LM)",
        "isosyll v6.0.0 live: signed v4.2.0 live INT8 bundle (H247), 160 ms chunks, beam 12 with compact M5 LM, "
        "slimmed oracles and glibc mmap threshold pin (730/730 byte-identical to v4.1.0/v5.2.0 on 16 kHz input)",
        VS_V41 / "zip-vs-v41-live.panel730.score.json",
        "v52-live-730",
        None,
        WEIGHTS_BYTES,
    ),
    # Optional future model-candidate arms (ingested only when present in timing blocks):
    "v60s20-final-730": (
        "v60-final-ffnw4",
        "Isosyll v6.0.0 (final, S-20 FFN-W4)",
        "isosyll v6.0.0 final candidate: S-20 mixed FFN-W4+INT8 + W0.1 commit-only pass c32 B16/gated-B48 with M5 LM, LODR, H261 rerank",
        VS_V60 / "zip-vs-v60-final.panel730.score.json",
        "v52-final-730",
        "v60eng-final-730",
        47_000_000,
    ),
    "v60s20i8-final-730": (
        "v60-final-i8",
        "Isosyll v6.0.0 (final, S-20 INT8)",
        "isosyll v6.0.0 final candidate: S-20 INT8 + W0.1 commit-only pass c32 B16/gated-B48 with M5 LM, LODR, H261 rerank",
        VS_V60 / "zip-vs-v60-final-i8.panel730.score.json",
        "v52-final-730",
        "v60eng-final-730",
        74_000_000,
    ),
    "v60w4-live-730": (
        "v60-live-w4",
        "Isosyll v6.0.0 (live, W4 candidate)",
        "isosyll v6.0.0 live candidate: S-16 mixed W4+INT8, 160 ms chunk, beam 12, compact M5 live LM, slimmed W4 oracles",
        VS_V60 / "zip-vs-v60-live.panel730.score.json",
        "v52-live-730",
        "v60eng-live-730",
        30_500_000,
    ),
}

# Mac M3 Ultra 8-block arm -> (macro_prefix, baseline_arm, eng_only_arm)
MAC_ARMS = {
    "v60eng-final": ("VsixMacFin", "v52-final", None),
    "v60eng-live": ("VsixMacLivePre", "v52-live", None),
    "v60s20ffn-final": ("VsixMacFinFfn", "v52-final", "v60eng-final"),
    "v60s20i8-final": ("VsixMacFinInt", "v52-final", "v60eng-final"),
    "v60w4-live": ("VsixMacLiveWfour", "v52-live", "v60eng-live"),
}


def _load(root: Path, rel: Path) -> dict:
    return json.loads((root / rel).read_text(encoding="utf-8"))


def _med(values: list[float]) -> float:
    return statistics.median(values)


def _blocks(root: Path) -> list[str]:
    tdir = root / T_X86
    if not tdir.is_dir():
        return []
    found = sorted(
        (p.name for p in tdir.iterdir() if p.is_dir() and p.name.startswith("block") and p.name[5:].isdigit()),
        key=lambda n: int(n[5:]),
    )
    return found


def _hardware_from_receipt(rec: dict) -> str:
    host = rec.get("host")
    if isinstance(host, dict):
        parts = [str(host.get(k)) for k in ("cpu", "model", "name", "arch", "pinned_core") if host.get(k)]
        if parts:
            return "; ".join(parts)
    if isinstance(host, str) and host.strip():
        return host.strip()
    return "AMD Ryzen Threadripper PRO 3995WX; one pinned core (idle SMT sibling), counterbalanced blocks"


def _describe_config(base_desc: str, arch_json_path: Path | None) -> str:
    if arch_json_path is not None and arch_json_path.is_file():
        arch = json.loads(arch_json_path.read_text(encoding="utf-8"))
        fb_sha = arch.get("files", {}).get("mel_fbank", {}).get("sha256")
        if fb_sha and fb_sha != STANDARD_HTK_FBANK_SHA256:
            return f"{base_desc}, learned sparse Mel filterbank ({fb_sha[:8]})"
    return base_desc


def anchors(root: Path) -> dict:
    """PREREG anchor check for x86 quiet-host blocks: block 1 anchors within +-5% of R6 and core-clean."""
    blocks = _blocks(root)
    if not blocks:
        raise PaperDataError(f"no x86 timing blocks under {T_X86}")
    out = {}
    for arm, r6 in ANCHOR_R6.items():
        recs = [_load(root, T_X86 / b / f"{arm}.json") for b in blocks]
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


def _paired_x86_cost(root: Path, blocks: list[str], recs: list[dict], other_arm: str, label: str) -> dict:
    other = [_load(root, T_X86 / b / f"{other_arm}.json") for b in blocks]
    both = [
        i
        for i in range(len(blocks))
        if recs[i]["clean_repetitions"]["core"] == 1 and other[i]["clean_repetitions"]["core"] == 1
    ]
    if len(both) < 2:
        raise PaperDataError(f"v6 x86 {label}: fewer than two both-clean blocks vs {other_arm} ({both})")
    return {
        "cpu": _med([recs[i]["cpu_s_per_audio_s"] / other[i]["cpu_s_per_audio_s"] for i in range(len(blocks))]),
        "cpu_blocks": [recs[i]["cpu_s_per_audio_s"] / other[i]["cpu_s_per_audio_s"] for i in range(len(blocks))],
        "energy": _med([recs[i]["joules_per_audio_s"] / other[i]["joules_per_audio_s"] for i in both]),
        "rss": _med([recs[i]["reps"][0]["peak_rss_bytes"] / other[i]["reps"][0]["peak_rss_bytes"] for i in both]),
        "other_cpu_s_per_audio_s": _med([r["cpu_s_per_audio_s"] for r in other]),
        "other_joules_per_audio_s": _med([other[i]["joules_per_audio_s"] for i in both]),
        "energy_blocks": [i + 1 for i in both],
    }


def rows(root: Path, *, require_wer: bool = True, arch_paths: dict[str, Path] | None = None) -> list[dict]:
    """Ingest x86 R12 quiet-core blocks into evidence v2 rows for Figure 1 and Table 1."""
    blocks = _blocks(root)
    if not blocks:
        raise PaperDataError(f"no x86 timing blocks under {T_X86}")
    check = anchors(root)
    void = [a for a, c in check.items() if c["verdict"] != "VALID"]
    if void:
        raise PaperDataError(f"R12 x86 campaign is void: anchors outside +-5% of R6 or core-unclean: {void}")
    zrecs = [_load(root, T_X86 / b / f"{ZIP}.json") for b in blocks]
    protocol = "R12"
    out: list[dict] = []
    for arm, (variant, system, base_desc, paired_rel, base_arm, eng_arm, art_bytes) in X86_ARMS.items():
        if not (root / T_X86 / blocks[0] / f"{arm}.json").is_file():
            continue
        wer_path = root / paired_rel
        if not wer_path.is_file():
            if require_wer:
                raise PaperDataError(f"{protocol} {arm}: missing paired WER receipt {paired_rel}")
            continue
        recs = [_load(root, T_X86 / b / f"{arm}.json") for b in blocks]
        clean = [i for i, r in enumerate(recs) if r["clean_repetitions"]["core"] == 1]
        if len(clean) < 2:
            raise PaperDataError(f"{protocol} {arm}: fewer than two core-clean blocks ({clean})")
        both = [i for i in clean if zrecs[i]["clean_repetitions"]["core"] == 1]
        if len(both) < 2:
            raise PaperDataError(f"{protocol} {arm}: fewer than two blocks core-clean with Zipformer ({both})")

        reps = [r["reps"][0] for r in recs]
        cpu_all = [r["cpu_s_per_audio_s"] for r in recs]
        wall_all = [x["wall_seconds"] / AUDIO_S for x in reps]
        joules = [r["joules_per_audio_s"] for r in recs]
        rss = [reps[i]["peak_rss_bytes"] for i in clean]
        cj = [joules[i] for i in clean]

        score = _load(root, paired_rel)["system_b"]
        if score["utterances"] != 730:
            raise PaperDataError(f"{paired_rel}: expected 730 utterances, got {score['utterances']}")
        ds = score["datasets"]
        stem = f"{variant}-zen2-t1"
        ssha = sha256_file(root / T_X86 / blocks[0] / f"{arm}.json")
        hw = _hardware_from_receipt(recs[0])
        cfg_text = _describe_config(base_desc, (arch_paths or {}).get(arm))

        cost_map = {}
        if base_arm and (root / T_X86 / blocks[0] / f"{base_arm}.json").is_file():
            cost_map["vs_shipped"] = _paired_x86_cost(root, blocks, recs, base_arm, arm)
        if eng_arm and (root / T_X86 / blocks[0] / f"{eng_arm}.json").is_file():
            cost_map["vs_engine_only"] = _paired_x86_cost(root, blocks, recs, eng_arm, arm)

        out.append(
            {
                "id": stem,
                "variant": variant,
                "system": system,
                "runtime": "isosyll v6.0.0 release build (x86_64 glibc)",
                "role": "ours",
                "class": "streaming",
                "machine": "zen2",
                "host": "xbabe0",
                "hardware": hw,
                "threads": 1,
                "parallel": "intra_op",
                "configuration": cfg_text,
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
                "n_busy_cores_reps": [1] * len(blocks),
                "label": "exploratory",
                "session": f"2026-12-10 xbabe0 R12 ({len(blocks)} blocks) paired isosyll v6.0.0",
                "source": f"docs/paper/data/raw/release_v60/timing_interleaved/block*/{arm}.json",
                "receipt_sha256": ssha,
                "wer_pct": round(100.0 * score["pooled_wer"], 4),
                "wer_clean_pct": round(100.0 * ds["dev-clean"]["wer"], 4),
                "wer_other_pct": round(100.0 * ds["dev-other"]["wer"], 4),
                "wer_source": f"{paired_rel.as_posix()} system_b (730/730 byte-identical in v6.0.0)",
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
                "session": f"2026-12-10 xbabe0 R12 ({len(blocks)} blocks) paired isosyll v6.0.0",
                "kwh_per_stream_year": round(_med(cj) * 8.76, 3),
                "energy_receipts": [f"{b}/{arm}.json" for b in blocks],
                "energy_note": (
                    f"median of core-clean blocks' core-register joules per audio-second (R12, {len(blocks)} blocks); "
                    "block-1 anchors (v3.1.0 live +LM, Zipformer INT8) verified within +-5% of R6"
                ),
            }
        )
        mid = min(clean, key=lambda i: (abs(joules[i] - _med(cj)), i))
        out.append(
            {
                "kind": "r7_energy",
                "id": stem,
                "protocol": protocol,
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
                "receipt": f"{blocks[mid]}/{arm}.json",
                "receipt_sha256": sha256_file(root / T_X86 / blocks[mid] / f"{arm}.json"),
            }
        )
    return out


def _mac_receipts_path(root: Path) -> Path | None:
    if (root / MAC_RECEIPTS).is_file():
        return root / MAC_RECEIPTS
    if (root / RESEARCH_MAC_8BLOCK).is_file():
        return root / RESEARCH_MAC_8BLOCK
    return None


def mac_summary(root: Path) -> dict[str, dict]:
    """Ingest Apple M3 Ultra 8-block AB/BA receipts (`receipts.jsonl` or `r11mac_8block_receipts.jsonl`).

    Energy is labelled strictly as 'Apple M3 Ultra, OS process-energy estimate' (`proc_pid_rusage`),
    never as core-MSR energy. Because `isosyll --json` includes per-utterance timings, `transcripts_sha256`
    is validated as a well-formed 64-hex digest with `rc == 0` while 730/730 text identity is checked by
    the text-only witness receipt.
    """
    path = _mac_receipts_path(root)
    if path is None:
        return {}
    by_block: dict[int, dict[str, dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if int(row.get("rc", 0)) != 0:
            raise PaperDataError(f"Mac M3 Ultra {row.get('arm')} block {row.get('block')}: non-zero rc={row.get('rc')}")
        sha = row.get("transcripts_sha256")
        if sha is not None and not _HEX64.match(str(sha)):
            raise PaperDataError(f"Mac M3 Ultra {row.get('arm')}: malformed transcripts_sha256={sha!r}")
        by_block.setdefault(int(row["block"]), {})[row["arm"]] = row
    if not by_block:
        return {}

    blocks_sorted = sorted(by_block)
    out: dict[str, dict] = {}
    for arm, (prefix, base_arm, eng_arm) in MAC_ARMS.items():
        paired_blocks = [b for b in blocks_sorted if arm in by_block[b] and base_arm in by_block[b]]
        if not paired_blocks:
            continue

        cpu_med = _med([float(by_block[b][arm]["cpu_mach_per_audio_s"]) for b in paired_blocks])
        e_mj_med = _med([float(by_block[b][arm]["energy_mJ_per_audio_s"]) for b in paired_blocks])
        rss_med = _med([float(by_block[b][arm]["max_phys_footprint_MB"]) for b in paired_blocks])
        base_e_mj = _med([float(by_block[b][base_arm]["energy_mJ_per_audio_s"]) for b in paired_blocks])
        base_rss = _med([float(by_block[b][base_arm]["max_phys_footprint_MB"]) for b in paired_blocks])

        vs_base = {
            "cpu_ratio": _med([by_block[b][arm]["cpu_mach_per_audio_s"] / by_block[b][base_arm]["cpu_mach_per_audio_s"] for b in paired_blocks]),
            "energy_ratio": _med([by_block[b][arm]["energy_mJ_per_audio_s"] / by_block[b][base_arm]["energy_mJ_per_audio_s"] for b in paired_blocks]),
            "rss_ratio": _med([by_block[b][arm]["max_phys_footprint_MB"] / by_block[b][base_arm]["max_phys_footprint_MB"] for b in paired_blocks]),
            "blocks": paired_blocks,
        }
        entry = {
            "arm": arm,
            "prefix": prefix,
            "energy_label": "Apple M3 Ultra, OS process-energy estimate",
            "n_blocks": len(paired_blocks),
            "cpu_mach_per_audio_s": cpu_med,
            "energy_mJ_per_audio_s": e_mj_med,
            "base_energy_mJ_per_audio_s": base_e_mj,
            "energy_j_per_audio_s": e_mj_med / 1000.0,
            "max_phys_footprint_MB": rss_med,
            "base_max_phys_footprint_MB": base_rss,
            "vs_shipped": vs_base,
            "source": str(path.relative_to(root)),
        }
        if eng_arm:
            eng_blocks = [b for b in paired_blocks if eng_arm in by_block[b]]
            if eng_blocks:
                entry["vs_engine_only"] = {
                    "cpu_ratio": _med([by_block[b][arm]["cpu_mach_per_audio_s"] / by_block[b][eng_arm]["cpu_mach_per_audio_s"] for b in eng_blocks]),
                    "energy_ratio": _med([by_block[b][arm]["energy_mJ_per_audio_s"] / by_block[b][eng_arm]["energy_mJ_per_audio_s"] for b in eng_blocks]),
                    "blocks": eng_blocks,
                }
        out[arm] = entry
    return out


def mac_live_shipped_summary(root: Path) -> dict | None:
    """Pool the 10 paired Mac M3 Ultra live blocks of the shipped allocator config (4 release + 6 diagnostic)."""
    p_rel = root / RESEARCH_MAC_REL4
    p_diag = root / RESEARCH_MAC_DIAG6
    if not (p_rel.is_file() and p_diag.is_file()):
        return None
    cpu_ratios, e_ratios, rss_ratios, rss_vals, base_rss_vals = [], [], [], [], []
    rel_e_mj, rel_base_e_mj = [], []
    for path, new_arm in ((p_rel, "rel-live"), (p_diag, "main-live-lc")):
        by_b: dict[int, dict[str, dict]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if int(r.get("rc", 0)) != 0:
                raise PaperDataError(f"{path.name}: non-zero rc={r.get('rc')}")
            by_b.setdefault(int(r["block"]), {})[r["arm"]] = r
        for b in sorted(by_b):
            if "v52-live" in by_b[b] and new_arm in by_b[b]:
                a, base = by_b[b][new_arm], by_b[b]["v52-live"]
                cpu_ratios.append(a["cpu_mach_per_audio_s"] / base["cpu_mach_per_audio_s"])
                e_ratios.append(a["energy_mJ_per_audio_s"] / base["energy_mJ_per_audio_s"])
                rss_ratios.append(a["max_phys_footprint_MB"] / base["max_phys_footprint_MB"])
                rss_vals.append(float(a["max_phys_footprint_MB"]))
                base_rss_vals.append(float(base["max_phys_footprint_MB"]))
                if path == p_rel:
                    rel_e_mj.append(float(a["energy_mJ_per_audio_s"]))
                    rel_base_e_mj.append(float(base["energy_mJ_per_audio_s"]))
    if not cpu_ratios:
        return None
    return {
        "n_blocks": len(cpu_ratios),
        "cpu_ratio": _med(cpu_ratios),
        "energy_ratio": _med(e_ratios),
        "rss_ratio": _med(rss_ratios),
        "max_phys_footprint_MB": _med(rss_vals),
        "base_max_phys_footprint_MB": _med(base_rss_vals),
        "rel_energy_mJ_per_audio_s": _med(rel_e_mj) if rel_e_mj else 0.0,
        "rel_base_energy_mJ_per_audio_s": _med(rel_base_e_mj) if rel_base_e_mj else 0.0,
        "energy_label": "Apple M3 Ultra, OS process-energy estimate",
        "source": f"{RESEARCH_MAC_REL4.as_posix()}; {RESEARCH_MAC_DIAG6.as_posix()}",
    }


def g10_parity_summary(root: Path) -> dict | None:
    """Read the H303 G10 cross-ISA 730/730 parity receipt."""
    p = root / RESEARCH_G10
    if not p.is_file():
        return None
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("verdict") != "PASS":
        raise PaperDataError(f"{RESEARCH_G10}: verdict is {doc.get('verdict')!r}, expected PASS")
    runs = 0
    targets: set[str] = set()
    utts = None
    for cfg, per_target in doc.get("results", {}).items():
        for tgt, rec in per_target.items():
            runs += 1
            targets.add(tgt)
            n = int(rec["n"])
            ident = int(rec["identical_to_glibc"])
            if ident != n:
                raise PaperDataError(f"{RESEARCH_G10} {cfg}/{tgt}: {ident}/{n} != 100%")
            utts = n
    return {
        "utts": utts or 730,
        "runs": runs,
        "targets": len(targets),
        "configs": len(doc.get("results", {})),
        "source": RESEARCH_G10.as_posix(),
    }


def _parse_pooled_md(path: Path) -> tuple[float, float] | None:
    if not path.is_file():
        return None
    a = b = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if "| A | **pooled** |" in line:
            a = float(line.split("|")[3].strip())
        elif "| B | **pooled** |" in line:
            b = float(line.split("|")[3].strip())
    return (a, b) if a is not None and b is not None else None


def zen2_paired_summary(root: Path) -> dict | None:
    """Read the committed Zen 2 paired release receipts (4-block final + 6-block live)."""
    p_fin = root / RESEARCH_X86_PAIRED
    p_live = root / RESEARCH_X86_LIVE6
    if not (p_fin.is_file() and p_live.is_file()):
        return None
    fin_by_b: dict[int, dict[str, tuple[float, float]]] = {}
    for line in p_fin.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 6 and parts[0].isdigit() and parts[2] == "final":
            blk, arm, user_s, sys_s, rss_kb = int(parts[0]), parts[1], float(parts[3]), float(parts[4]), float(parts[5])
            fin_by_b.setdefault(blk, {})[arm] = (user_s + sys_s, rss_kb / 1024.0)
    fin_ratios, fin_rss, base_fin_rss = [], [], []
    for b in sorted(fin_by_b):
        if "v52" in fin_by_b[b] and "v53" in fin_by_b[b]:
            fin_ratios.append(fin_by_b[b]["v53"][0] / fin_by_b[b]["v52"][0])
            fin_rss.append(fin_by_b[b]["v53"][1])
            base_fin_rss.append(fin_by_b[b]["v52"][1])
    live_by_b: dict[int, dict[str, tuple[float, float]]] = {}
    for line in p_live.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 5 and parts[0].isdigit():
            blk, arm, user_s, sys_s, rss_kb = int(parts[0]), parts[1], float(parts[2]), float(parts[3]), float(parts[4])
            live_by_b.setdefault(blk, {})[arm] = (user_s + sys_s, rss_kb / 1024.0)
    live_ratios, live_rss, base_live_rss = [], [], []
    for b in sorted(live_by_b):
        if "v52" in live_by_b[b] and "rel" in live_by_b[b]:
            live_ratios.append(live_by_b[b]["rel"][0] / live_by_b[b]["v52"][0])
            live_rss.append(live_by_b[b]["rel"][1])
            base_live_rss.append(live_by_b[b]["v52"][1])
    if not (fin_ratios and live_ratios):
        return None
    return {
        "final_n_blocks": len(fin_ratios),
        "final_cpu_ratio": _med(fin_ratios),
        "final_rss_mb": _med(fin_rss),
        "base_final_rss_mb": _med(base_fin_rss),
        "live_n_blocks": len(live_ratios),
        "live_cpu_ratio": _med(live_ratios),
        "live_rss_mb": _med(live_rss),
        "base_live_rss_mb": _med(base_live_rss),
        "source": f"{RESEARCH_X86_PAIRED.as_posix()}; {RESEARCH_X86_LIVE6.as_posix()}",
    }


def text(root: Path) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows(root))


def add_cost60(root: Path, rec) -> None:
    """Emit \\Vsix* macros for x86 R12 (when present), committed Zen 2 paired receipts, and Apple M3 Ultra receipts."""
    # 1. x86 R12 quiet-core receipts (when present under raw/release_v60/timing_interleaved/)
    r12_blocks = _blocks(root)
    if r12_blocks:
        rec.add(
            "VsixRtwelveBlocks",
            str(len(r12_blocks)),
            raw=len(r12_blocks),
            unit="blocks",
            label="exploratory",
            configuration="number of counterbalanced R12 full-panel blocks on quiet Zen 2 core 54",
            workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
            workload_digest=DIGEST,
            source="docs/paper/data/raw/release_v60/timing_interleaved/block*/v60eng-final-730.json",
        )
        ev_rows = rows(root, require_wer=False)
        for variant, prefix in (
            ("v60-final", "VsixFin"),
            ("v60-live", "VsixLive"),
            ("v60-final-ffnw4", "VsixFinFfn"),
            ("v60-final-i8", "VsixFinInt"),
            ("v60-live-w4", "VsixLiveWfour"),
        ):
            row = next((r for r in ev_rows if r.get("variant") == variant and r.get("cost")), None)
            if row is None:
                continue
            src = f"docs/paper/data/raw/release_v60/timing_interleaved/block*/{row['arm']}.json"
            for tag, key, what in (("VsShip", "vs_shipped", "published v5.2.0"), ("VsEng", "vs_engine_only", "v6 engine-only control")):
                if key not in row["cost"]:
                    continue
                c = row["cost"][key]
                for k, name, unit in (("cpu", "CpuPct", "CPU-s per audio-s"), ("energy", "EnergyPct", "core J per audio-s")):
                    pct = 100.0 * (c[k] - 1.0)
                    rec.add(
                        f"{prefix}{tag}{name}",
                        tex(_sg(pct, 1)),
                        raw=pct,
                        unit="%",
                        label="exploratory",
                        configuration=f"{variant} vs {what}: median within-block ratio of {unit} minus 1 (R12)",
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
                    configuration=f"{variant} vs {what}: median within-block CPU ratio (R12)",
                    workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
                    workload_digest=DIGEST,
                    source=src,
                )
                rec.add(
                    f"{prefix}{tag}EnergyX",
                    fmt(c["energy"], 2),
                    raw=c["energy"],
                    unit="ratio",
                    label="exploratory",
                    configuration=f"{variant} vs {what}: median within-block core energy ratio (R12)",
                    workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
                    workload_digest=DIGEST,
                    source=src,
                )

    # 2. Apple M3 Ultra 8-block AB/BA receipts (OS process-energy estimate)
    mac = mac_summary(root)
    if mac:
        for arm, m in mac.items():
            p = m["prefix"]
            vs = m["vs_shipped"]
            src = m["source"]
            rec.add(
                f"{p}CpuX",
                fmt(vs["cpu_ratio"], 3),
                raw=vs["cpu_ratio"],
                unit="ratio",
                label="exploratory",
                configuration=f"{arm} vs shipped v5.2.0 CPU ratio ({m['n_blocks']} AB/BA blocks, Apple M3 Ultra)",
                workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
                workload_digest=DIGEST,
                source=src,
            )
            rec.add(
                f"{p}EnergyX",
                fmt(vs["energy_ratio"], 3),
                raw=vs["energy_ratio"],
                unit="ratio",
                label="exploratory",
                configuration=f"{arm} vs shipped v5.2.0 energy ratio ({m['energy_label']}, {m['n_blocks']} AB/BA blocks)",
                workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
                workload_digest=DIGEST,
                source=src,
            )
            rec.add(
                f"{p}EnergyMj",
                fmt(m["energy_mJ_per_audio_s"], 1),
                raw=m["energy_mJ_per_audio_s"],
                unit="mJ/audio-s",
                label="exploratory",
                configuration=f"{arm} median energy ({m['energy_label']}, {m['n_blocks']} AB/BA blocks)",
                workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
                workload_digest=DIGEST,
                source=src,
            )
            rec.add(
                f"{p}BaseEnergyMj",
                fmt(m["base_energy_mJ_per_audio_s"], 1),
                raw=m["base_energy_mJ_per_audio_s"],
                unit="mJ/audio-s",
                label="exploratory",
                configuration=f"v5.2.0 baseline median energy paired with {arm} ({m['energy_label']}, {m['n_blocks']} AB/BA blocks)",
                workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
                workload_digest=DIGEST,
                source=src,
            )
            rec.add(
                f"{p}RssMb",
                fmt(m["max_phys_footprint_MB"], 0),
                raw=m["max_phys_footprint_MB"],
                unit="MB",
                label="exploratory",
                configuration=f"{arm} median peak phys_footprint ({m['n_blocks']} AB/BA blocks, Apple M3 Ultra)",
                workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
                workload_digest=DIGEST,
                source=src,
            )
            rec.add(
                f"{p}BaseRssMb",
                fmt(m["base_max_phys_footprint_MB"], 0),
                raw=m["base_max_phys_footprint_MB"],
                unit="MB",
                label="exploratory",
                configuration=f"v5.2.0 baseline median peak phys_footprint paired with {arm} ({m['n_blocks']} AB/BA blocks, Apple M3 Ultra)",
                workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
                workload_digest=DIGEST,
                source=src,
            )
            saved_mb = m["base_max_phys_footprint_MB"] - m["max_phys_footprint_MB"]
            rec.add(
                f"{p}RssSavedMb",
                fmt(saved_mb, 0),
                raw=saved_mb,
                unit="MB",
                label="exploratory",
                configuration=f"{arm} median peak phys_footprint saved vs v5.2.0 ({m['n_blocks']} AB/BA blocks, Apple M3 Ultra)",
                workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
                workload_digest=DIGEST,
                source=src,
            )
            rec.add(
                f"{p}Blocks",
                str(m["n_blocks"]),
                raw=m["n_blocks"],
                unit="blocks",
                label="exploratory",
                configuration=f"Apple M3 Ultra counterbalanced blocks for {arm}",
                workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
                workload_digest=DIGEST,
                source=src,
            )

    # 2b. Apple M3 Ultra 8-block analysis upper bounds (from r11mac_8block_analysis.json)
    p_ana = root / RESEARCH_MAC_ANALYSIS
    if p_ana.is_file():
        ana = json.loads(p_ana.read_text(encoding="utf-8"))
        fin_r = ana.get("ratios", {}).get("v60eng-final/v52-final", {})
        if "energy_mJ_per_audio_s" in fin_r:
            ub = float(fin_r["energy_mJ_per_audio_s"]["upper95"])
            rec.add(
                "VsixMacFinEnergyUb",
                fmt(ub, 3),
                raw=ub,
                unit="ratio",
                label="exploratory",
                configuration="v60eng-final vs v52-final one-sided 95% bootstrap upper bound on energy ratio (8 AB/BA blocks, Apple M3 Ultra)",
                workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
                workload_digest=DIGEST,
                source=RESEARCH_MAC_ANALYSIS.as_posix(),
            )

    # 3. Apple M3 Ultra shipped live allocator config (10 paired blocks: 4 release + 6 diagnostic)
    mlive = mac_live_shipped_summary(root)
    if mlive:
        src = mlive["source"]
        rec.add(
            "VsixMacLiveBlocks",
            str(mlive["n_blocks"]),
            raw=mlive["n_blocks"],
            unit="blocks",
            label="exploratory",
            configuration="Apple M3 Ultra paired live blocks for shipped allocator config (4 release + 6 diagnostic)",
            workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
            workload_digest=DIGEST,
            source=src,
        )
        rec.add(
            "VsixMacLiveEnergyX",
            fmt(mlive["energy_ratio"], 3),
            raw=mlive["energy_ratio"],
            unit="ratio",
            label="exploratory",
            configuration=f"v6.0.0 live vs v5.2.0 energy ratio ({mlive['energy_label']}, {mlive['n_blocks']} paired blocks)",
            workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
            workload_digest=DIGEST,
            source=src,
        )
        rec.add(
            "VsixMacLiveCpuX",
            fmt(mlive["cpu_ratio"], 3),
            raw=mlive["cpu_ratio"],
            unit="ratio",
            label="exploratory",
            configuration=f"v6.0.0 live vs v5.2.0 CPU ratio ({mlive['n_blocks']} paired blocks, Apple M3 Ultra)",
            workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
            workload_digest=DIGEST,
            source=src,
        )
        rec.add(
            "VsixMacLiveRssMb",
            fmt(mlive["max_phys_footprint_MB"], 0),
            raw=mlive["max_phys_footprint_MB"],
            unit="MB",
            label="exploratory",
            configuration=f"v6.0.0 live median peak phys_footprint ({mlive['n_blocks']} paired blocks, Apple M3 Ultra)",
            workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
            workload_digest=DIGEST,
            source=src,
        )
        rec.add(
            "VsixMacLiveBaseRssMb",
            fmt(mlive["base_max_phys_footprint_MB"], 0),
            raw=mlive["base_max_phys_footprint_MB"],
            unit="MB",
            label="exploratory",
            configuration=f"v5.2.0 live median peak phys_footprint ({mlive['n_blocks']} paired blocks, Apple M3 Ultra)",
            workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
            workload_digest=DIGEST,
            source=src,
        )
        rec.add(
            "VsixMacLiveEnergyMj",
            fmt(mlive["rel_energy_mJ_per_audio_s"], 1),
            raw=mlive["rel_energy_mJ_per_audio_s"],
            unit="mJ/audio-s",
            label="exploratory",
            configuration=f"v6.0.0 live median energy in release-binary run ({mlive['energy_label']})",
            workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
            workload_digest=DIGEST,
            source=RESEARCH_MAC_REL4.as_posix(),
        )
        rec.add(
            "VsixMacLiveBaseEnergyMj",
            fmt(mlive["rel_base_energy_mJ_per_audio_s"], 1),
            raw=mlive["rel_base_energy_mJ_per_audio_s"],
            unit="mJ/audio-s",
            label="exploratory",
            configuration=f"v5.2.0 live median energy in release-binary run ({mlive['energy_label']})",
            workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
            workload_digest=DIGEST,
            source=RESEARCH_MAC_REL4.as_posix(),
        )

    # 4. Zen 2 paired receipts (4-block final + 6-block live)
    zen = zen2_paired_summary(root)
    if zen:
        src = zen["source"]
        rec.add(
            "VsixZenFinBlocks",
            str(zen["final_n_blocks"]),
            raw=zen["final_n_blocks"],
            unit="blocks",
            label="exploratory",
            configuration="Zen 2 paired final blocks (v6.0.0 vs v5.2.0)",
            workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
            workload_digest=DIGEST,
            source=src,
        )
        rec.add(
            "VsixZenLiveBlocks",
            str(zen["live_n_blocks"]),
            raw=zen["live_n_blocks"],
            unit="blocks",
            label="exploratory",
            configuration="Zen 2 paired live blocks (v6.0.0 vs v5.2.0)",
            workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
            workload_digest=DIGEST,
            source=src,
        )
        rec.add(
            "VsixZenFinCpuX",
            fmt(zen["final_cpu_ratio"], 3),
            raw=zen["final_cpu_ratio"],
            unit="ratio",
            label="exploratory",
            configuration=f"v6.0.0 final vs v5.2.0 CPU ratio ({zen['final_n_blocks']} paired Zen 2 blocks)",
            workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
            workload_digest=DIGEST,
            source=src,
        )
        rec.add(
            "VsixZenFinRssMb",
            fmt(zen["final_rss_mb"], 0),
            raw=zen["final_rss_mb"],
            unit="MB",
            label="exploratory",
            configuration=f"v6.0.0 final median peak RSS ({zen['final_n_blocks']} paired Zen 2 blocks)",
            workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
            workload_digest=DIGEST,
            source=src,
        )
        rec.add(
            "VsixZenFinBaseRssMb",
            fmt(zen["base_final_rss_mb"], 0),
            raw=zen["base_final_rss_mb"],
            unit="MB",
            label="exploratory",
            configuration=f"v5.2.0 final median peak RSS ({zen['final_n_blocks']} paired Zen 2 blocks)",
            workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
            workload_digest=DIGEST,
            source=src,
        )
        rec.add(
            "VsixZenLiveCpuX",
            fmt(zen["live_cpu_ratio"], 3),
            raw=zen["live_cpu_ratio"],
            unit="ratio",
            label="exploratory",
            configuration=f"v6.0.0 live vs v5.2.0 CPU ratio ({zen['live_n_blocks']} paired Zen 2 blocks)",
            workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
            workload_digest=DIGEST,
            source=src,
        )
        rec.add(
            "VsixZenLiveRssMb",
            fmt(zen["live_rss_mb"], 0),
            raw=zen["live_rss_mb"],
            unit="MB",
            label="exploratory",
            configuration=f"v6.0.0 live median peak RSS ({zen['live_n_blocks']} paired Zen 2 blocks)",
            workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
            workload_digest=DIGEST,
            source=src,
        )

    # 5. H303 G10 cross-ISA parity (x86-64 glibc, x86-64 musl, aarch64 NEON)
    g10 = g10_parity_summary(root)
    if g10:
        src = g10["source"]
        rec.add(
            "VsixGtenUtts",
            str(g10["utts"]),
            raw=g10["utts"],
            unit="utterances",
            label="exploratory",
            configuration="H303 G10 cross-ISA byte-identical panel utterances",
            workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
            workload_digest=DIGEST,
            source=src,
        )
        rec.add(
            "VsixGtenRuns",
            str(g10["runs"]),
            raw=g10["runs"],
            unit="runs",
            label="exploratory",
            configuration="H303 G10 cross-ISA witness decodes (4 configs x 3 targets: glibc, musl, NEON)",
            workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
            workload_digest=DIGEST,
            source=src,
        )

    # 6. #198 Kaiser polyphase resampler paired WER reports (44.1 kHz final, 48 kHz live)
    for stem, rel, desc in (
        ("VsixResampFinFourFour", RESEARCH_RESAMP_44F, "44.1 kHz final"),
        ("VsixResampLiveFourEight", RESEARCH_RESAMP_48L, "48 kHz live"),
    ):
        pair = _parse_pooled_md(root / rel)
        if pair:
            wa, wb = pair
            rec.add(
                f"{stem}A",
                fmt(wa, 2),
                raw=wa,
                unit="% WER",
                label="exploratory",
                configuration=f"v5.2 resampler pooled panel WER ({desc})",
                workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
                workload_digest=DIGEST,
                source=rel.as_posix(),
            )
            rec.add(
                f"{stem}B",
                fmt(wb, 2),
                raw=wb,
                unit="% WER",
                label="exploratory",
                configuration=f"v6.0.0 Kaiser polyphase resampler pooled panel WER ({desc})",
                workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
                workload_digest=DIGEST,
                source=rel.as_posix(),
            )


    # 7. v5.0.0 speech-gated sleep summary (from committed release record docs/ultra/releases/v5.0.0.md)
    p_v50 = root / RELEASE_V50_DOC
    if p_v50.is_file():
        v50_txt = p_v50.read_text(encoding="utf-8")
        m_sil = re.search(r"\*\*Silence:\*\*.*?\*\*([−-]?\d+\.\d+)%\*\*", v50_txt)
        m_spa = re.search(r"\*\*Sparse speech:\*\*.*?\*\*([−-]?\d+\.\d+)%\*\*", v50_txt)
        m_wake = re.search(r"p95 = (\d+\.\d+) ms", v50_txt)
        if m_sil and m_spa and m_wake:
            sil_v = -abs(float(m_sil.group(1).replace("−", "-")))
            spa_v = -abs(float(m_spa.group(1).replace("−", "-")))
            wake_v = float(m_wake.group(1))
            src = RELEASE_V50_DOC.as_posix()
            rec.add(
                "VerFiveSleepSilencePct",
                tex(_sg(sil_v, 1)),
                raw=sil_v,
                unit="%",
                label="exploratory",
                configuration="v5.0.0 Sentinel0/Earshot speech-gated sleep app CPU energy change on silence (M4 Max, 30 paired runs)",
                workload="60 s silence windows, 5 counterbalanced AB/BA pairs",
                workload_digest="v5.0.0-m4max-sleep",
                source=src,
            )
            rec.add(
                "VerFiveSleepSparsePct",
                tex(_sg(spa_v, 1)),
                raw=spa_v,
                unit="%",
                label="exploratory",
                configuration="v5.0.0 Sentinel0/Earshot speech-gated sleep app CPU energy change on sparse speech (M4 Max, 30 paired runs)",
                workload="60 s sparse-speech windows, 5 counterbalanced AB/BA pairs",
                workload_digest="v5.0.0-m4max-sleep",
                source=src,
            )
            rec.add(
                "VerFiveWakeMs",
                fmt(wake_v, 1),
                raw=wake_v,
                unit="ms",
                label="exploratory",
                configuration="v5.0.0 added time to first meaningful partial on wake (p95, 20 paired witnesses)",
                workload="20 paired speech wake witnesses (M4 Max)",
                workload_digest="v5.0.0-m4max-sleep",
                source=src,
            )

    # 8. v6.1.0 8-block Apple M3 Ultra energy gate (r13mac_v61) and opt-in --vocab context biasing (H307)
    p_v61_mac = root / RESEARCH_V61_MAC
    if p_v61_mac.is_file():
        m61 = json.loads(p_v61_mac.read_text(encoding="utf-8"))
        src = RESEARCH_V61_MAC.as_posix()
        live61, fin61 = m61["modes"]["live"], m61["modes"]["final"]
        for key, val, raw, unit, desc in (
            ("VsixOneMacLiveEnergyX", fmt(live61["median_e_ratio"], 3), live61["median_e_ratio"], "ratio",
             "v6.1.0 live vs v6.0.0 Apple M3 Ultra OS process energy ratio (8 paired blocks)"),
            ("VsixOneMacLiveCpuX", fmt(live61["median_c_ratio"], 3), live61["median_c_ratio"], "ratio",
             "v6.1.0 live vs v6.0.0 Apple M3 Ultra CPU ratio (8 paired blocks)"),
            ("VsixOneMacLiveBlocks", str(live61["n_blocks"]), live61["n_blocks"], "blocks",
             "v6.1.0 live Apple M3 Ultra paired energy blocks"),
            ("VsixOneMacFinEnergyX", fmt(fin61["median_e_ratio"], 3), fin61["median_e_ratio"], "ratio",
             "v6.1.0 final vs v6.0.0 Apple M3 Ultra OS process energy ratio (8 paired blocks)"),
            ("VsixOneMacFinCpuX", fmt(fin61["median_c_ratio"], 3), fin61["median_c_ratio"], "ratio",
             "v6.1.0 final vs v6.0.0 Apple M3 Ultra CPU ratio (8 paired blocks)"),
            ("VsixOneMacFinBlocks", str(fin61["n_blocks"]), fin61["n_blocks"], "blocks",
             "v6.1.0 final Apple M3 Ultra paired energy blocks"),
        ):
            rec.add(
                key,
                val,
                raw=raw,
                unit=unit,
                label="exploratory",
                configuration=desc,
                workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
                workload_digest=DIGEST,
                source=src,
            )

    p_v61_voc = root / RESEARCH_V61_VOCAB
    if p_v61_voc.is_file():
        v61 = json.loads(p_v61_voc.read_text(encoding="utf-8"))
        src = RESEARCH_V61_VOCAB.as_posix()
        md = v61["comparison"]["macro_delta"]
        d_pp, lo_pp, hi_pp = 100.0 * md["delta"], 100.0 * md["lower"], 100.0 * md["upper"]
        a_wer, b_wer = 100.0 * md["observed_a"], 100.0 * md["observed_b"]
        for key, val, raw, unit, desc in (
            ("VsixOneVocabDelta", tex(_sg(d_pp, 2)), d_pp, "pp", "v6.1.0 --vocab live WER delta on realworld_dev/voxpopuli"),
            ("VsixOneVocabLo", tex(_sg(lo_pp, 2)), lo_pp, "pp", "v6.1.0 --vocab 95% lower bound on realworld_dev/voxpopuli"),
            ("VsixOneVocabHi", tex(_sg(hi_pp, 2)), hi_pp, "pp", "v6.1.0 --vocab 95% upper bound on realworld_dev/voxpopuli"),
            ("VsixOneVocabBaseWer", fmt(a_wer, 2), a_wer, "% WER", "v6.0.0 live WER on realworld_dev/voxpopuli (1,753 utt)"),
            ("VsixOneVocabBiasWer", fmt(b_wer, 2), b_wer, "% WER", "v6.1.0 --vocab live WER on realworld_dev/voxpopuli (1,753 utt)"),
        ):
            rec.add(
                key,
                val,
                raw=raw,
                unit=unit,
                label="exploratory",
                configuration=desc,
                workload="realworld_dev/voxpopuli (1,753 utt, 71 speakers)",
                workload_digest="2ecbdb449b2832510539c540477e8344c2e3dd62b81f32f8a82aeefdf48376ed",
                source=src,
            )

    # 9. v6.2.0 live end-of-file H261 reranking (H313) and 8-block dual-platform R14 energy
    p_v62_mac = root / RESEARCH_V62_DIR / "r14mac" / "analysis.json"
    if p_v62_mac.is_file():
        m62 = json.loads(p_v62_mac.read_text(encoding="utf-8"))
        src = (RESEARCH_V62_DIR / "r14mac" / "analysis.json").as_posix()
        l62, f62 = m62["live"], m62["final"]
        for key, val, raw, unit, desc in (
            ("VsixTwoMacLiveEnergyX", fmt(l62["energy_ratio_median"], 3), l62["energy_ratio_median"], "ratio",
             "v6.2.0 live vs v6.1.0 Apple M3 Ultra OS process energy ratio (8 paired blocks)"),
            ("VsixTwoMacLiveCpuX", fmt(l62["cpu_ratio_median"], 3), l62["cpu_ratio_median"], "ratio",
             "v6.2.0 live vs v6.1.0 Apple M3 Ultra CPU ratio (8 paired blocks)"),
            ("VsixTwoMacFinEnergyX", fmt(f62["energy_ratio_median"], 3), f62["energy_ratio_median"], "ratio",
             "v6.2.0 final vs v6.1.0 Apple M3 Ultra OS process energy ratio (8 paired blocks)"),
            ("VsixTwoMacLiveRssMb", fmt(l62["cand_rss_MB_median"], 0), l62["cand_rss_MB_median"], "MB",
             "v6.2.0 live Apple M3 Ultra peak physical footprint (MB)"),
            ("VsixTwoMacLiveBaseRssMb", fmt(l62["base_rss_MB_median"], 0), l62["base_rss_MB_median"], "MB",
             "v6.1.0 live Apple M3 Ultra peak physical footprint (MB)"),
            ("VsixTwoMacBlocks", str(l62["n_blocks"]), l62["n_blocks"], "blocks",
             "v6.2.0 Apple M3 Ultra R14 paired energy blocks"),
        ):
            rec.add(
                key,
                val,
                raw=raw,
                unit=unit,
                label="exploratory",
                configuration=desc,
                workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
                workload_digest=DIGEST,
                source=src,
            )

    p_v62_x86 = root / RESEARCH_V62_DIR / "r14x86"
    if (p_v62_x86 / "b1-r14-rc-live-730.json").is_file():
        src = (RESEARCH_V62_DIR / "r14x86" / "b1-r14-rc-live-730.json").as_posix()
        l_er, f_er, l_j, f_j, l_c, f_c = [], [], [], [], [], []
        for b in range(1, 9):
            bl = json.loads((p_v62_x86 / f"b{b}-r14-v610-live-730.json").read_text(encoding="utf-8"))
            rl = json.loads((p_v62_x86 / f"b{b}-r14-rc-live-730.json").read_text(encoding="utf-8"))
            bf = json.loads((p_v62_x86 / f"b{b}-r14-v610-final-730.json").read_text(encoding="utf-8"))
            rf = json.loads((p_v62_x86 / f"b{b}-r14-rc-final-730.json").read_text(encoding="utf-8"))
            l_er.append(rl["joules_per_audio_s"] / bl["joules_per_audio_s"])
            f_er.append(rf["joules_per_audio_s"] / bf["joules_per_audio_s"])
            l_j.append(rl["joules_per_audio_s"])
            f_j.append(rf["joules_per_audio_s"])
            l_c.append(rl["cpu_s_per_audio_s"])
            f_c.append(rf["cpu_s_per_audio_s"])
        for key, val, raw, unit, desc in (
            ("VsixTwoZenLiveEnergyX", fmt(_med(l_er), 3), _med(l_er), "ratio",
             "v6.2.0 live vs v6.1.0 Zen 2 core MSR energy ratio (8 rotated R14 blocks)"),
            ("VsixTwoZenFinEnergyX", fmt(_med(f_er), 3), _med(f_er), "ratio",
             "v6.2.0 final vs v6.1.0 Zen 2 core MSR energy ratio (8 rotated R14 blocks)"),
            ("VsixTwoZenLiveJ", fmt(_med(l_j), 3), _med(l_j), "J/audio-s",
             "v6.2.0 live Zen 2 idle-subtracted core energy (R14 8-block median)"),
            ("VsixTwoZenFinJ", fmt(_med(f_j), 3), _med(f_j), "J/audio-s",
             "v6.2.0 final Zen 2 idle-subtracted core energy (R14 8-block median)"),
            ("VsixTwoZenLiveSpeed", fmt(1.0 / _med(l_c), 1), 1.0 / _med(l_c), "xRT",
             "v6.2.0 live Zen 2 single-core speed (R14 8-block median)"),
            ("VsixTwoZenFinSpeed", fmt(1.0 / _med(f_c), 1), 1.0 / _med(f_c), "xRT",
             "v6.2.0 final Zen 2 single-core speed (R14 8-block median)"),
            ("VsixTwoZenBlocks", "8", 8, "blocks",
             "v6.2.0 Zen 2 R14 rotated energy blocks"),
        ):
            rec.add(
                key,
                val,
                raw=raw,
                unit=unit,
                label="exploratory",
                configuration=desc,
                workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
                workload_digest=DIGEST,
                source=src,
            )

    for fname, stem, wload, wdig in (
        ("zip-vs-v62-live.panel730.score.json", "VsixTwoPanelZip", "DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)", DIGEST),
        ("zip-vs-v62-live.c_half.score.json", "VsixTwoCZip", "LibriSpeech DEV C-half (2,785 utt, unselected)", "librispeech-dev-c-half"),
    ):
        pz = root / RAW / "versus" / "v620" / fname
        if not pz.is_file():
            continue
        md = json.loads(pz.read_text(encoding="utf-8"))["comparison"]["macro_delta"]
        for k, x in (("Delta", md["delta"]), ("Lo", md["lower"]), ("Hi", md["upper"])):
            rec.add(f"{stem}{k}", tex(_sg(100.0 * x, 2)), raw=100.0 * x, unit="pp", label="exploratory",
                    configuration=f"v6.2.0 live minus Zipformer INT8 macro WER ({k.lower()}), 10,000 speaker-clustered replicates, seed 20261122",
                    workload=wload, workload_digest=wdig,
                    source=(Path("docs/paper/data/raw/versus/v620") / fname).as_posix())

    ev62 = root / DATA / "evidence" / "xbabe0-v62-release.jsonl"
    if ev62.is_file():  # R14 anchors: admitted on 8-block medians (registered R13/R14 rule); block 1 recorded beside them
        r7 = next(json.loads(x) for x in ev62.read_text(encoding="utf-8").splitlines() if '"r7_energy"' in x)
        for arm, stem in (("anchor730-live", "Live"), ("anchor730-zip", "Zip")):
            an = r7["anchors"][arm]
            for key, raw, desc in ((f"VsixTwoAnchor{stem}MedPct", an["median_deviation_pct"], "8-block median"),
                                   (f"VsixTwoAnchor{stem}BlockOnePct", an["deviation_pct"][0], "block 1")):
                rec.add(key, tex(_sg(raw, 1)), raw=raw, unit="%", label="exploratory",
                        configuration=f"R14 {arm} deviation from R6 ({desc})",
                        workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)", workload_digest=DIGEST,
                        source="docs/paper/data/evidence/xbabe0-v62-release.jsonl kind=r7_energy anchors")

    ev41 = root / DATA / "evidence" / "xbabe0-v41-release.jsonl"
    if ev41.is_file():  # v6.2.0 `--no-live-rerank` = the unchanged v4.1.0 live decoder (R8 row), quoted beside the default
        lines = [json.loads(x) for x in ev41.read_text(encoding="utf-8").splitlines() if x.strip()]
        row = next(r for r in lines if r.get("id") == "v41-live-lm-zen2-t1" and "kind" not in r)
        en = next(r for r in lines if r.get("kind") == "r7_energy" and r.get("id") == "v41-live-lm-zen2-t1")
        for key, val, raw, unit, desc in (
            ("VsixTwoNoRerankSpeed", fmt(1.0 / row["cpu_s_per_audio_s"], 1), 1.0 / row["cpu_s_per_audio_s"], "xRT", "live --no-live-rerank (v4.1.0 live decoder) speed, R8"),
            ("VsixTwoNoRerankJ", fmt(en["energy_j_per_audio_s"], 3), en["energy_j_per_audio_s"], "J/audio-s", "live --no-live-rerank energy, R8"),
            ("VsixTwoNoRerankWer", fmt(row["wer_pct"], 2), row["wer_pct"], "% WER", "live --no-live-rerank pooled panel WER"),
            ("VsixTwoNoRerankRss", fmt(row["peak_rss_bytes"] / 1e6, 0), row["peak_rss_bytes"] / 1e6, "MB", "live --no-live-rerank peak RSS, R8"),
        ):
            rec.add(key, val, raw=raw, unit=unit, label="exploratory", configuration=desc,
                    workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)", workload_digest=DIGEST,
                    source="docs/paper/data/evidence/xbabe0-v41-release.jsonl id=v41-live-lm-zen2-t1")

    ev42 = root / DATA / "evidence" / "xbabe0-v42-release.jsonl"
    if ev42.is_file():  # v4.2.0's two-pass final (R9), kept in the release table beside the v6.x commit-only headline
        lines = [json.loads(x) for x in ev42.read_text(encoding="utf-8").splitlines() if x.strip()]
        row = next(r for r in lines if r.get("id") == "v42-final-zen2-t1" and "kind" not in r)
        en = next(r for r in lines if r.get("kind") == "r7_energy" and r.get("id") == "v42-final-zen2-t1")
        for key, val, raw, unit, desc in (
            ("VFourTwoRnineSpeed", fmt(1.0 / row["cpu_s_per_audio_s"], 1), 1.0 / row["cpu_s_per_audio_s"], "xRT", "v4.2.0 two-pass final speed, R9"),
            ("VFourTwoRnineJ", fmt(en["energy_j_per_audio_s"], 3), en["energy_j_per_audio_s"], "J/audio-s", "v4.2.0 two-pass final energy, R9"),
            ("VFourTwoRnineRss", fmt(row["peak_rss_bytes"] / 1e6, 0), row["peak_rss_bytes"] / 1e6, "MB", "v4.2.0 two-pass final peak RSS, R9"),
        ):
            rec.add(key, val, raw=raw, unit=unit, label="exploratory", configuration=desc,
                    workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)", workload_digest=DIGEST,
                    source="docs/paper/data/evidence/xbabe0-v42-release.jsonl id=v42-final-zen2-t1")

    p_v62_k4 = root / RESEARCH_V62_DIR / "k4.json"
    if p_v62_k4.is_file():
        k4 = json.loads(p_v62_k4.read_text(encoding="utf-8"))
        rss = k4["maxrss_kb"]["R"] / 1024.0
        rec.add(
            "VsixTwoLiveRss",
            fmt(rss, 0),
            raw=rss,
            unit="MB",
            label="exploratory",
            configuration="v6.2.0 live (rerank on) peak RSS, x86-64 Linux, 150 S-half files, --threads 1 (H313 K4)",
            workload="DEV S-half, 150 utt",
            workload_digest=DIGEST,
            source=(RESEARCH_V62_DIR / "k4.json").as_posix(),
        )

    p_v62_panel = root / RESEARCH_V62_DIR / "r14mac" / "panel730.v620_vs_v610.live.score.json"
    if p_v62_panel.is_file():
        p62 = json.loads(p_v62_panel.read_text(encoding="utf-8"))
        src = (RESEARCH_V62_DIR / "r14mac" / "panel730.v620_vs_v610.live.score.json").as_posix()
        sb = p62["system_b"]
        pd_ = p62["comparison"]["pooled_delta"]
        for key, val, raw, unit, desc in (
            ("VsixTwoPanelLiveWer", fmt(100.0 * sb["pooled_wer"], 2), 100.0 * sb["pooled_wer"], "% WER",
             "v6.2.0 live pooled WER on 730-utt DEV panel"),
            ("VsixTwoPanelLiveClean", fmt(100.0 * sb["datasets"]["dev-clean"]["wer"], 2),
             100.0 * sb["datasets"]["dev-clean"]["wer"], "% WER", "v6.2.0 live dev-clean WER on 730-utt DEV panel"),
            ("VsixTwoPanelLiveOther", fmt(100.0 * sb["datasets"]["dev-other"]["wer"], 2),
             100.0 * sb["datasets"]["dev-other"]["wer"], "% WER", "v6.2.0 live dev-other WER on 730-utt DEV panel"),
            ("VsixTwoPanelLiveDelta", tex(_sg(100.0 * pd_["delta"], 2)), 100.0 * pd_["delta"], "pp",
             "v6.2.0 vs v6.1.0 live pooled WER delta on 730-utt DEV panel"),
        ):
            rec.add(
                key,
                val,
                raw=raw,
                unit=unit,
                label="exploratory",
                configuration=desc,
                workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
                workload_digest=DIGEST,
                source=src,
            )

    for fname, prefix, wload, wdig in (
        ("full.live.R_vs_B.score.json", "VsixTwoFull", "LibriSpeech full DEV (5,567 utt)", "librispeech-full-dev"),
        ("c_half.live.R_vs_B.score.json", "VsixTwoC", "LibriSpeech DEV C-half (2,785 utt, unselected)", "librispeech-dev-c-half"),
        ("ami.live.R_vs_B.score.json", "VsixTwoAmi", "realworld_dev/ami (12,207 utt)", "realworld-dev-ami"),
        ("voxpopuli.live.R_vs_B.score.json", "VsixTwoVox", "realworld_dev/voxpopuli (1,753 utt)", "2ecbdb449b2832510539c540477e8344c2e3dd62b81f32f8a82aeefdf48376ed"),
    ):
        pf = root / RESEARCH_V62_DIR / fname
        if not pf.is_file():
            continue
        sc = json.loads(pf.read_text(encoding="utf-8"))
        src = (RESEARCH_V62_DIR / fname).as_posix()
        md = sc["comparison"]["macro_delta"]
        d_pp, lo_pp, hi_pp = 100.0 * md["delta"], 100.0 * md["lower"], 100.0 * md["upper"]
        wer_a = 100.0 * sc["system_a"]["pooled_wer"]
        wer_b = 100.0 * sc["system_b"]["pooled_wer"]
        for key, val, raw, unit, desc in (
            (f"{prefix}LiveBaseWer", fmt(wer_a, 2), wer_a, "% WER", f"v6.1.0 live pooled WER on {wload}"),
            (f"{prefix}LiveWer", fmt(wer_b, 2), wer_b, "% WER", f"v6.2.0 live pooled WER on {wload}"),
            (f"{prefix}LiveDelta", tex(_sg(d_pp, 2)), d_pp, "pp", f"v6.2.0 vs v6.1.0 live macro WER delta on {wload}"),
            (f"{prefix}LiveLo", tex(_sg(lo_pp, 2)), lo_pp, "pp", f"v6.2.0 live 95% lower bound on {wload}"),
            (f"{prefix}LiveHi", tex(_sg(hi_pp, 2)), hi_pp, "pp", f"v6.2.0 live 95% upper bound on {wload}"),
            *(((f"{prefix}LiveClean", fmt(100.0 * sc["system_b"]["datasets"]["dev-clean"]["wer"], 2),
                100.0 * sc["system_b"]["datasets"]["dev-clean"]["wer"], "% WER", f"v6.2.0 live dev-clean WER on {wload}"),
               (f"{prefix}LiveOther", fmt(100.0 * sc["system_b"]["datasets"]["dev-other"]["wer"], 2),
                100.0 * sc["system_b"]["datasets"]["dev-other"]["wer"], "% WER", f"v6.2.0 live dev-other WER on {wload}"))
              if prefix == "VsixTwoFull" else ()),
        ):
            rec.add(
                key,
                val,
                raw=raw,
                unit=unit,
                label="exploratory",
                configuration=desc,
                workload=wload,
                workload_digest=wdig,
                source=src,
            )


if __name__ == "__main__":
    from .common import REPO

    (REPO / DATA / "evidence" / "xbabe0-v60-release.jsonl").write_text(text(REPO), encoding="utf-8")
