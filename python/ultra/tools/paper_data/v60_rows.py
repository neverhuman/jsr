"""Evidence rows of the Isosyll v6.0.0 live and final passes from R12 x86 and Mac M3 Ultra campaigns.

Supports two receipt layouts under `docs/paper/data/raw/release_v60/`:
  1. x86-64 quiet-core interleaved blocks (`timing_interleaved/block{1..N}/<arm>.json`, schema
     `jsr.energy-bench/v1`, N >= 3 for provisional R11 or N >= 8 for release R12):
     - Block-1 anchors (`anchor730-live`, `anchor730-zip`) must land within +-5% of R6 and be core-clean.
     - CPU and wall time are medians across all blocks; core energy (idle-subtracted AMD core MSR)
       and peak RSS use core-clean blocks only.
  2. Apple Silicon M3 Ultra 8-block AB/BA campaign (`mac_m3ultra/receipts.jsonl`):
     - Per-process kernel energy (`ri_energy_nj` -> `energy_mJ_per_audio_s`), labelled strictly as
       "Apple M3 Ultra, OS process-energy estimate" (never core-MSR energy).
     - Paired ratios are medians of within-block ratios over all counterbalanced blocks.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from .common import DATA, RAW, PaperDataError, fmt, sha256_file
from .words import signed as _sg, tex

R = RAW / "release_v60"
T_X86 = R / "timing_interleaved"
MAC_RECEIPTS = R / "mac_m3ultra" / "receipts.jsonl"
VS = RAW / "versus" / "v600"

AUDIO_S = 5259.5599375
DIGEST = "010aa985e8c677d4daf43561dd9600d1ad27429494e88b74c177825a8cbc3963"
STANDARD_HTK_FBANK_SHA256 = "a6215a2153a395aade579c42ba01beb61561da1fb506a0abb7c63ed65adc6439"
ANCHOR_R6 = {"anchor730-live": 0.328, "anchor730-zip": 0.573}
ANCHOR_TOL = 0.05
ZIP = "anchor730-zip"

# x86 R12 arm -> (variant, system, base_desc, paired_wer_json, baseline_arm, eng_only_arm, default_artifact_bytes)
X86_ARMS = {
    "v60s20-final-730": (
        "v60-final-ffnw4",
        "Isosyll v6.0.0 (final, FFN-W4)",
        "isosyll v6.0.0 final: S-20 mixed FFN-W4+INT8 + W0.1 commit-only pass c32 B16/gated-B48 with M5 LM, LODR, H261 rerank",
        "zip-vs-v60-final.panel730.score.json",
        "v52-final-730",
        "v60eng-final-730",
        47_000_000,
    ),
    "v60s20i8-final-730": (
        "v60-final-i8",
        "Isosyll v6.0.0 (final, INT8)",
        "isosyll v6.0.0 final: S-20 INT8 + W0.1 commit-only pass c32 B16/gated-B48 with M5 LM, LODR, H261 rerank",
        "zip-vs-v60-final-i8.panel730.score.json",
        "v52-final-730",
        "v60eng-final-730",
        74_000_000,
    ),
    "v60w4-live-730": (
        "v60-live",
        "Isosyll v6.0.0 (live, 160 ms +LM)",
        "isosyll v6.0.0 live: S-16 mixed W4+INT8, 160 ms chunk, beam 12, compact M5 live LM, slimmed W4 oracles",
        "zip-vs-v60-live.panel730.score.json",
        "v52-live-730",
        "v60eng-live-730",
        30_500_000,
    ),
}

# Mac M3 Ultra 8-block arm -> (macro_prefix, baseline_arm, eng_only_arm)
MAC_ARMS = {
    "v60s20ffn-final": ("VsixMacFinFfn", "v52-final", "v60eng-final"),
    "v60s20i8-final": ("VsixMacFinInt", "v52-final", "v60eng-final"),
    "v60eng-final": ("VsixMacEngFin", "v52-final", None),
    "v60w4-live": ("VsixMacLive", "v52-live", "v60eng-live"),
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
    return "x86-64 quiet pinned core (see receipt)"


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
    """Ingest x86 R12 quiet-core blocks (if present) into evidence v2 rows."""
    blocks = _blocks(root)
    if not blocks:
        raise PaperDataError(f"no x86 timing blocks under {T_X86}")
    check = anchors(root)
    void = [a for a, c in check.items() if c["verdict"] != "VALID"]
    if void:
        raise PaperDataError(f"R12 x86 campaign is void: anchors outside +-5% of R6 or core-unclean: {void}")
    zrecs = [_load(root, T_X86 / b / f"{ZIP}.json") for b in blocks]
    protocol = f"R12 ({len(blocks)} blocks)" if len(blocks) >= 8 else f"R11 ({len(blocks)} blocks)"
    out: list[dict] = []
    for arm, (variant, system, base_desc, paired, base_arm, eng_arm, art_bytes) in X86_ARMS.items():
        if not (root / T_X86 / blocks[0] / f"{arm}.json").is_file():
            continue
        wer_path = root / VS / paired
        if not wer_path.is_file():
            if require_wer:
                raise PaperDataError(f"{protocol} {arm}: missing paired WER receipt {VS / paired}")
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

        score = _load(root, VS / paired)["system_b"]
        if score["utterances"] != 730:
            raise PaperDataError(f"{paired}: expected 730 utterances, got {score['utterances']}")
        ds = score["datasets"]
        stem = f"{variant}-zen2-t1"
        ssha = sha256_file(root / T_X86 / blocks[0] / f"{arm}.json")
        hw = _hardware_from_receipt(recs[0])
        cfg_text = _describe_config(base_desc, (arch_paths or {}).get(arm))

        cost_map = {
            "vs_shipped": _paired_x86_cost(root, blocks, recs, base_arm, arm),
            "vs_engine_only": _paired_x86_cost(root, blocks, recs, eng_arm, arm),
        }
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
                "session": f"2026-12-10 xbabe0 {protocol} paired isosyll v6.0.0",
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
                "session": f"2026-12-10 xbabe0 {protocol} paired isosyll v6.0.0",
                "kwh_per_stream_year": round(_med(cj) * 8.76, 3),
                "energy_receipts": [f"{b}/{arm}.json" for b in blocks],
                "energy_note": (
                    f"median of core-clean blocks' core-register joules per audio-second ({protocol}); "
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


def mac_summary(root: Path) -> dict[str, dict]:
    """Ingest Apple M3 Ultra 8-block AB/BA `mac_m3ultra/receipts.jsonl`.

    Energy is labelled strictly as 'Apple M3 Ultra, OS process-energy estimate' (`ri_energy_nj`),
    never as core-MSR energy.
    """
    path = root / MAC_RECEIPTS
    if not path.is_file():
        return {}
    by_block: dict[int, dict[str, dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        by_block.setdefault(int(row["block"]), {})[row["arm"]] = row
    if not by_block:
        return {}

    blocks_sorted = sorted(by_block)
    out: dict[str, dict] = {}
    for arm, (prefix, base_arm, eng_arm) in MAC_ARMS.items():
        paired_blocks = [b for b in blocks_sorted if arm in by_block[b] and base_arm in by_block[b]]
        if not paired_blocks:
            continue
        # Verify deterministic transcript sha across blocks for this arm
        shas = {by_block[b][arm].get("transcripts_sha256") for b in paired_blocks if by_block[b][arm].get("transcripts_sha256")}
        if len(shas) > 1:
            raise PaperDataError(f"Mac M3 Ultra {arm}: non-deterministic transcripts across blocks: {sorted(shas)}")

        cpu_med = _med([float(by_block[b][arm]["cpu_mach_per_audio_s"]) for b in paired_blocks])
        e_mj_med = _med([float(by_block[b][arm]["energy_mJ_per_audio_s"]) for b in paired_blocks])
        rss_med = _med([float(by_block[b][arm]["max_phys_footprint_MB"]) for b in paired_blocks])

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
            "xrt_median": 1.0 / cpu_med,
            "energy_mJ_per_audio_s": e_mj_med,
            "energy_j_per_audio_s": e_mj_med / 1000.0,
            "max_phys_footprint_MB": rss_med,
            "vs_shipped": vs_base,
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


def text(root: Path) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows(root))


def add_cost60(root: Path, rec) -> None:
    """Emit \\Vsix* macros for x86 R12 (when present) and Apple M3 Ultra 8-block receipts (when present)."""
    # 1. x86 R12 quiet-core receipts
    if _blocks(root):
        ev_rows = rows(root, require_wer=False)
        for variant, prefix in (("v60-final-ffnw4", "VsixFinFfn"), ("v60-final-i8", "VsixFinInt"), ("v60-live", "VsixLive")):
            row = next((r for r in ev_rows if r.get("variant") == variant and "cost" in r), None)
            if row is None:
                continue
            src = f"docs/paper/data/raw/release_v60/timing_interleaved/block*/{row['arm']}.json"
            for tag, key, what in (("VsShip", "vs_shipped", "published v5.2.0"), ("VsEng", "vs_engine_only", "v6 engine-only control")):
                c = row["cost"][key]
                for k, name, unit in (("cpu", "CpuPct", "CPU-s per audio-s"), ("energy", "EnergyPct", "core J per audio-s")):
                    pct = 100.0 * (c[k] - 1.0)
                    rec.add(
                        f"{prefix}{tag}{name}",
                        tex(_sg(pct, 1)),
                        raw=pct,
                        unit="%",
                        label="exploratory",
                        configuration=f"{variant} vs {what}: median within-block ratio of {unit} minus 1",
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
                    configuration=f"{variant} vs {what}: median within-block CPU ratio",
                    workload="DEV selection panel, 730 utt (400 dev-clean + 330 dev-other)",
                    workload_digest=DIGEST,
                    source=src,
                )

    # 2. Apple M3 Ultra 8-block AB/BA receipts (OS process-energy estimate)
    mac = mac_summary(root)
    if mac:
        src = "docs/paper/data/raw/release_v60/mac_m3ultra/receipts.jsonl"
        for arm, m in mac.items():
            p = m["prefix"]
            vs = m["vs_shipped"]
            rec.add(
                f"{p}CpuX",
                fmt(vs["cpu_ratio"], 2),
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
                fmt(vs["energy_ratio"], 2),
                raw=vs["energy_ratio"],
                unit="ratio",
                label="exploratory",
                configuration=f"{arm} vs shipped v5.2.0 energy ratio ({m['energy_label']}, {m['n_blocks']} AB/BA blocks)",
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


if __name__ == "__main__":
    from .common import REPO

    (REPO / DATA / "evidence" / "xbabe0-v60-release.jsonl").write_text(text(REPO), encoding="utf-8")
