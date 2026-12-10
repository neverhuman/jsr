"""Unit tests for v6.0.0 R12 x86 + Apple M3 Ultra 8-block receipt ingestion (`v60_rows.py`)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.paper_data.common import PaperDataError
from tools.paper_data.records import Records
from tools.paper_data.v60_rows import add_cost60, anchors, mac_summary, rows


def _write_arm(root: Path, block: str, arm: str, cpu: float, j: float, rss: int, clean: bool = True) -> None:
    p = root / "docs/paper/data/raw/release_v60/timing_interleaved" / block / f"{arm}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema": "jsr.energy-bench/v1",
        "host": {"cpu": "AMD Ryzen Threadripper PRO 3995WX", "pinned_core": "CPU 16"},
        "cpu_s_per_audio_s": cpu,
        "joules_per_audio_s": j,
        "clean_repetitions": {"core": 1 if clean else 0},
        "flags": [] if clean else ["core_unclean"],
        "reps": [
            {
                "wall_seconds": cpu * 5259.5599375,
                "peak_rss_bytes": rss,
                "core": {"joules_per_cpu_s": j / cpu},
            }
        ],
    }
    p.write_text(json.dumps(doc), encoding="utf-8")


def _write_wer(root: Path, fname: str, pooled: float, clean: float, other: float) -> None:
    p = root / "docs/paper/data/raw/versus/v600" / fname
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "system_b": {
            "utterances": 730,
            "pooled_wer": pooled,
            "datasets": {
                "dev-clean": {"wer": clean},
                "dev-other": {"wer": other},
            },
        }
    }
    p.write_text(json.dumps(doc), encoding="utf-8")


def _seed_r12_x86(root: Path, *, n_blocks: int = 8, anchor_live_b1: float = 0.330) -> None:
    for bi in range(n_blocks):
        b = f"block{bi + 1}"
        _write_arm(root, b, "anchor730-live", 0.032, anchor_live_b1 if bi == 0 else 0.331, 115_000_000)
        _write_arm(root, b, "anchor730-zip", 0.071, 0.578, 155_000_000)
        _write_arm(root, b, "v52-final-730", 0.068, 0.720, 414_000_000)
        _write_arm(root, b, "v60eng-final-730", 0.038, 0.405, 397_000_000)
        _write_arm(root, b, "v60s20-final-730", 0.039, 0.410, 405_000_000)
        _write_arm(root, b, "v60s20i8-final-730", 0.040, 0.420, 407_000_000)
        _write_arm(root, b, "v52-live-730", 0.032, 0.331, 309_000_000)
        _write_arm(root, b, "v60eng-live-730", 0.031, 0.320, 305_000_000)
        _write_arm(root, b, "v60w4-live-730", 0.020, 0.210, 298_000_000)
    _write_wer(root, "zip-vs-v60-final.panel730.score.json", 0.0415, 0.0272, 0.0619)
    _write_wer(root, "zip-vs-v60-final-i8.panel730.score.json", 0.0414, 0.0262, 0.0631)
    _write_wer(root, "zip-vs-v60-live.panel730.score.json", 0.0488, 0.0290, 0.0760)


def _seed_mac_8block(root: Path) -> None:
    p = root / "docs/paper/data/raw/release_v60/mac_m3ultra/receipts.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for b in range(1, 9):
        for arm, cpu, mj, rss, sha in (
            ("v52-final", 0.040, 260.0, 658.0, "aaa"),
            ("v60eng-final", 0.023, 150.0, 454.0, "aaa"),
            ("v60s20ffn-final", 0.029, 188.0, 505.0, "bbb"),
            ("v60s20i8-final", 0.030, 195.0, 520.0, "ccc"),
            ("v52-live", 0.018, 120.0, 350.0, "ddd"),
            ("v60eng-live", 0.018, 118.0, 340.0, "ddd"),
            ("v60w4-live", 0.017, 114.0, 320.0, "eee"),
        ):
            lines.append(
                json.dumps(
                    {
                        "block": b,
                        "arm": arm,
                        "wall_s": cpu * 5259.56,
                        "audio_s": 5259.56,
                        "cpu_mach_per_audio_s": cpu,
                        "energy_mJ_per_audio_s": mj,
                        "max_phys_footprint_MB": rss,
                        "transcripts_sha256": sha,
                    }
                )
            )
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_v60_rows_r12_x86_and_mac_8block(tmp_path: Path):
    _seed_r12_x86(tmp_path, n_blocks=8)
    _seed_mac_8block(tmp_path)

    chk = anchors(tmp_path)
    assert chk["anchor730-live"]["verdict"] == "VALID"
    assert len(chk["anchor730-live"]["blocks"]) == 8

    ev = rows(tmp_path)
    assert len(ev) == 9  # 3 arms x 3 rows each
    fin = next(r for r in ev if r.get("variant") == "v60-final-ffnw4")
    assert "AMD Ryzen Threadripper PRO 3995WX" in fin["hardware"]
    assert fin["wer_pct"] == pytest.approx(4.15)
    assert fin["cost"]["vs_shipped"]["cpu"] == pytest.approx(0.039 / 0.068)

    mac = mac_summary(tmp_path)
    assert mac["v60s20ffn-final"]["energy_label"] == "Apple M3 Ultra, OS process-energy estimate"
    assert mac["v60s20ffn-final"]["n_blocks"] == 8
    assert mac["v60s20ffn-final"]["vs_shipped"]["cpu_ratio"] == pytest.approx(0.029 / 0.040)

    rec = Records()
    add_cost60(tmp_path, rec)
    assert "VsixFinFfnVsShipCpuPct" in rec.rows
    assert "VsixFinIntVsShipCpuPct" in rec.rows
    assert "VsixLiveVsShipCpuPct" in rec.rows
    assert "VsixMacFinFfnCpuX" in rec.rows
    assert "VsixMacFinFfnEnergyX" in rec.rows
    assert "VsixMacFinFfnRssMb" in rec.rows


def test_v60_rows_rejects_void_x86_anchor(tmp_path: Path):
    _seed_r12_x86(tmp_path, n_blocks=8, anchor_live_b1=0.400)
    with pytest.raises(PaperDataError, match="R12 x86 campaign is void"):
        rows(tmp_path)
