"""Unit tests for v6.0.0 R11 receipt ingestion (`tools/paper_data/v60_rows.py`)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.paper_data.common import PaperDataError
from tools.paper_data.records import Records
from tools.paper_data.v60_rows import add_cost60, anchors, rows


def _write_arm(root: Path, block: str, arm: str, cpu: float, j: float, rss: int, clean: bool = True) -> None:
    p = root / "docs/paper/data/raw/release_v60/timing_interleaved" / block / f"{arm}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema": "jsr.energy-bench/v1",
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


def _seed_r11(root: Path, *, anchor_live_b1: float = 0.330) -> None:
    for bi, b in enumerate(("block1", "block2", "block3")):
        _write_arm(root, b, "anchor730-live", 0.032, anchor_live_b1 if bi == 0 else 0.331, 115_000_000)
        _write_arm(root, b, "anchor730-zip", 0.071, 0.578, 155_000_000)
        _write_arm(root, b, "v52-final-730", 0.068, 0.720, 451_000_000)
        _write_arm(root, b, "v60eng-final-730", 0.038, 0.405, 440_000_000)
        _write_arm(root, b, "v60s20-final-730", 0.037, 0.390, 410_000_000)
        _write_arm(root, b, "v52-live-730", 0.032, 0.331, 309_000_000)
        _write_arm(root, b, "v60eng-live-730", 0.031, 0.320, 305_000_000)
        _write_arm(root, b, "v60w4-live-730", 0.020, 0.210, 298_000_000)
    _write_wer(root, "zip-vs-v60-final.panel730.score.json", 0.0402, 0.0248, 0.0620)
    _write_wer(root, "zip-vs-v60-live.panel730.score.json", 0.0488, 0.0290, 0.0760)


def test_v60_rows_valid_r11_ingestion_and_macros(tmp_path: Path):
    _seed_r11(tmp_path)
    chk = anchors(tmp_path)
    assert chk["anchor730-live"]["verdict"] == "VALID"
    assert chk["anchor730-zip"]["verdict"] == "VALID"

    ev = rows(tmp_path)
    assert len(ev) == 6  # 3 rows (main, energy, r7_energy) x 2 arms (final + live)
    fin = next(r for r in ev if r.get("variant") == "v60-final")
    assert fin["wer_pct"] == pytest.approx(4.02)
    assert fin["wer_clean_pct"] == pytest.approx(2.48)
    assert fin["cost"]["vs_shipped"]["cpu"] == pytest.approx(0.037 / 0.068)
    assert fin["cost"]["vs_shipped"]["energy"] == pytest.approx(0.390 / 0.720)

    rec = Records()
    add_cost60(tmp_path, rec)
    assert "VsixFinVsShipCpuPct" in rec.rows
    assert "VsixFinVsShipEnergyPct" in rec.rows
    assert "VsixLiveVsShipCpuPct" in rec.rows


def test_v60_rows_rejects_void_anchor(tmp_path: Path):
    _seed_r11(tmp_path, anchor_live_b1=0.400)  # +22% off R6 -> VOID
    with pytest.raises(PaperDataError, match="R11 campaign is void"):
        rows(tmp_path)
