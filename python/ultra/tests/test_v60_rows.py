"""Tests for v6.0.0 receipt ingestion (`tools.paper_data.v60_rows`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.paper_data.common import DATA, REPO, PaperDataError
from tools.paper_data.records import Records
from tools.paper_data.v60_rows import (
    add_cost60,
    mac_live_shipped_summary,
    mac_summary,
    rows,
    zen2_paired_summary,
)


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _bench_rec(cpu_s: float, j_s: float, rss: int, *, clean: int = 1, core: str = "CPU 54") -> dict:
    return {
        "host": {"cpu": "AMD Ryzen Threadripper PRO 3995WX", "pinned_core": core},
        "cpu_s_per_audio_s": cpu_s,
        "joules_per_audio_s": j_s,
        "clean_repetitions": {"core": clean},
        "flags": [],
        "reps": [
            {
                "wall_seconds": cpu_s * 5259.5599375,
                "peak_rss_bytes": rss,
                "core": {"joules_per_cpu_s": j_s / cpu_s},
            }
        ],
    }


def _score_rec(clean_wer: float, other_wer: float) -> dict:
    pooled = (clean_wer * 27632 + other_wer * 24564) / (27632 + 24564)
    return {
        "system_b": {
            "utterances": 730,
            "pooled_wer": pooled,
            "datasets": {
                "dev-clean": {"wer": clean_wer},
                "dev-other": {"wer": other_wer},
            },
        }
    }


def test_v60_rows_ingests_shipped_r12_arms_and_rejects_anchor_void(tmp_path: Path):
    root = tmp_path / "repo"
    # Shipped v6.0.0 arms reuse verified 730/730 byte-identical v4.2.0 / v4.1.0 paired WER files
    _write_json(root / DATA / "raw/versus/v420/zip-vs-v42-final.panel730.score.json", _score_rec(0.0263, 0.0654))
    _write_json(root / DATA / "raw/versus/v410/zip-vs-v41-live.panel730.score.json", _score_rec(0.0308, 0.0750))

    tdir = root / DATA / "raw/release_v60/timing_interleaved"
    for b in range(1, 9):
        bdir = tdir / f"block{b}"
        _write_json(bdir / "anchor730-live.json", _bench_rec(0.032, 0.330, 310_000_000))
        _write_json(bdir / "anchor730-zip.json", _bench_rec(0.071, 0.575, 420_000_000))
        _write_json(bdir / "v52-final-730.json", _bench_rec(0.068, 0.721, 442_000_000))
        _write_json(bdir / "v60eng-final-730.json", _bench_rec(0.038, 0.402, 416_000_000))
        _write_json(bdir / "v52-live-730.json", _bench_rec(0.032, 0.331, 323_000_000))
        _write_json(bdir / "v60eng-live-730.json", _bench_rec(0.0318, 0.330, 321_000_000))

    ev = rows(root)
    cost_rows = [r for r in ev if r.get("kind") is None]
    variants = {r["variant"]: r for r in cost_rows}
    assert set(variants) == {"v60-final", "v60-live"}
    assert variants["v60-final"]["wer_clean_pct"] == pytest.approx(2.63, abs=0.01)
    assert variants["v60-final"]["cost"]["vs_shipped"]["energy"] == pytest.approx(0.402 / 0.721, abs=1e-4)
    assert variants["v60-live"]["cost"]["vs_shipped"]["cpu"] == pytest.approx(0.0318 / 0.032, abs=1e-4)
    assert "CPU 54" in variants["v60-final"]["hardware"]

    rec = Records()
    add_cost60(root, rec)
    assert "VsixFinVsShipEnergyX" in rec.rows
    assert rec.rows["VsixFinVsShipEnergyX"]["value"] == "0.56"

    # Anchor outside +-5% must fail closed (VOID)
    _write_json(tdir / "block1" / "anchor730-zip.json", _bench_rec(0.090, 0.690, 420_000_000))
    with pytest.raises(PaperDataError, match="void"):
        rows(root)


def test_v60_rows_ingests_committed_release_v60_mac_and_zen2_receipts():
    mac = mac_summary(REPO)
    assert "v60eng-final" in mac
    fin = mac["v60eng-final"]
    assert fin["energy_label"] == "Apple M3 Ultra, OS process-energy estimate"
    assert fin["n_blocks"] == 8
    assert fin["vs_shipped"]["energy_ratio"] == pytest.approx(0.559, abs=0.005)
    assert fin["max_phys_footprint_MB"] == pytest.approx(446.65, abs=1.0)

    mlive = mac_live_shipped_summary(REPO)
    assert mlive is not None
    assert mlive["n_blocks"] == 10
    assert mlive["energy_ratio"] == pytest.approx(0.999, abs=0.005)
    assert mlive["cpu_ratio"] == pytest.approx(0.998, abs=0.005)

    zen = zen2_paired_summary(REPO)
    assert zen is not None
    assert zen["final_n_blocks"] == 4
    assert zen["final_cpu_ratio"] == pytest.approx(0.558, abs=0.01)
    assert zen["live_n_blocks"] == 6
    assert zen["live_cpu_ratio"] == pytest.approx(0.995, abs=0.01)

    rec = Records()
    add_cost60(REPO, rec)
    assert rec.rows["VsixMacFinEnergyX"]["value"] == "0.559"
    assert rec.rows["VsixMacFinRssMb"]["value"] == "447"
    assert rec.rows["VsixMacLiveEnergyX"]["value"] == "0.999"
    assert rec.rows["VsixZenFinCpuX"]["value"] == "0.558"
    assert rec.rows["VsixZenLiveCpuX"]["value"] == "0.995"
