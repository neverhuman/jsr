"""Tests for v6.2.0 R14 receipt ingestion (`tools.paper_data.v62_rows`)."""

from __future__ import annotations

import json
import shutil
import statistics
from pathlib import Path

import pytest

from tools.paper_data.common import DATA, REPO, PaperDataError
from tools.paper_data import v62_rows


def test_committed_evidence_matches_receipts() -> None:
    committed = (REPO / DATA / "evidence" / "xbabe0-v62-release.jsonl").read_text(encoding="utf-8")
    assert committed == v62_rows.text(REPO), "rerun `python -m tools.paper_data.v62_rows`"


def test_anchors_valid_on_registered_median_rule_and_block_one_recorded() -> None:
    an = v62_rows.anchors(REPO)
    for arm in ("anchor730-live", "anchor730-zip"):
        assert an[arm]["verdict"] == "VALID" and abs(an[arm]["median_deviation_pct"]) <= 5.0, arm
        assert len(an[arm]["deviation_pct"]) == 8
    # block 1's v3.1.0 live anchor is outside R8's single-block rule; it is recorded, not hidden
    assert an["anchor730-live"]["block1_within_5pct"] is False


def test_paired_ratios_are_medians_of_within_block_ratios() -> None:
    load = lambda b, a: json.loads((REPO / v62_rows.T / f"b{b}-r14-{a}.json").read_text(encoding="utf-8"))
    both = [b for b in v62_rows.BLOCKS if load(b, v62_rows.ARM)["clean_repetitions"]["core"] == 1
            and load(b, v62_rows.ZIP)["clean_repetitions"]["core"] == 1]
    speed = statistics.median(load(b, v62_rows.ZIP)["cpu_s_per_audio_s"] / load(b, v62_rows.ARM)["cpu_s_per_audio_s"] for b in both)
    cost = next(r for r in v62_rows.rows(REPO) if r.get("variant") == v62_rows.VARIANT)
    assert abs(cost["paired_vs_anchor"]["speed"] - speed) < 1e-4
    assert round(cost["wer_pct"], 2) == 4.58 and round(cost["wer_clean_pct"], 2) == 2.74
    assert cost["core_clean_blocks"] and len(both) >= 6


def test_void_anchor_median_refuses_row(tmp_path: Path) -> None:
    root = tmp_path
    shutil.copytree(REPO / v62_rows.T, root / v62_rows.T)
    shutil.copytree(REPO / v62_rows.VS, root / v62_rows.VS)
    for b in v62_rows.BLOCKS:
        p = root / v62_rows.T / f"b{b}-r14-anchor730-zip.json"
        rec = json.loads(p.read_text(encoding="utf-8"))
        rec["joules_per_audio_s"] *= 1.2
        p.write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(PaperDataError, match="void"):
        v62_rows.rows(root)


def test_final_row_requires_text_identical_to_v420_final(tmp_path: Path) -> None:
    mine, ref = v62_rows.ARMS["rc-final-730"][4]
    for src in (v62_rows.T, v62_rows.VS, ref.parent):
        shutil.copytree(REPO / src, tmp_path / src, dirs_exist_ok=True)
    lines = (tmp_path / mine).read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first["hyp"] += " EXTRA"
    (tmp_path / mine).write_text("\n".join([json.dumps(first), *lines[1:]]) + "\n", encoding="utf-8")
    with pytest.raises(PaperDataError, match="729/730"):
        v62_rows.rows(tmp_path)
    final = next(r for r in v62_rows.rows(REPO) if r.get("variant") == "v62-final")
    assert round(1.0 / final["cpu_s_per_audio_s"], 1) == 26.9 and round(final["wer_clean_pct"], 2) == 2.63
