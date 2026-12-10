"""Unit tests for v6 2-family multi-teacher consensus relabeler (`tools/consensus_relabel.py`)."""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tools.consensus_relabel import (  # noqa: E402
    check_split_safe,
    judge_consensus,
    load_allowed_pairs,
    run_consensus_pilot,
)
from train.label_map import LabelMap  # noqa: E402


def test_split_safety_refuses_dev_and_test():
    check_split_safe("/data/mls_eng_train_0001.parquet")
    for bad in ("dev-clean.parquet", "test-other.parquet", "/mnt/data/dev-other/s0.parquet"):
        with pytest.raises(ValueError):
            check_split_safe(bad)


def test_consensus_judgement_and_label_map_roundtrip(tmp_path):
    v_eq = judge_consensus("Hello, world!", "hello world")
    assert v_eq.accepted and v_eq.tier == "exact_2of2" and v_eq.agreed_text == "HELLO WORLD"

    v_split = judge_consensus("the quick brown fox", "the quick red fox", max_disagree_wer=0.0)
    assert not v_split.accepted and v_split.tier == "split" and v_split.word_edits == 1

    allow_tsv = tmp_path / "allowed.tsv"
    allow_tsv.write_text("speaker\tbook\n100\t200\n101\t201\n", encoding="utf-8")
    allowed = load_allowed_pairs(str(allow_tsv))

    items = [
        ("100_200_0001", 5.0, b"a", "old"),
        ("999_888_0001", 5.0, b"b", "overlap"),  # must be skipped by allowlist!
        ("101_201_0002", 4.0, b"c", "old2"),
    ]
    preds_a = {"100_200_0001": "Good morning everyone.", "101_201_0002": "cat sat"}
    preds_b = {"100_200_0001": "good morning everyone", "101_201_0002": "bat sat"}

    out_dir = str(tmp_path / "pilot")
    manifest = run_consensus_pilot(
        items,
        lambda uid, _: preds_a[uid],
        lambda uid, _: preds_b[uid],
        out_dir,
        teacher_a_id="musci-qwen3-asr",
        teacher_b_id="thewhisper-large-v3-turbo",
        target_hours=1.0,
        allowed_pairs=allowed,
    )
    assert manifest["stats"]["skipped_overlap"] == 1
    assert manifest["stats"]["accepted_exact"] == 1
    assert manifest["stats"]["splits"] == 1
    assert manifest["label_map"]["rows"] == 1

    # Verify generated TSV loads bit-for-bit via train.label_map.LabelMap with SHA-256 verification!
    lm = LabelMap.load(
        os.path.join(out_dir, manifest["label_map"]["file"]),
        manifest["label_map"]["sha256"],
        only=True,
    )
    assert lm.keep("100_200_0001")
    assert not lm.keep("101_201_0002")
    assert lm.apply({"id": "100_200_0001", "text": "old"})["text"] == "GOOD MORNING EVERYONE"
