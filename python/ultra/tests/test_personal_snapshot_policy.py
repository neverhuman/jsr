"""Rust-v1-compatible family partitions, including established ErrorDrill overrides."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from test_personal_snapshot import family_for_split, make_snapshot, write_capture_snapshot
from personal.snapshot import assign_family_split, sha256_file, valid_prompt_split, verify_snapshot


def records_at(root: Path) -> list[dict]:
    return [json.loads(line)["payload"] for line in (root / "ledger.jsonl").read_text().splitlines()]


def file_hashes(root: Path) -> dict[str, str]:
    return {path.relative_to(root).as_posix(): sha256_file(path)
            for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("family, expected", [
    ("fam_e0663edd30", "train"),
    ("fam_8845bdcbbc", "train"),
    ("fam_09fe5abacd", "train"),
    ("fam_bd381b5498", "train"),
    ("fixture-family-1", "dev"),
    ("fixture-family-11", "seal"),
])
def test_family_split_matches_frozen_rust_generator_families(family, expected):
    assert assign_family_split(family) == expected


@pytest.mark.parametrize("held_out", ["dev", "seal"])
def test_v1_error_drill_train_override_is_admitted_without_mutating_frozen_bytes(tmp_path, held_out):
    root = make_snapshot(tmp_path / "drill")
    records = records_at(root)
    records[0].update(tier="ErrorDrill", family_id=family_for_split(held_out, prefix="drill-override-family-"), split="train")
    write_capture_snapshot(root, records)
    before = file_hashes(root)
    _, rows = verify_snapshot(str(root))
    drill = next(row for row in rows if row["utt_id"] == "u1")
    assert drill["split"] == "train"
    assert drill["family_id"] == records[0]["family_id"]
    assert json.loads((root / "MANIFEST.json").read_text())["version"] == 1
    assert file_hashes(root) == before


@pytest.mark.parametrize("tier", ["CorePhonetic", "FastStress", "PersonalDomain", "error_drill", "ErrorDrillV2"])
def test_other_tiers_cannot_relabel_held_out_family_as_train(tmp_path, tier):
    root = make_snapshot(tmp_path / "relabel")
    records = records_at(root)
    records[0].update(tier=tier, family_id=family_for_split("dev"), split="train")
    write_capture_snapshot(root, records)
    before = file_hashes(root)
    with pytest.raises(ValueError, match="tier/family partition"):
        verify_snapshot(str(root))
    assert file_hashes(root) == before


@pytest.mark.parametrize("split", ["dev", "seal"])
def test_error_drill_does_not_allow_arbitrary_held_out_relabeling(tmp_path, split):
    root = make_snapshot(tmp_path / "bad-drill")
    records = records_at(root)
    records[0].update(tier="ErrorDrill", family_id=family_for_split("train"), split=split)
    write_capture_snapshot(root, records)
    with pytest.raises(ValueError, match="tier/family partition"):
        verify_snapshot(str(root))


def test_withdrawal_cannot_hide_invalid_historical_partition(tmp_path):
    root = make_snapshot(tmp_path / "historical")
    records = records_at(root)
    records[0].update(tier="CorePhonetic", family_id=family_for_split("dev"), split="train")
    write_capture_snapshot(root, records, undone=["u1"])
    assert all(json.loads(line)["utt_id"] != "u1" for line in (root / "meta.jsonl").read_text().splitlines())
    with pytest.raises(ValueError, match="tier/family partition"):
        verify_snapshot(str(root))


def test_review_event_cannot_be_disguised_in_version_one(tmp_path):
    from test_personal_snapshot import write_inventory
    root = make_snapshot(tmp_path / "v1")
    ledger = root / "ledger.jsonl"
    previous = json.loads(ledger.read_text().splitlines()[-1])["entry_sha256"]
    payload = json.dumps({"kind": "review", "utt_id": "u1", "verdict": "approved"}, separators=(",", ":"))
    digest = hashlib.sha256(f"4:{previous}:{payload}".encode()).hexdigest()
    with ledger.open("a") as stream:
        stream.write(f'{{"seq":4,"prev_sha256":"{previous}","entry_sha256":"{digest}","payload":{payload}}}\n')
    write_inventory(root)
    with pytest.raises(ValueError, match="unknown ledger payload kind"):
        verify_snapshot(str(root))


def test_validity_rule_keeps_derived_partitions_and_exact_override_scope():
    for split in ("train", "dev", "seal"):
        family = family_for_split(split)
        for tier in ("CorePhonetic", "FastStress", "PersonalDomain", "ErrorDrill"):
            assert valid_prompt_split(tier, family, split)
    assert valid_prompt_split("ErrorDrill", family_for_split("seal"), "train")
    assert not valid_prompt_split("error_drill", family_for_split("seal"), "train")


@pytest.mark.parametrize("family, held_out", [("fixture-family-1", "dev"), ("fixture-family-11", "seal")])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("withdraw", [False, True])
def test_historical_family_cannot_cross_split_via_error_drill(tmp_path, family, held_out, reverse, withdraw):
    """Same frozen vectors as Rust ledger/family_tests.rs, before Undo filtering."""
    root = make_snapshot(tmp_path / "mixed-family")
    records = records_at(root)
    records[2]["family_id"] = family_for_split("seal", prefix="unrelated-policy-seal-")
    records[0].update(tier="ErrorDrill", family_id=family, split="train")
    records[1].update(tier="CorePhonetic", family_id=family, split=held_out)
    if reverse:
        records.reverse()
    write_capture_snapshot(root, records, undone=["u2"] if withdraw else [])
    before = file_hashes(root)
    with pytest.raises(ValueError, match="family changes its stored partition"):
        verify_snapshot(str(root))
    assert file_hashes(root) == before


@pytest.mark.parametrize("family", ["fixture-family-1", "fixture-family-11"])
def test_consistent_error_drill_train_family_with_withdrawal_remains_valid(tmp_path, family):
    root = make_snapshot(tmp_path / "valid-drill-family")
    records = records_at(root)
    records[2]["family_id"] = family_for_split("seal", prefix="unrelated-policy-seal-")
    for record in records[:2]:
        record.update(tier="ErrorDrill", family_id=family, split="train")
    write_capture_snapshot(root, records, undone=["u1"])
    before = file_hashes(root)
    _, rows = verify_snapshot(str(root))
    assert next(row for row in rows if row["utt_id"] == "u2")["split"] == "train"
    assert file_hashes(root) == before
