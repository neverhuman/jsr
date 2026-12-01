//! Frozen family vectors are shared with Python's snapshot policy regressions.
use super::*;

fn capture(
    id: &str,
    attempt_id: u64,
    family: &str,
    split: DataSplit,
    tier: PromptTier,
) -> CaptureRecord {
    CaptureRecord {
        utt_id: id.into(),
        attempt_id,
        session_id: "synthetic-family-session".into(),
        profile_id: "synthetic-family-profile".into(),
        chain_revision_id: "synthetic-chain".into(),
        prompt_id: format!("p_{id}"),
        family_id: family.into(),
        tier,
        split,
        sampling: None,
        display_text: "Only synthetic family evidence is used.".into(),
        spoken_text: "Only synthetic family evidence is used.".into(),
        live_hyp: "Only synthetic family evidence is used.".into(),
        final_hyp: None,
        word_sim: 1.0,
        char_sim: 1.0,
        high_value_error: false,
        acoustic_drift: false,
        target_rate: RateBucket::Normal,
        rate: crate::rate::measure_rate("Only synthetic family evidence is used.", &[1000; 8000]),
        audio_relpath: format!("audio/pcm16k/{id}.wav"),
        audio_sha256: "0".repeat(64),
        committed_at_ms: 5000,
    }
}

fn check(payloads: Vec<LedgerPayload>) -> Result<Vec<LedgerEntry>, LedgerError> {
    let temporary = tempfile::tempdir().unwrap();
    let path = temporary.path().join("ledger.jsonl");
    let mut body = String::new();
    let mut previous = "0".repeat(64);
    for (index, payload) in payloads.into_iter().enumerate() {
        let seq = index as u64 + 1;
        let raw = serde_json::to_string(&payload).unwrap();
        let entry_sha256 = sha256_hex(format!("{seq}:{previous}:{raw}").as_bytes());
        let entry = LedgerEntry {
            seq,
            prev_sha256: previous,
            entry_sha256: entry_sha256.clone(),
            payload,
        };
        body.push_str(&serde_json::to_string(&entry).unwrap());
        body.push('\n');
        previous = entry_sha256;
    }
    fs::write(&path, &body).unwrap();
    let result = read_verified_entries(&path, None);
    assert_eq!(
        fs::read_to_string(path).unwrap(),
        body,
        "admission never repairs historical bytes"
    );
    result
}

#[test]
fn error_drill_override_cannot_move_a_historical_family_in_either_direction() {
    // Exact family strings and expectations also live in test_personal_snapshot_policy.py.
    for (family, held_out) in [
        ("fixture-family-1", DataSplit::Dev),
        ("fixture-family-11", DataSplit::Seal),
    ] {
        assert_eq!(crate::bank::assign_split(family), held_out);
        for reverse in [false, true] {
            for withdraw in [false, true] {
                let held = capture("held", 1, family, held_out, PromptTier::CorePhonetic);
                let drill = capture("drill", 2, family, DataSplit::Train, PromptTier::ErrorDrill);
                let mut records = vec![held, drill];
                if reverse {
                    records.reverse();
                }
                let mut payloads: Vec<_> = records
                    .into_iter()
                    .map(|record| LedgerPayload::CaptureCommit(Box::new(record)))
                    .collect();
                if withdraw {
                    payloads.push(LedgerPayload::Undo {
                        target_utt_id: "held".into(),
                        target_prompt_id: "p_held".into(),
                        reason: "synthetic Undo".into(),
                        at_ms: 6000,
                    });
                }
                let error = check(payloads).unwrap_err();
                assert!(
                    error
                        .to_string()
                        .contains("family changes its stored partition"),
                    "{error}"
                );
            }
        }
    }
}

#[test]
fn consistent_error_drill_train_overrides_and_withdrawn_history_remain_admissible() {
    for family in ["fixture-family-1", "fixture-family-11"] {
        let first = capture("first", 1, family, DataSplit::Train, PromptTier::ErrorDrill);
        let second = capture(
            "second",
            2,
            family,
            DataSplit::Train,
            PromptTier::ErrorDrill,
        );
        let rows = check(vec![
            LedgerPayload::CaptureCommit(Box::new(first)),
            LedgerPayload::CaptureCommit(Box::new(second)),
            LedgerPayload::Undo {
                target_utt_id: "first".into(),
                target_prompt_id: "p_first".into(),
                reason: "synthetic Undo".into(),
                at_ms: 6000,
            },
        ])
        .unwrap();
        assert_eq!(rows.len(), 3);
    }
}
