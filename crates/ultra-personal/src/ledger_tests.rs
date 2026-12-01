use super::*;
use crate::bank::PromptItem;
use crate::rate::measure_rate;

fn sample_pending(text: &str, attempt_id: u64, at_ms: u64) -> PendingSave {
    let p = PromptItem::new(PromptTier::CorePhonetic, "test", text, text, None);
    let pcm: Vec<i16> = (0..32_000)
        .map(|i| (((i + attempt_id as usize * 7) % 200) as i16) * 60)
        .collect();
    let rate = measure_rate(&p.spoken_text, &pcm);
    PendingSave {
        attempt_id,
        prompt: p,
        live_hyp: text.to_ascii_lowercase(),
        final_hyp: None,
        pcm_16k: pcm,
        word_sim: 1.0,
        char_sim: 1.0,
        rate,
        target_rate: RateBucket::Normal,
        high_value_error: false,
        acoustic_drift: false,
        note: "clean".into(),
        captured_at_ms: at_ms,
        commit_deadline_ms: at_ms + 1_000,
    }
}

#[test]
fn ledger_commits_wav_verifies_hash_chain_and_honors_undo_tombstones() {
    let tmp = tempfile::tempdir().unwrap();
    let mut ledger = ProfileLedger::open(tmp.path()).unwrap();
    let pending = sample_pending("Fresh coffee steamed beside the keyboard.", 7, 1_000);

    let rec = ledger
        .commit_pending(&pending, "sess_1", "ben--mic", "abc123", 5_000)
        .unwrap();
    assert!(tmp.path().join(&rec.audio_relpath).is_file());

    // Reopen verifies hash chain cleanly.
    let mut reopened = ProfileLedger::open(tmp.path()).unwrap();
    assert_eq!(reopened.materialize().unwrap().captures.len(), 1);

    // Export snapshot produces meta.jsonl + split TSVs.
    let snap = reopened.export_snapshot("snap_001").unwrap();
    assert_eq!(snap.total_captures, 1);
    assert!(snap.snapshot_dir.join("meta.jsonl").is_file());

    // Tombstone Undo removes from active materialized dataset without mutating history.
    reopened
        .append_undo(&rec.utt_id, &rec.prompt_id, "user_undo", 6_000)
        .unwrap();
    assert_eq!(reopened.materialize().unwrap().captures.len(), 0);
}

#[test]
fn dual_ledger_handles_interleaved_commits_preserve_valid_hash_chain() {
    let tmp = tempfile::tempdir().unwrap();
    let mut live_ledger = ProfileLedger::open(tmp.path()).unwrap();
    let mut train_ledger = ProfileLedger::open(tmp.path()).unwrap();

    let p1 = sample_pending("First utterance from live learn cockpit.", 1, 1_000);
    let p2 = sample_pending("Second utterance from rapid read train.", 2, 2_000);
    let p3 = sample_pending("Third utterance back in live learn cockpit.", 3, 3_000);

    live_ledger
        .commit_pending(&p1, "live_1", "ben--mic", "rev1", 1_500)
        .unwrap();
    train_ledger
        .commit_pending(&p2, "train_1", "ben--mic", "rev1", 2_500)
        .unwrap();
    live_ledger
        .commit_pending(&p3, "live_1", "ben--mic", "rev1", 3_500)
        .unwrap();

    let verified = ProfileLedger::open(tmp.path()).unwrap();
    assert_eq!(verified.materialize().unwrap().captures.len(), 3);
}
