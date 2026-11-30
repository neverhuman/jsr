//! Explicit real-model acceptance. Only the caller's permitted fixture is read.
//! Optional artifacts contain hashes and accounting, never audio or transcript.

use crate::model::ModelDir;
use serde_json::json;
use std::path::PathBuf;

#[path = "stream_tests/support.rs"]
mod support;
use support::{assert_isolated_epochs, decode, inputs, pcm_hash, Run};

fn artifact(name: &str, dir: &ModelDir, pcm: &[i16], run: &Run) {
    let Some(destination) = std::env::var_os("ISOSYLL_SLEEP_WITNESS_ARTIFACTS") else {
        return;
    };
    let destination = PathBuf::from(destination);
    std::fs::create_dir_all(&destination).expect("witness artifact directory");
    let epochs: Vec<_> = run.epochs.iter().map(|epoch| json!({
        "origin_samples":epoch.origin, "forwarded_samples":epoch.chunks.iter().map(Vec::len).sum::<usize>(),
        "chunks":epoch.chunks.len(), "id_base":epoch.id_base, "events":epoch.signatures.len(),
        "flushed_at_eof":epoch.flush_at_eof,
    })).collect();
    let value = json!({"kind":"real-model-sleep-witness", "case":name, "checks_passed":true,
        "build":ultra_engine::run_info::build_identity(),
        "model_manifest_sha256":crate::model::sha256_file(&dir.manifest()).expect("model identity"),
        "pcm_sha256":pcm_hash(pcm), "captured_samples":run.stats.captured_samples,
        "asr_forwarded_samples":run.stats.forwarded_samples, "intentionally_skipped_samples":run.stats.skipped_samples,
        "pending_samples":run.stats.pending_samples, "wake_count":run.stats.wake_count,
        "journal_high_water_samples":run.stats.journal_high_water, "live_decode_calls":run.live_decode_calls,
        "endpoints":run.finals.len(), "epochs":epochs, "audio_saved":false, "transcript_saved":false,
        "interpretation":"deterministic model correctness, no real-time latency or energy claim"});
    std::fs::write(
        destination.join(format!("{name}.json")),
        format!("{value}\n"),
    )
    .expect("hash/accounting artifact");
}

#[test]
#[ignore = "requires explicitly permitted ISOSYLL_MODEL and ISOSYLL_SLEEP_FIXTURE; real-model acceptance"]
fn real_model_digital_silence_never_decodes_or_refines_after_initialization() {
    let (dir, _) = inputs();
    let silence = vec![0; 60 * 16_000];
    let run = decode(&dir, &silence, true);
    assert_eq!(run.live_decode_calls, 0);
    assert!(
        run.finals.is_empty(),
        "digital silence caused a refinement snapshot"
    );
    assert!(run.epochs.is_empty());
    assert_eq!(run.stats.forwarded_samples, 0);
    assert_eq!(run.stats.wake_count, 0);
    artifact("digital-silence", &dir, &silence, &run);
}

/// Extend only the fixture's existing one-second digital pauses. Speech samples stay exact.
fn extended_pauses(source: &[i16]) -> Vec<i16> {
    let mut pcm = Vec::with_capacity(source.len());
    let mut position = 0;
    let mut extended = 0;
    while position < source.len() {
        let end = if source[position] == 0 {
            position
                + source[position..]
                    .iter()
                    .take_while(|sample| **sample == 0)
                    .count()
        } else {
            position
                + source[position..]
                    .iter()
                    .take_while(|sample| **sample != 0)
                    .count()
        };
        pcm.extend_from_slice(&source[position..end]);
        if source[position] == 0 && end - position >= 16_000 {
            pcm.resize(pcm.len() + 48_000, 0);
            extended += 1;
        }
        position = end;
    }
    assert!(
        extended > 0,
        "use comparison-with-pauses PCM containing explicit one-second digital pauses"
    );
    pcm
}

#[test]
#[ignore = "requires explicitly permitted ISOSYLL_MODEL and ISOSYLL_SLEEP_FIXTURE; real-model acceptance"]
fn real_model_gated_epochs_match_fresh_isolated_selected_pcm() {
    let (dir, fixture) = inputs();
    let pcm = extended_pauses(&fixture);
    let run = decode(&dir, &pcm, true);
    assert!(
        run.epochs.len() >= 2,
        "use the permitted comparison-with-pauses fixture to exercise multiple wakes"
    );
    assert!(
        run.finals.iter().any(|final_| final_.first_word.is_some()),
        "permitted speech produced no final words"
    );
    assert!(
        run.armed_reset_refused,
        "fixture did not exercise an armed utterance"
    );
    assert!(
        run.stats.skipped_samples > 0,
        "fixture did not exercise intentional silence skipping"
    );
    assert_isolated_epochs(&dir, &run);
    artifact("selected-epochs-extended-digital-pauses", &dir, &pcm, &run);
}

fn onset(source: &[i16]) -> &[i16] {
    let first = source
        .iter()
        .position(|sample| i32::from(*sample).abs() >= 64)
        .expect("audible permitted speech");
    &source[first.saturating_sub(1_600)..]
}

fn first_word(run: &Run) -> Option<&str> {
    run.finals
        .iter()
        .find_map(|final_| final_.first_word.as_deref())
}

#[test]
#[ignore = "requires explicitly permitted ISOSYLL_MODEL and ISOSYLL_SLEEP_FIXTURE; real-model acceptance"]
fn real_model_startup_quiet_fricative_and_short_eof_preserve_selected_audio() {
    let (dir, fixture) = inputs();
    let baseline = decode(&dir, &fixture, false);
    let initial = baseline
        .finals
        .iter()
        .find(|final_| final_.first_word.is_some())
        .expect("baseline speech");
    let fricative = baseline
        .finals
        .iter()
        .find(|final_| {
            final_.first_word.as_deref().is_some_and(|word| {
                ["TH", "F", "S", "H"]
                    .iter()
                    .any(|prefix| word.starts_with(prefix))
            })
        })
        .expect("permitted fixture needs an English fricative-initial first word");
    let first = onset(&fixture[initial.pcm_start as usize..initial.end as usize]);
    let fricative_pcm = onset(&fixture[fricative.pcm_start as usize..fricative.end as usize]);
    for (name, speech, prefix, divisor) in [
        ("startup-speech", first, 0, 1),
        ("quiet-onset", first, 48_000, 4),
        ("quiet-fricative-onset", fricative_pcm, 48_000, 4),
    ] {
        let mut pcm = vec![0; prefix];
        pcm.extend(speech.iter().map(|sample| *sample / divisor));
        let continuous = decode(&dir, &pcm, false);
        let gated = decode(&dir, &pcm, true);
        let expected =
            first_word(&continuous).expect("continuous permitted onset must remain recognizable");
        assert!(
            first_word(&gated).is_some_and(|word| word == expected),
            "sleep routing lost the permitted fixture's first word"
        );
        assert_isolated_epochs(&dir, &gated);
        artifact(name, &dir, &pcm, &gated);
    }
    // A genuine 127-sample excerpt cannot contain a complete first word. Its witness is
    // exact retained PCM and source timing, including detector-only EOF padding.
    let short = fixture
        .windows(127)
        .max_by_key(|window| {
            window
                .iter()
                .map(|sample| u64::from(i32::from(*sample).unsigned_abs()))
                .sum::<u64>()
        })
        .expect("short audible excerpt");
    for (name, prefix) in [("short-startup", 0), ("short-eof", 48_000)] {
        let mut pcm = vec![0; prefix];
        pcm.extend_from_slice(short);
        let gated = decode(&dir, &pcm, true);
        assert!(
            gated.stats.forwarded_samples >= short.len() as u64,
            "short audible tail was lost"
        );
        assert!(
            gated
                .epochs
                .iter()
                .flat_map(|epoch| epoch.chunks.iter().flatten())
                .rev()
                .take(short.len())
                .copied()
                .eq(short.iter().rev().copied()),
            "EOF padding leaked into ASR or real tail was changed"
        );
        assert_isolated_epochs(&dir, &gated);
        artifact(name, &dir, &pcm, &gated);
    }
}
