//! Feature timestamps must remain exact through arbitrary packet boundaries and buffer compaction.
use std::sync::Arc;

use ultra_frontend::{GlobalCmvn, TrainerLogMel, TrainerMelConfig};

fn extractor() -> TrainerLogMel {
    TrainerLogMel::new(Arc::new(
        TrainerMelConfig::default_htk(GlobalCmvn::identity()).expect("valid config"),
    ))
}

#[test]
fn accepted_sample_clock_survives_irregular_packets_and_repeated_buffer_compaction() {
    let mut mel = extractor();
    let mut expected = 0_u64;
    let mut rows = Vec::new();
    for round in 0..80 {
        for size in [0, 1, 79, 160, 320, 1_024] {
            rows.clear();
            if round % 2 == 0 {
                mel.push_i16_into(&vec![0_i16; size], &mut rows);
            } else {
                mel.push_f32_into(&vec![0.0_f32; size], &mut rows);
            }
            expected += size as u64;
            assert_eq!(mel.samples_received(), expected);
            let frames = if expected < 400 {
                0
            } else {
                (expected - 400) / 160 + 1
            };
            assert_eq!(mel.frames_emitted(), frames);
            if !rows.is_empty() {
                let first = frames - rows.len() as u64;
                let last_center = (frames - 1) * 160 + 200;
                assert!(first * 160 + 400 <= expected);
                assert!(last_center + 200 <= expected);
            }
        }
    }
    assert!(expected > 8 * 4_096, "exercise repeated buffer compaction");
    let cloned = mel.clone();
    assert_eq!(cloned.samples_received(), expected);
}

#[test]
fn fresh_frontend_resets_clock_and_never_reports_uncompleted_windows() {
    let mut mel = extractor();
    let mut rows = Vec::new();
    mel.push_i16_into(&[0; 320], &mut rows);
    assert_eq!(mel.samples_received(), 320);
    assert_eq!(mel.frames_emitted(), 0);
    assert!(rows.is_empty());
    mel.push_i16_into(&[0; 320], &mut rows);
    assert_eq!(mel.samples_received(), 640);
    assert_eq!(mel.frames_emitted(), 2);
    assert_eq!(rows.len(), 2);
    // Fresh endpoints/idle epochs construct a fresh frontend; no old-frame offset leaks.
    mel = extractor();
    rows.clear();
    assert_eq!(mel.samples_received(), 0);
    mel.push_i16_into(&[0; 399], &mut rows);
    assert!(rows.is_empty());
    mel.push_i16_into(&[0], &mut rows);
    assert_eq!(mel.samples_received(), 400);
    assert_eq!(mel.frames_emitted(), 1);
    assert_eq!(rows.len(), 1);
}
