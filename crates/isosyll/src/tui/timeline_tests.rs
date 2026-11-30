use super::*;

fn stat(stage: usize) -> LayerStat {
    LayerStat {
        stage_id: stage,
        rate_div: 1,
        rms: 1.0,
        peak_abs: 1.0,
        update_ratio: 0.5,
        novelty: 0.2,
        sparsity: 0.1,
        bands: [0.5; 16],
        block_ns: 100,
    }
}

#[test]
fn fixed_source_window_preserves_real_silence_and_has_bounded_zoom() {
    let mut timeline = Timeline::default();
    assert_eq!(timeline.window(), (0, 128_000));
    let mut batch = TimelineBatch::default();
    batch.push_audio(0, &[16_384; 320], true);
    batch.push_mel(0, 160, &[0.8; 80]);
    batch.push_audio(64_000, &[0; 320], false);
    batch.push_mel(64_000, 64_160, &[0.2; 80]);
    timeline.ingest(batch, 64_320);
    assert_eq!(timeline.window(), (0, 128_000));
    assert_eq!(timeline.audio.len(), 4);
    assert_eq!(timeline.mel.len(), 2);
    assert_eq!(timeline.mel[1].start_sample, 64_000);
    assert!(!timeline.audio[2].gate_open);
    assert_eq!(timeline.audio[2].rms, 0.0);
    timeline.ingest(TimelineBatch::default(), 144_000);
    assert_eq!(timeline.window(), (16_000, 144_000));
    for _ in 0..10 {
        timeline.zoom_in();
    }
    assert_eq!(timeline.window_samples, 32_000);
    for _ in 0..10 {
        timeline.zoom_out();
    }
    assert_eq!(timeline.window_samples, 320_000);
}

#[test]
fn pcm_bins_preserve_range_energy_and_source_boundaries_across_packet_sizes() {
    for packet_size in [1, 79, 160, 320, 1_024] {
        let pcm = vec![-16_384_i16; 2_048];
        let mut batch = TimelineBatch::default();
        for (index, packet) in pcm.chunks(packet_size).enumerate() {
            batch.push_audio((index * packet_size) as u64, packet, true);
        }
        let mut previous_end = 0;
        let mut samples = 0;
        for bin in batch.audio {
            assert_eq!(bin.start_sample, previous_end);
            assert!(bin.end_sample - bin.start_sample <= 160);
            assert_eq!((bin.min, bin.max, bin.rms), (-0.5, -0.5, 0.5));
            samples += bin.end_sample - bin.start_sample;
            previous_end = bin.end_sample;
        }
        assert_eq!(samples, 2_048);
    }
}

#[test]
fn delayed_model_batches_backfill_without_reordering_duplicates_or_inventing_overlap() {
    let mut timeline = Timeline::default();
    let mut latest = TimelineBatch::default();
    latest.push_mel(640, 800, &[0.8; 80]);
    latest.push_layers(640, 800, &[stat(1)]);
    timeline.ingest(latest, 1_600);
    let mut delayed = TimelineBatch::default();
    delayed.push_mel(0, 160, &[0.1; 80]);
    delayed.push_mel(320, 480, &[0.2; 80]);
    delayed.push_mel(640, 800, &[0.9; 80]);
    delayed.push_mel(700, 900, &[1.0; 80]);
    timeline.ingest(delayed, 800);
    assert_eq!(timeline.end_sample, 1_600);
    assert_eq!(
        timeline
            .mel
            .iter()
            .map(|v| v.start_sample)
            .collect::<Vec<_>>(),
        [0, 320, 640]
    );
    assert_eq!(timeline.mel[2].bins[0], 0.9);
    assert_eq!(timeline.layers.len(), 1);
    timeline.ingest(TimelineBatch::default(), 400_000);
    assert!(timeline.mel.is_empty());
    assert!(timeline.layers.is_empty());
    let mut stale = TimelineBatch::default();
    stale.push_mel(0, 160, &[1.0; 80]);
    timeline.ingest(stale, 0);
    assert!(timeline.mel.is_empty());
}

#[test]
fn words_keep_common_prefix_times_and_replace_equal_length_corrected_suffix() {
    let mut timeline = Timeline::default();
    let mut batch = TimelineBatch::default();
    batch.push_words(7, 1_000, "go go left");
    timeline.ingest(batch, 1_000);
    let mut batch = TimelineBatch::default();
    batch.push_words(7, 2_000, "go go right");
    timeline.ingest(batch, 2_000);
    assert_eq!(
        timeline
            .words
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>(),
        ["go", "go", "right"]
    );
    assert_eq!(
        timeline
            .words
            .iter()
            .map(|w| w.source_sample)
            .collect::<Vec<_>>(),
        [1_000, 1_000, 2_000]
    );
    let mut batch = TimelineBatch::default();
    batch.push_words(7, 1_500, "stale rollback");
    batch.push_words(8, 1_800, "other segment");
    timeline.ingest(batch, 2_000);
    assert!(!timeline.words.iter().any(|w| w.text == "stale"));
    let mut batch = TimelineBatch::default();
    batch.push_words(7, 3_000, "go");
    timeline.ingest(batch, 3_000);
    assert_eq!(
        timeline.words.iter().filter(|w| w.segment_id == 7).count(),
        1
    );
    assert_eq!(timeline.words.front().expect("prefix").source_sample, 1_000);
}

#[test]
fn stale_attention_cannot_replace_newer_snapshot_and_expires_without_fake_refresh() {
    let mut timeline = Timeline::default();
    let mut batch = TimelineBatch::default();
    batch.set_attention(
        1_000,
        AttentionSnapshot {
            layer: 3,
            ..Default::default()
        },
    );
    timeline.ingest(batch, 1_000);
    let mut batch = TimelineBatch::default();
    batch.set_attention(
        800,
        AttentionSnapshot {
            layer: 1,
            ..Default::default()
        },
    );
    timeline.ingest(batch, 2_000);
    assert_eq!(
        timeline.attention.as_ref().expect("sample").snapshot.layer,
        3
    );
    timeline.ingest(TimelineBatch::default(), 322_000);
    assert!(timeline.attention.is_none());
}

#[test]
fn adversarial_density_stays_bounded_and_nonfinite_input_cannot_poison_rendering() {
    let mut batch = TimelineBatch::default();
    batch.push_audio(0, &vec![i16::MAX; 480_000], true);
    for i in 0..3_000_u64 {
        batch.push_mel(i * 160, i * 160 + 160, &[f32::NAN; 256]);
        batch.push_layers(i * 160, i * 160 + 160, &vec![stat(1); 80]);
        batch.push_words(i, i * 160, "token");
    }
    assert!(batch.audio.len() <= AUDIO_CAP);
    assert_eq!(batch.mel.len(), MEL_CAP);
    assert_eq!(batch.layers.len(), LAYER_CAP);
    assert_eq!(batch.words.len(), UPDATE_CAP);
    let mut timeline = Timeline::default();
    timeline.ingest(batch, 480_000);
    assert!(timeline.audio.iter().all(|b| b.end_sample > 160_000));
    assert!(timeline
        .mel
        .iter()
        .all(|c| c.bins.len() <= 128 && c.bins.iter().all(|v| v.is_finite())));
    assert!(timeline.layers.iter().all(|c| c.stats.len() <= 64));
    assert!(timeline.segments.len() <= SEGMENT_CAP);
    assert!(timeline.words.len() <= WORD_CAP);
}

#[test]
fn expired_prefix_is_not_reintroduced_when_existing_segment_grows() {
    let mut timeline = Timeline::default();
    let mut batch = TimelineBatch::default();
    batch.push_words(1, 100, "old prefix");
    timeline.ingest(batch, 100);
    let mut batch = TimelineBatch::default();
    batch.push_words(1, 320_200, "old prefix newest");
    timeline.ingest(batch, 320_200);
    assert_eq!(timeline.words.len(), 1);
    assert_eq!(timeline.words[0].text, "newest");
    assert_eq!(timeline.words[0].source_sample, 320_200);
}
