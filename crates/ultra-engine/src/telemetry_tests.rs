use super::*;

#[test]
fn attention_tap_normalizes_unnormalized_scores_and_computes_entropy_and_lag() {
    let mut tap = AttentionTap::new(2);
    tap.begin_layer(2, 1, 4, 2);
    // Unnormalized uniform weights -> entropy == log2(4) == 2.0 bits
    tap.record_head(0, &[2.0, 2.0, 2.0, 2.0], 1);
    // Peaked at oldest key (idx 0 of 4 -> lag = 3 frames = 120 ms)
    tap.record_head(1, &[100.0, 0.0, 0.0, 0.0], 1);
    let snap = tap.captured.expect("captured");
    assert_eq!(snap.heads.len(), 2);
    assert!((snap.heads[0].entropy_bits - 2.0).abs() < 1e-4);
    assert!((snap.heads[1].entropy_bits).abs() < 1e-4);
    assert!((snap.heads[1].peak_lag_ms - 120.0).abs() < 1e-3);
}

#[test]
fn layer_collector_computes_finite_rms_bands_update_and_novelty() {
    let mut c = LayerCollector::new(4, 4);
    c.begin_chunk();
    let row0 = vec![1.0_f32; 32];
    let mut chunk = vec![0.0_f32; 64];
    chunk[..32].copy_from_slice(&row0);
    for (i, v) in chunk[32..64].iter_mut().enumerate() {
        *v = if i % 2 == 0 { 2.0 } else { -1.0 };
    }
    c.record(1, &chunk, 2);
    c.record(5, &chunk, 2); // multirate middle block
    assert_eq!(c.stats.len(), 2);
    assert_eq!(c.stats[0].rate_div, 1);
    assert_eq!(c.stats[1].rate_div, 2);
    assert!(c.stats[0].rms > 0.5 && c.stats[0].rms.is_finite());
    assert!(c.stats[0].novelty > 0.1);
    assert!(c.stats[1].update_ratio < 1e-5); // identical last row
    assert!(c.stats[0].bands.iter().all(|b| (0.0..=1.0).contains(b)));
}
