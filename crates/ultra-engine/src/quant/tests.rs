use super::*;
use crate::kernels::tests::Rng;

#[test]
fn quantised_weights_round_trip_within_half_step() {
    let mut rng = Rng::new(9);
    let (n, k) = (37, 30);
    let w = rng.vec(n * k, 0.3);
    let b = rng.vec(n, 1.0);
    let p = PackedI8::quantize(&w, n, k, Some(&b));
    assert_eq!(p.kp, 32);
    for row in 0..n {
        for kk in 0..k {
            let err = (p.dequant(row, kk) - w[row * k + kk]).abs();
            assert!(err <= 0.5 * p.scale[row] + 1e-7);
        }
    }
    let f = PackedF32::pack(&w, n, k, Some(&b));
    assert_eq!(PackedI8::from_packed_f32(&f), p);
}

#[test]
fn trainer_rule_matches_int8_weight_ste_and_differs_only_near_ties() {
    let mut rng = Rng::new(11);
    let (n, k) = (64, 512);
    let w = rng.vec(n * k, 0.4);
    let e = PackedI8::quantize_with(&w, n, k, None, WeightRule::Engine);
    let t = PackedI8::quantize_with(&w, n, k, None, WeightRule::Trainer);
    assert_eq!(e.scale, t.scale);
    let mut differ = 0;
    for row in 0..n {
        let wr = &w[row * k..(row + 1) * k];
        let s = (wr.iter().fold(0.0f32, |a, &v| a.max(v.abs())) / 127.0).max(1e-8);
        for (kk, &wv) in wr.iter().enumerate() {
            // train.qat.int8_weight_ste in float32: clamp(round(w / s), -127, 127).
            let want = (wv / s).round_ties_even().clamp(-127.0, 127.0);
            assert_eq!(t.dequant(row, kk), want * t.scale[row]);
            if e.dequant(row, kk) != t.dequant(row, kk) {
                differ += 1;
                assert!(((wv / s).fract().abs() - 0.5).abs() < 1e-3);
            }
        }
    }
    assert!(differ < n * k / 1000, "{differ}");
}

#[test]
fn linear_i8_tracks_fp32_and_zero_rows_give_bias() {
    let mut rng = Rng::new(10);
    let (n, k, rows) = (40, 96, 5);
    let w = rng.vec(n * k, 0.2);
    let b = rng.vec(n, 1.0);
    let mut x = rng.vec(rows * k, 3.0);
    x[2 * k..3 * k].fill(0.0);
    // A one-sided (post-SiLU-like) row and a constant row.
    for v in &mut x[3 * k..4 * k] {
        *v = v.abs() + 0.5;
    }
    x[4 * k..5 * k].fill(1.25);
    let p = PackedI8::quantize(&w, n, k, Some(&b));
    let mut out = vec![0.0; rows * n];
    let mut q = QuantScratch::default();
    linear_i8(Isa::Scalar, &p, &x, rows, &mut out, &mut q);
    // A non-finite input row yields an all-NaN output row (refused downstream), others
    // are unaffected.
    let mut xb = x.clone();
    xb[k + 3] = f32::INFINITY;
    let mut ob = vec![0.0; rows * n];
    linear_i8(Isa::detect(), &p, &xb, rows, &mut ob, &mut q);
    assert!(ob[n..2 * n].iter().all(|v| v.is_nan()));
    assert_eq!(&ob[..n], &out[..n]);
    for r in 0..rows {
        for j in 0..n {
            let exact: f32 = (0..k).map(|kk| x[r * k + kk] * w[j * k + kk]).sum::<f32>() + b[j];
            let deq: f32 = (0..k)
                .map(|kk| x[r * k + kk] * p.dequant(j, kk))
                .sum::<f32>()
                + b[j];
            assert!((out[r * n + j] - exact).abs() < 0.05, "{r} {j}");
            if r == 4 {
                // Constant rows are exact up to rounding (centre carries the value).
                assert!((out[r * n + j] - deq).abs() < 1e-4, "{r} {j}");
            }
            if r == 2 {
                assert_eq!(out[r * n + j], b[j]);
            }
        }
    }
}
