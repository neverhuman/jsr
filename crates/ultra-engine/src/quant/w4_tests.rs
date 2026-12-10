use super::*;
use crate::kernels::{gemm_i8, quantize_row};

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *s >> 33
}

fn random_layer(n: usize, k: usize, seed: &mut u64) -> PackedW4 {
    let u: Vec<u8> = (0..n * k).map(|_| (lcg(seed) % 16) as u8).collect();
    let scale: Vec<f32> = (0..n)
        .map(|_| 0.001 + (lcg(seed) % 1000) as f32 * 1e-5)
        .collect();
    let bias: Vec<f32> = (0..n)
        .map(|_| (lcg(seed) % 200) as f32 * 1e-3 - 0.1)
        .collect();
    PackedW4::from_nibbles(n, k, &u, &scale, Some(&bias)).expect("layer")
}

fn acts(rows: usize, k: usize, seed: &mut u64) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
    let mut a = vec![0i8; rows * k];
    let (mut sa, mut ca) = (vec![0f32; rows], vec![0f32; rows]);
    for r in 0..rows {
        let x: Vec<f32> = (0..k)
            .map(|_| (lcg(seed) % 2001) as f32 * 1e-3 - 0.6)
            .collect();
        let (s, c) = quantize_row(Isa::detect(), &x, &mut a[r * k..(r + 1) * k]);
        sa[r] = s;
        ca[r] = c;
    }
    (a, sa, ca)
}

fn same(x: &[f32], y: &[f32]) -> bool {
    x.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits())
}

#[test]
fn w4_matches_scalar_and_int8_oracle_bit_for_bit() {
    let mut seed = 0x5151_2027_u64;
    for &(n, k) in &[
        (1536, 384),
        (384, 1536),
        (1152, 384),
        (37, 72),
        (320, 384),
        (16, 8),
    ] {
        let w = random_layer(n, k, &mut seed);
        let oracle = w.to_packed_i8();
        for rows in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16, 17] {
            let (a, sa, ca) = acts(rows, k, &mut seed);
            let mut o_ref = vec![0f32; rows * n];
            let mut o_w4 = vec![0f32; rows * n];
            let mut o_i8 = vec![0f32; rows * n];
            gemm_w4_scalar(&w, &a, &sa, &ca, rows, &mut o_ref);
            gemm_w4(Isa::detect(), &w, &a, &sa, &ca, rows, &mut o_w4);
            gemm_i8(Isa::detect(), &oracle, &a, &sa, &ca, rows, &mut o_i8);
            assert!(same(&o_ref, &o_w4), "simd vs scalar {n}x{k} rows {rows}");
            assert!(same(&o_ref, &o_i8), "w4 vs int8 oracle {n}x{k} rows {rows}");
        }
    }
}

#[test]
fn extreme_codes_and_activations_do_not_saturate() {
    let (n, k) = (32, 2432);
    for nib in [0u8, 15] {
        let u = vec![nib; n * k];
        let w = PackedW4::from_nibbles(n, k, &u, &vec![1.0; n], None).expect("layer");
        for av in [-128i8, 127] {
            let a = vec![av; k];
            let mut o_ref = vec![0f32; n];
            let mut o_w4 = vec![0f32; n];
            gemm_w4_scalar(&w, &a, &[1.0], &[0.0], 1, &mut o_ref);
            gemm_w4(Isa::detect(), &w, &a, &[1.0], &[0.0], 1, &mut o_w4);
            let exact = (2 * i64::from(nib) - 15) * i64::from(av) * k as i64;
            assert_eq!(o_ref[0], exact as f32);
            assert!(same(&o_ref, &o_w4), "nib {nib} a {av}");
        }
    }
}

#[test]
fn rtn_is_mid_rise_and_round_trips_codes() {
    let w: Vec<f32> = (0..16 * 8).map(|i| (i as f32 - 64.0) * 0.01).collect();
    let p = PackedW4::quantize_rtn(&w, 16, 8, None).expect("rtn");
    for row in 0..16 {
        let mx = w[row * 8..row * 8 + 8]
            .iter()
            .fold(0f32, |a, v| a.max(v.abs()));
        assert_eq!(p.scale[row], mx / 15.0);
        for kk in 0..8 {
            let q = p.code(row, kk);
            assert!(q % 2 != 0 && (-15..=15).contains(&q));
            let err = (f32::from(q) * p.scale[row] - w[row * 8 + kk]).abs();
            assert!(err <= p.scale[row] * 1.0001, "row {row} col {kk} err {err}");
        }
    }
}

#[test]
fn rejects_bad_shapes_and_nibbles() {
    assert!(PackedW4::from_nibbles(4, 12, &[0; 48], &[1.0; 4], None).is_err());
    assert!(PackedW4::from_nibbles(1, 8, &[16; 8], &[1.0], None).is_err());
    assert!(PackedW4::from_nibbles(1, 8, &[1; 8], &[f32::NAN], None).is_err());
    assert!(PackedW4::from_nibbles(1, 8, &[1; 8], &[1.0], Some(&[0.0, 0.0])).is_err());
}

#[test]
fn from_int8_codes_round_trips_and_rejects_non_w4_codes() {
    let mut seed = 7u64;
    let w = random_layer(40, 64, &mut seed);
    let back = PackedW4::from_int8_codes(&w.to_packed_i8()).expect("w4 codes");
    assert_eq!(back, w);
    let int8 = PackedI8::quantize(&vec![0.5f32; 16 * 8], 16, 8, None);
    assert!(
        PackedW4::from_int8_codes(&int8).is_err(),
        "127 is not a w4 code"
    );
}

#[test]
fn release_k2_keeps_codes_via_mm4() {
    let mut seed = 0x5eed_4444u64;
    let mut w = random_layer(37, 48, &mut seed);
    if w.mm4.is_empty() {
        return; // no i8mm packing on this machine
    }
    let before: Vec<i8> = (0..37)
        .flat_map(|r| (0..48).map(move |k| (r, k)))
        .map(|(r, k)| w.code(r, k))
        .collect();
    w.release_k2();
    assert!(w.data.is_empty());
    let after: Vec<i8> = (0..37)
        .flat_map(|r| (0..48).map(move |k| (r, k)))
        .map(|(r, k)| w.code(r, k))
        .collect();
    assert_eq!(before, after);
}
