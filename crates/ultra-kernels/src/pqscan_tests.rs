use super::*;

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed
}

fn rand_matrix(rows: usize, din: usize, s: usize, m: usize, seed: &mut u64) -> CodebookMatrix {
    let c = din / s;
    let mut cb = vec![0i8; m * c * PQSCAN_K * s];
    for v in &mut cb {
        let r = ((lcg(seed) >> 33) % 255) as i32 - 127;
        *v = r as i8;
    }
    let mut codes = vec![0u8; m * rows * c];
    for v in &mut codes {
        *v = ((lcg(seed) >> 33) & 15) as u8;
    }
    CodebookMatrix::from_parts(rows, din, s, m, cb, &codes).unwrap()
}

#[test]
fn pqscan_matches_scalar_across_shapes_tails_and_sparsity() {
    let mut seed = 0x2026_1122u64;
    for (rows, din, s, m_st) in [
        (1, 16, 2, 1),
        (31, 64, 4, 1),
        (33, 64, 4, 2),
        (64, 128, 8, 1),
        (384, 384, 4, 1),
    ] {
        let mat = rand_matrix(rows, din, s, m_st, &mut seed);
        for frames in [1usize, 2, 3, 4, 5, 9] {
            let mut x = vec![0i8; frames * din];
            for v in &mut x {
                *v = (((lcg(&mut seed) >> 33) % 255) as i32 - 127) as i8;
            }
            let mut ref_out = vec![0i32; rows * frames];
            let mut simd_out = vec![0i32; rows * frames];
            mat.gemv(Backend::Scalar, &x, false, &mut ref_out).unwrap();
            mat.gemv(Backend::detect(), &x, false, &mut simd_out)
                .unwrap();
            assert_eq!(
                ref_out, simd_out,
                "dense mismatch rows={rows} din={din} s={s} f={frames}"
            );

            // Zero out 75% of subspace pairs to test sparse scan parity.
            let pair_w = 2 * s;
            for f in 0..frames {
                for p in 0..(din / pair_w) {
                    if p % 4 != 0 {
                        x[f * din + p * pair_w..f * din + (p + 1) * pair_w].fill(0);
                    }
                }
            }
            mat.gemv(Backend::Scalar, &x, true, &mut ref_out).unwrap();
            mat.gemv(Backend::detect(), &x, true, &mut simd_out)
                .unwrap();
            assert_eq!(
                ref_out, simd_out,
                "sparse mismatch rows={rows} din={din} s={s} f={frames}"
            );
        }
    }
}

#[test]
fn pqscan_extreme_accumulator_flush_768_subspaces() {
    // ULTRA-SU Appendix A worst case: 768 subspaces (384 pairs > 256 flush limit), all codes=15,
    // maximal table entries -> sum per output = 768 * 127 = 97,536 (> u16::MAX).
    let (rows, din, s, m_st) = (64, 1536, 2, 1);
    let c = din / s; // 768
    let mut cb = vec![-127i8; m_st * c * PQSCAN_K * s];
    for ci in 0..c {
        let base = (ci * PQSCAN_K + 15) * s;
        cb[base..base + s].fill(127);
    }
    let codes = vec![15u8; rows * c];
    let mat = CodebookMatrix::from_parts(rows, din, s, m_st, cb, &codes).unwrap();
    let x = vec![127i8; 4 * din];
    let mut ref_out = vec![0i32; rows * 4];
    let mut simd_out = vec![0i32; rows * 4];
    mat.gemv(Backend::Scalar, &x, false, &mut ref_out).unwrap();
    mat.gemv(Backend::detect(), &x, false, &mut simd_out)
        .unwrap();
    assert_eq!(ref_out, simd_out);
    assert!(ref_out[0] > 0);
}

#[test]
fn fwht16_orthonormal_self_inverse_and_simd_parity() {
    let mut a: Vec<f32> = (0..64).map(|i| (i as f32 * 0.37) - 11.0).collect();
    let orig = a.clone();
    let mut b = a.clone();
    fwht16_scalar(&mut a);
    fwht16_inplace(&mut b).unwrap();
    for (u, v) in a.iter().zip(&b) {
        assert!((u - v).abs() < 1e-5, "fwht16 mismatch: {u} vs {v}");
    }
    fwht16_inplace(&mut b).unwrap();
    for (u, v) in orig.iter().zip(&b) {
        assert!((u - v).abs() < 1e-4, "fwht16 inverse mismatch: {u} vs {v}");
    }
}

#[test]
fn zero_anchored_u7_preserves_exact_zeros_for_relu2_pqscan() {
    let x = [0.0f32, 0.0, 0.0, 0.0, 2.5, 0.0, 10.0, -0.5];
    let mut q = [0i8; 8];
    let scale = CodebookMatrix::quantize_row_zero_anchored_u7(&x, &mut q);
    assert!((scale - 10.0 / 127.0).abs() < 1e-6);
    assert_eq!(q[0..4], [0, 0, 0, 0]);
    assert_eq!(q[5], 0);
    assert_eq!(q[6], 127);
    assert_eq!(q[7], 0);
    assert!((f32::from(q[4]) * scale - 2.5).abs() <= scale * 0.51);
}

#[test]
fn pqscan_nearest_no_bias_tables_are_exact_and_simd_identical() {
    // Construct max_rng = 255 -> nearest_shift chooses sh = 2 (half = 2) because
    // (255 + 1) >> 1 = 128 > 127, and offsets carry sum(mn) with zero global round bias.
    assert_eq!(nearest_shift(127), (0, 0));
    assert_eq!(nearest_shift(254), (1, 1));
    assert_eq!(nearest_shift(255), (2, 2));
    let (rows, din, s, m_st) = (32, 8, 4, 1);
    let c = din / s; // 2 subspaces
    let mut cb = vec![0i8; m_st * c * PQSCAN_K * s];
    // Subspace 0: codeword 0 = [0,0,0,0] (v=0), codeword 1 = [127,127,1,0] (v=255 for a=1),
    // codeword 2 = [2,0,0,0] (v=2 -> rounds up to 1 under sh=2, half=2).
    cb[s..2 * s].copy_from_slice(&[127, 127, 1, 0]);
    cb[2 * s..3 * s].copy_from_slice(&[2, 0, 0, 0]);
    // Subspace 1: constant offset mn = -10 (all codewords = [-10,0,0,0]).
    for j in 0..PQSCAN_K {
        cb[PQSCAN_K * s + j * s] = -10;
    }
    let mut codes = vec![0u8; rows * c];
    for r in 0..rows {
        codes[r * c] = (r % 3) as u8;
        codes[r * c + 1] = 0;
    }
    let mat = CodebookMatrix::from_parts(rows, din, s, m_st, cb, &codes).unwrap();
    let x = vec![1i8; din];
    let (mut t_scalar, mut t_simd) = (CodebookTables::default(), CodebookTables::default());
    mat.build_tables_into(Backend::Scalar, &x, false, &mut t_scalar)
        .unwrap();
    mat.build_tables_into(Backend::detect(), &x, false, &mut t_simd)
        .unwrap();
    assert_eq!(t_scalar.shifts, vec![2]);
    assert_eq!(t_scalar.offsets, vec![-10]);
    assert_eq!(t_scalar.entries[0][0], 0);
    assert_eq!(t_scalar.entries[0][1], 64); // (255 + 2) >> 2 = 64
    assert_eq!(t_scalar.entries[0][2], 1); // (2 + 2) >> 2 = 1 (round-to-nearest!)
    assert_eq!(t_scalar.shifts, t_simd.shifts);
    assert_eq!(t_scalar.offsets, t_simd.offsets);
    assert_eq!(t_scalar.entries, t_simd.entries);
    let (mut o_scalar, mut o_simd) = (vec![0i32; rows], vec![0i32; rows]);
    mat.scan_with_tables(Backend::Scalar, &t_scalar, false, &mut o_scalar)
        .unwrap();
    mat.scan_with_tables(Backend::detect(), &t_simd, false, &mut o_simd)
        .unwrap();
    assert_eq!(o_scalar, o_simd);
    assert_eq!(o_scalar[0], -10);
    assert_eq!(o_scalar[1], (64 << 2) - 10);
    assert_eq!(o_scalar[2], (1 << 2) - 10);
}
