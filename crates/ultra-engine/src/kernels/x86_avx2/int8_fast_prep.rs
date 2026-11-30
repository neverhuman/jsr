//! Shared constants, tile-mode preparation, and epilogue helpers for fast AVX2 INT8 GEMM.

use std::arch::x86_64::*;

use super::super::NR;

#[repr(C, align(32))]
pub(super) struct Align32<T>(pub(super) T);

#[repr(C, align(32))]
pub(super) struct Avx2Consts {
    pub(super) ones: [i16; 16],
    pub(super) mask7f: [u8; 32],
}

pub(super) static AVX2_CONSTS: Avx2Consts = Avx2Consts {
    ones: [1; 16],
    mask7f: [0x7F; 32],
};

/// Prefetch distances (bytes) ahead in the packed int8 weight stream on Zen 2:
/// - `NTA` (single-pass `rows <= 4` streaming): bypasses L3 victim allocation so the KV cache
///   stays resident in the 16 MiB CCX L3 while weights stream at peak DRAM bandwidth.
/// - `T0` (multi-tile `rows > 4` reuse, e.g. commit `chunk=16`): keeps each panel in L1/L2.
pub(super) const I8_PF_NTA: usize = 2048;
pub(super) const I8_PF_T0: usize = 2048;

/// Maximum sum of unsigned operands contributing to one `i16` lane of `vpmaddubsw` across K-groups
/// without any possibility of `i16` overflow (`258 * 127 = 32_766 <= i16::MAX`).
pub(super) const MAX_SAFE_I16_SUM: u16 = 258;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TileMode {
    SignedFallback,
    SignedPair,
    SignedQuad,
    U128Pos,
    U127Neg,
}

/// Panel-level epilogue metadata loaded ONCE per panel `p` and reused across all M-tiles (`ti`).
#[derive(Clone, Copy)]
pub(super) struct PanelEpilogue {
    s0: __m256,
    s1: __m256,
    b0: __m256,
    b1: __m256,
    u0: __m256,
    u1: __m256,
}

impl PanelEpilogue {
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn load(sw: &[f32], wsum: &[f32], bias: &[f32]) -> Self {
        assert!(sw.len() >= NR && wsum.len() >= NR && bias.len() >= NR);
        // SAFETY: sw, wsum, bias each have >= NR = 16 floats (asserted).
        unsafe {
            Self {
                s0: _mm256_loadu_ps(sw.as_ptr()),
                s1: _mm256_loadu_ps(sw.as_ptr().add(8)),
                b0: _mm256_loadu_ps(bias.as_ptr()),
                b1: _mm256_loadu_ps(bias.as_ptr().add(8)),
                u0: _mm256_loadu_ps(wsum.as_ptr()),
                u1: _mm256_loadu_ps(wsum.as_ptr().add(8)),
            }
        }
    }
}

/// Preloaded per-panel `qsum` vectors for unsigned-offset tiles (`U128Pos` / `U127Neg`).
#[derive(Clone, Copy)]
pub(super) struct PanelQsum {
    q0: __m256i,
    q1: __m256i,
}

impl PanelQsum {
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn load(qsum: &[i32]) -> Self {
        assert!(qsum.len() >= NR);
        // SAFETY: qsum has >= NR = 16 i32 values (asserted).
        unsafe {
            Self {
                q0: _mm256_loadu_si256(qsum.as_ptr().cast()),
                q1: _mm256_loadu_si256(qsum.as_ptr().add(8).cast()),
            }
        }
    }
}

/// Fast AVX2 horizontal sum of a row of `i8` values to test skewness (`mean <= -48` or `>= 48`).
#[target_feature(enable = "avx2,fma")]
fn row_sum_i8(row: &[i8]) -> i32 {
    let n = row.len();
    let main32 = n - n % 32;
    let x80 = _mm256_set1_epi8(-128i8);
    let zero = _mm256_setzero_si256();
    let mut acc = _mm256_setzero_si256();
    let mut i = 0;
    while i < main32 {
        // SAFETY: i + 32 <= n.
        let v = unsafe { _mm256_loadu_si256(row.as_ptr().add(i).cast()) };
        let u = _mm256_xor_si256(v, x80);
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(u, zero));
        i += 32;
    }
    let mut lanes = [0u64; 4];
    // SAFETY: lanes holds 4 u64s.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), acc) };
    let u_sum: i64 = lanes.iter().map(|&v| v as i64).sum();
    let mut s = (u_sum - (main32 as i64) * 128) as i32;
    for &v in &row[main32..] {
        s += i32::from(v);
    }
    s
}

#[target_feature(enable = "avx2,fma")]
pub(super) fn prefer_unsigned(a: &[i8], kp: usize, has_qsum: bool) -> Option<bool> {
    if !has_qsum || kp < 16 || kp / 8 >= 0x7FFF {
        return None;
    }
    let mut all_pos = true;
    let mut all_neg = true;
    let thresh = (kp as i32) * 48;
    for r in 0..4 {
        let sum = row_sum_i8(&a[r * kp..(r + 1) * kp]);
        if sum > -thresh {
            all_pos = false;
        }
        if sum < thresh {
            all_neg = false;
        }
        if !all_pos && !all_neg {
            return None;
        }
    }
    if all_pos {
        Some(false)
    } else if all_neg {
        Some(true)
    } else {
        None
    }
}

/// Transform 4 rows of `a` into `u_dst` (`a + 128` or `127 - a`) and collect
/// encoded bad pair/quad entries `(idx << 1) | needs_split`, terminated by `u16::MAX` sentinel.
#[target_feature(enable = "avx2,fma")]
pub(super) fn prepare_u_runs(
    a: &[i8],
    kp: usize,
    neg: bool,
    pair_mode: bool,
    u_dst: &mut [u8],
    bad: &mut Vec<u16>,
) -> bool {
    let total = 4 * kp;
    assert!(a.len() >= total && u_dst.len() >= total);
    let main32 = total - total % 32;
    let dst_ptr = u_dst.as_mut_ptr();
    if !neg {
        let x80 = _mm256_set1_epi8(-128i8);
        let mut i = 0;
        while i < main32 {
            // SAFETY: i + 32 <= total <= a.len() and u_dst.len().
            unsafe {
                let v = _mm256_loadu_si256(a.as_ptr().add(i).cast());
                _mm256_storeu_si256(dst_ptr.add(i).cast(), _mm256_xor_si256(v, x80));
            }
            i += 32;
        }
        for i in main32..total {
            u_dst[i] = (a[i] as u8) ^ 0x80;
        }
    } else {
        let c127 = _mm256_set1_epi8(127i8);
        let mut i = 0;
        while i < main32 {
            // SAFETY: i + 32 <= total <= a.len() and u_dst.len().
            unsafe {
                let v = _mm256_loadu_si256(a.as_ptr().add(i).cast());
                _mm256_storeu_si256(dst_ptr.add(i).cast(), _mm256_sub_epi8(c127, v));
            }
            i += 32;
        }
        for i in main32..total {
            u_dst[i] = (127i16 - i16::from(a[i])) as u8;
        }
    }
    let u = &u_dst[..total];

    let start = bad.len();
    if pair_mode {
        let pairs = kp / 8;
        let max_bad = (pairs / 3).max(4);
        for pi in 0..pairs {
            let k0 = pi * 8;
            let mut ok = true;
            let mut split = false;
            for m in 0..4 {
                let s = &u[m * kp + k0..m * kp + k0 + 8];
                let e0 = u16::from(s[0]) + u16::from(s[1]);
                let o0 = u16::from(s[2]) + u16::from(s[3]);
                let e1 = u16::from(s[4]) + u16::from(s[5]);
                let o1 = u16::from(s[6]) + u16::from(s[7]);
                if e0 + e1 > MAX_SAFE_I16_SUM || o0 + o1 > MAX_SAFE_I16_SUM {
                    ok = false;
                    if e0 > MAX_SAFE_I16_SUM
                        || o0 > MAX_SAFE_I16_SUM
                        || e1 > MAX_SAFE_I16_SUM
                        || o1 > MAX_SAFE_I16_SUM
                    {
                        split = true;
                        break;
                    }
                }
            }
            if !ok {
                bad.push(((pi as u16) << 1) | u16::from(split));
                if bad.len() - start > max_bad {
                    bad.truncate(start);
                    return false;
                }
            }
        }
    } else {
        let quads = kp / 16;
        let max_bad = (quads / 2).max(4);
        for q in 0..quads {
            let k0 = q * 16;
            let mut ok = true;
            let mut split = false;
            for m in 0..4 {
                let s = &u[m * kp + k0..m * kp + k0 + 16];
                let mut e = 0u16;
                let mut o = 0u16;
                for j in 0..4 {
                    let ej = u16::from(s[4 * j]) + u16::from(s[4 * j + 1]);
                    let oj = u16::from(s[4 * j + 2]) + u16::from(s[4 * j + 3]);
                    if ej > MAX_SAFE_I16_SUM || oj > MAX_SAFE_I16_SUM {
                        split = true;
                    }
                    e += ej;
                    o += oj;
                }
                if e > MAX_SAFE_I16_SUM || o > MAX_SAFE_I16_SUM {
                    ok = false;
                    if split {
                        break;
                    }
                }
            }
            if !ok {
                bad.push(((q as u16) << 1) | u16::from(split));
                if bad.len() - start > max_bad {
                    bad.truncate(start);
                    return false;
                }
            }
        }
    }
    bad.push(u16::MAX);
    true
}

/// Scan `a_abs` (zero copy!) for a signed 4-row tile and collect bad pair indices terminated by
/// `u16::MAX`. Returns `true` if `<= 60%` of pairs are bad (so paired path wins).
#[inline]
pub(super) fn prepare_signed_runs(a_abs: &[u8], kp: usize, bad: &mut Vec<u16>) -> bool {
    let pairs = kp / 8;
    if pairs < 2 || pairs >= u16::MAX as usize {
        return false;
    }
    assert!(a_abs.len() >= 4 * kp);
    let start = bad.len();
    let max_bad = (pairs * 3 / 5).max(2);
    for pi in 0..pairs {
        let k0 = pi * 8;
        let mut ok = true;
        for m in 0..4 {
            let s = &a_abs[m * kp + k0..m * kp + k0 + 8];
            let e = u16::from(s[0]) + u16::from(s[1]) + u16::from(s[4]) + u16::from(s[5]);
            let o = u16::from(s[2]) + u16::from(s[3]) + u16::from(s[6]) + u16::from(s[7]);
            if e > MAX_SAFE_I16_SUM || o > MAX_SAFE_I16_SUM {
                ok = false;
                break;
            }
        }
        if !ok {
            bad.push(pi as u16);
            if bad.len() - start > max_bad {
                bad.truncate(start);
                return false;
            }
        }
    }
    bad.push(u16::MAX);
    true
}

/// Scan `a_abs` (zero copy!) for a signed 4-row tile into 4-group quads (`kp / 16`) and collect
/// encoded bad quad entries `(q << 1) | needs_single`, terminated by `u16::MAX`:
/// - `needs_single == 0`: both 2-group sub-pairs satisfy `<= 258` (cold label `3:` runs 2 pairs).
/// - `needs_single == 1`: at least one sub-pair exceeds `258` (cold label `5:` runs 4 singles).
///
/// Returns `true` if `<= 33%` of quads are bad (so 4-group quad beats 2-group `SignedPair`).
#[inline]
pub(super) fn prepare_signed_quad_runs(a_abs: &[u8], kp: usize, bad: &mut Vec<u16>) -> bool {
    let quads = kp / 16;
    if !(2..0x7FFF).contains(&quads) {
        return false;
    }
    assert!(a_abs.len() >= 4 * kp);
    let start = bad.len();
    let max_bad = (quads / 3).max(2);
    for q in 0..quads {
        let k0 = q * 16;
        let mut ok = true;
        let mut needs_single = false;
        for m in 0..4 {
            let s = &a_abs[m * kp + k0..m * kp + k0 + 16];
            let e0 = u16::from(s[0]) + u16::from(s[1]) + u16::from(s[4]) + u16::from(s[5]);
            let o0 = u16::from(s[2]) + u16::from(s[3]) + u16::from(s[6]) + u16::from(s[7]);
            let e1 = u16::from(s[8]) + u16::from(s[9]) + u16::from(s[12]) + u16::from(s[13]);
            let o1 = u16::from(s[10]) + u16::from(s[11]) + u16::from(s[14]) + u16::from(s[15]);
            if e0 + e1 > MAX_SAFE_I16_SUM || o0 + o1 > MAX_SAFE_I16_SUM {
                ok = false;
                if e0 > MAX_SAFE_I16_SUM
                    || o0 > MAX_SAFE_I16_SUM
                    || e1 > MAX_SAFE_I16_SUM
                    || o1 > MAX_SAFE_I16_SUM
                {
                    needs_single = true;
                    break;
                }
            }
        }
        if !ok {
            bad.push(((q as u16) << 1) | u16::from(needs_single));
            if bad.len() - start > max_bad {
                bad.truncate(start);
                return false;
            }
        }
    }
    bad.push(u16::MAX);
    true
}

#[path = "int8_fast_epilogue.rs"]
mod epilogue;
pub(crate) use epilogue::compute_qsum;
pub(super) use epilogue::{
    accum_u_group_exact, epilogue_store, epilogue_store_preloaded, epilogue_u_store_preloaded,
};

#[cfg(test)]
#[path = "int8_fast_prep_tests.rs"]
mod tests;
