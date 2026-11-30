//! AVX2 INT8 fast-GEMM epilogue stores, exact U-group accumulator, and `qsum` reduction.

use std::arch::x86_64::*;

use super::{PanelEpilogue, PanelQsum, MAX_SAFE_I16_SUM, NR};

#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn epilogue_store_preloaded<const M: usize>(
    acc: &[[__m256i; 2]; M],
    ep: &PanelEpilogue,
    sa: &[f32],
    ca: &[f32],
    out: &mut [f32],
    ldo: usize,
    ncols: usize,
) {
    assert!(sa.len() >= M && ca.len() >= M && ncols <= NR);
    assert!((M - 1)
        .checked_mul(ldo)
        .and_then(|v| v.checked_add(ncols))
        .is_some_and(|need| out.len() >= need));
    for (m, acc_m) in acc.iter().enumerate() {
        let sv = _mm256_set1_ps(sa[m]);
        let cv = _mm256_set1_ps(ca[m]);
        let base0 = _mm256_fmadd_ps(cv, ep.u0, ep.b0);
        let base1 = _mm256_fmadd_ps(cv, ep.u1, ep.b1);
        let y0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(acc_m[0]),
            _mm256_mul_ps(sv, ep.s0),
            base0,
        );
        let y1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(acc_m[1]),
            _mm256_mul_ps(sv, ep.s1),
            base1,
        );
        let row = &mut out[m * ldo..];
        if ncols == NR {
            // SAFETY: row.len() >= 16 when ncols == 16 (asserted bound on out).
            unsafe {
                _mm256_storeu_ps(row.as_mut_ptr(), y0);
                _mm256_storeu_ps(row.as_mut_ptr().add(8), y1);
            }
        } else {
            let mut tmp = [0.0f32; NR];
            // SAFETY: tmp holds 16 floats.
            unsafe {
                _mm256_storeu_ps(tmp.as_mut_ptr(), y0);
                _mm256_storeu_ps(tmp.as_mut_ptr().add(8), y1);
            }
            row[..ncols].copy_from_slice(&tmp[..ncols]);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn epilogue_u_store_preloaded<const NEG: bool>(
    mut acc: [[__m256i; 2]; 4],
    qs: &PanelQsum,
    ep: &PanelEpilogue,
    sa: &[f32],
    ca: &[f32],
    out: &mut [f32],
    ldo: usize,
    ncols: usize,
) {
    if !NEG {
        let c0 = _mm256_slli_epi32::<7>(qs.q0);
        let c1 = _mm256_slli_epi32::<7>(qs.q1);
        for acc_m in &mut acc {
            acc_m[0] = _mm256_sub_epi32(acc_m[0], c0);
            acc_m[1] = _mm256_sub_epi32(acc_m[1], c1);
        }
    } else {
        let c0 = _mm256_sub_epi32(_mm256_slli_epi32::<7>(qs.q0), qs.q0);
        let c1 = _mm256_sub_epi32(_mm256_slli_epi32::<7>(qs.q1), qs.q1);
        for acc_m in &mut acc {
            acc_m[0] = _mm256_sub_epi32(c0, acc_m[0]);
            acc_m[1] = _mm256_sub_epi32(c1, acc_m[1]);
        }
    }
    epilogue_store_preloaded(&acc, ep, sa, ca, out, ldo, ncols);
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn epilogue_store<const M: usize>(
    acc: &[[__m256i; 2]; M],
    sw: &[f32],
    wsum: &[f32],
    bias: &[f32],
    sa: &[f32],
    ca: &[f32],
    out: &mut [f32],
    ldo: usize,
    ncols: usize,
) {
    let ep = PanelEpilogue::load(sw, wsum, bias);
    epilogue_store_preloaded(acc, &ep, sa, ca, out, ldo, ncols);
}

/// Exact single-group unsigned accumulate for arbitrary `u ∈ [0, 255]` (inline, zero `vzeroupper`).
///
/// # Safety
/// Caller must ensure AVX2+FMA is available and `up` points to at least 4 readable bytes.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn accum_u_group_exact(
    up: *const u8,
    w0: __m256i,
    w1: __m256i,
    ones: __m256i,
    acc: &mut [__m256i; 2],
) {
    // SAFETY: caller ensures `up` has 4 readable bytes.
    let u4 = unsafe { std::ptr::read_unaligned(up.cast::<[u8; 4]>()) };
    if u16::from(u4[0]) + u16::from(u4[1]) <= MAX_SAFE_I16_SUM
        && u16::from(u4[2]) + u16::from(u4[3]) <= MAX_SAFE_I16_SUM
    {
        let uv = _mm256_set1_epi32(i32::from_ne_bytes(u4));
        acc[0] = _mm256_add_epi32(
            acc[0],
            _mm256_madd_epi16(_mm256_maddubs_epi16(uv, w0), ones),
        );
        acc[1] = _mm256_add_epi32(
            acc[1],
            _mm256_madd_epi16(_mm256_maddubs_epi16(uv, w1), ones),
        );
    } else {
        let lo = [u4[0] >> 1, u4[1] >> 1, u4[2] >> 1, u4[3] >> 1];
        let hi = [u4[0] - lo[0], u4[1] - lo[1], u4[2] - lo[2], u4[3] - lo[3]];
        let u_lo = _mm256_set1_epi32(i32::from_ne_bytes(lo));
        let u_hi = _mm256_set1_epi32(i32::from_ne_bytes(hi));
        acc[0] = _mm256_add_epi32(
            acc[0],
            _mm256_madd_epi16(_mm256_maddubs_epi16(u_lo, w0), ones),
        );
        acc[1] = _mm256_add_epi32(
            acc[1],
            _mm256_madd_epi16(_mm256_maddubs_epi16(u_lo, w1), ones),
        );
        acc[0] = _mm256_add_epi32(
            acc[0],
            _mm256_madd_epi16(_mm256_maddubs_epi16(u_hi, w0), ones),
        );
        acc[1] = _mm256_add_epi32(
            acc[1],
            _mm256_madd_epi16(_mm256_maddubs_epi16(u_hi, w1), ones),
        );
    }
}

/// Vectorized AVX2 computation of per-channel integer weight sums `qsum` (`sum_k w_q[n][k]`),
/// bit-identical to the scalar sum.
pub(crate) fn compute_qsum(data: &[i8], n: usize, kp: usize, qsum: &mut [i32]) {
    assert!(
        crate::kernels::Isa::Avx2Fma.is_available(),
        "x86_avx2::compute_qsum requires AVX2+FMA"
    );
    // SAFETY: AVX2+FMA availability asserted immediately above.
    unsafe { compute_qsum_avx2(data, n, kp, qsum) }
}

#[target_feature(enable = "avx2,fma")]
fn compute_qsum_avx2(data: &[i8], n: usize, kp: usize, qsum: &mut [i32]) {
    let panels = n.div_ceil(NR);
    assert!(kp.is_multiple_of(4));
    let panel_elems = kp.checked_mul(NR).expect("compute_qsum panel overflow");
    let total = panels
        .checked_mul(panel_elems)
        .expect("compute_qsum total overflow");
    let meta = panels.checked_mul(NR).expect("compute_qsum meta overflow");
    assert!(data.len() == total && qsum.len() == meta);
    let groups = kp / 4;
    let ones_u8 = _mm256_set1_epi8(1);
    let ones_i16 = _mm256_set1_epi16(1);
    for p in 0..panels {
        let ncols = NR.min(n - p * NR);
        // SAFETY: (p + 1) * panel_elems <= data.len().
        let wp = unsafe { data.as_ptr().add(p * panel_elems) };
        let mut q0 = _mm256_setzero_si256();
        let mut q1 = _mm256_setzero_si256();
        for g in 0..groups {
            // SAFETY: (g + 1) * 64 <= kp * NR = panel_elems.
            unsafe {
                let w0 = _mm256_loadu_si256(wp.add(g * 64).cast());
                let w1 = _mm256_loadu_si256(wp.add(g * 64 + 32).cast());
                let s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, w0), ones_i16);
                let s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, w1), ones_i16);
                q0 = _mm256_add_epi32(q0, s0);
                q1 = _mm256_add_epi32(q1, s1);
            }
        }
        let dst = &mut qsum[p * NR..(p + 1) * NR];
        // SAFETY: dst holds NR = 16 i32 values.
        unsafe {
            _mm256_storeu_si256(dst.as_mut_ptr().cast(), q0);
            _mm256_storeu_si256(dst.as_mut_ptr().add(8).cast(), q1);
        }
        if ncols < NR {
            dst[ncols..].fill(0);
        }
    }
}
