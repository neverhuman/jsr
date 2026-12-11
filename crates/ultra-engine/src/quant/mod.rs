//! Int8 linear layers: per-output-channel symmetric weights and per-row (per-frame) dynamic
//! symmetric activations, with an exact int32 accumulation.
//!
//! - Weights: `w_q[n][k] = round(w[n][k] / s_w[n])`, `s_w[n] = max_k |w[n][k]| / 127`, so
//!   `|w_q| <= 127`.
//! - Activations: each row `r` of every GEMM input is quantised on its own, centred on its
//!   range: `c[r] = (max + min) / 2`, `s_a[r] = (max - min) / 254`,
//!   `x_q = round_half_even((x - c) / s_a)`, `|x_q| <= 127`. Centring makes one-sided rows
//!   (post-SiLU FFN inputs) use all 255 levels. A row's numbers never depend on which other
//!   rows (streams) share the batch.
//! - Product: `y[r][n] = f32(sum_k x_q w_q) * (s_a[r] * s_w[n]) + (c[r] * wsum[n] + b[n])`,
//!   `wsum[n] = s_w[n] * sum_k w_q[n][k]` (two FMAs).
//!
//! The AVX2 kernel uses `vpmaddubsw` on `(|x_q|, sign(w_q, x_q))`: with both magnitudes at most
//! 127 a pair sums to at most 2 * 127 * 127 = 32 258 < 32 767, so the saturating i16 step never
//! saturates and the int32 result equals the scalar reference exactly.

use crate::kernels::{Isa, PackedF32, NR};

mod ternary;
pub use ternary::{linear_t, PackedT};
pub mod w4;
pub use w4::{gemm_w4, w4_kernel_wins, PackedW4};

#[cfg(target_os = "linux")]
fn advise_hugepage<T>(buf: &[T]) {
    let bytes = std::mem::size_of_val(buf);
    if bytes < 256 * 1024 {
        return;
    }
    const MADV_HUGEPAGE: core::ffi::c_int = 14;
    const PAGE: usize = 4096;
    extern "C" {
        fn madvise(
            addr: *mut core::ffi::c_void,
            len: usize,
            advice: core::ffi::c_int,
        ) -> core::ffi::c_int;
    }
    let start = buf.as_ptr() as usize;
    let aligned = start & !(PAGE - 1);
    let len = bytes + (start - aligned);
    // SAFETY: `madvise(MADV_HUGEPAGE)` is a read-only kernel page-table hint on live memory.
    unsafe {
        let _ = madvise(aligned as *mut core::ffi::c_void, len, MADV_HUGEPAGE);
    }
}

#[cfg(not(target_os = "linux"))]
fn advise_hugepage<T>(_buf: &[T]) {}

/// Largest K whose worst-case int32 sum cannot overflow, even for public callers passing
/// activation code -128 to `gemm_i8` (|a| <= 128, |w| <= 127).
pub const MAX_K: usize = (i32::MAX as usize) / (128 * 127) / KG * KG;

/// K is padded to a multiple of this (the `vpmaddubsw` + `vpmaddwd` group).
pub const KG: usize = 4;

/// How a weight row becomes codes. Both use `s_w = max |w| / 127`; they differ only in the
/// float step, which can move a value sitting next to a rounding tie by one code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightRule {
    /// `round_half_even(w * (127 / max))`: the engine's post-training rule (default path).
    Engine,
    /// `round_half_even(w / max(max / 127, 1e-8))`: `train.qat.int8_weight_ste`, for layers
    /// trained as int8 GEMMs, so the engine runs exactly the codes the trainer used.
    Trainer,
}

/// Int8 weights packed as `data[p][kg][j][4]` = `w_q[p*16 + j][4 kg .. 4 kg + 4]`.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedI8 {
    pub(crate) n: usize,
    pub(crate) k: usize,
    /// `k` rounded up to a multiple of [`KG`].
    pub(crate) kp: usize,
    pub(crate) data: Vec<i8>,
    /// Per-output-channel scale, padded to whole panels (zero in padding).
    pub(crate) scale: Vec<f32>,
    /// Per-output-channel sum of dequantised weights (`scale * sum_k w_q`), padded.
    pub(crate) wsum: Vec<f32>,
    /// Per-output-channel integer weight sum (`sum_k w_q`), padded to whole panels; populated
    /// only when AVX-512 VNNI is available (zero extra memory on AVX2/NEON/scalar hosts).
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) qsum: Vec<i32>,
    pub(crate) bias: Vec<f32>,
    /// Optional second packing of the same codes for the aarch64 i8mm `smmla` kernel
    /// (`[panel][k/8][col pair][2 cols][8 k]`); empty where unused.
    pub(crate) mm: Vec<i8>,
}

impl PackedI8 {
    pub fn n(&self) -> usize {
        self.n
    }

    pub fn k(&self) -> usize {
        self.k
    }

    /// Padded row stride of quantised activations.
    pub fn kp(&self) -> usize {
        self.kp
    }

    pub fn panels(&self) -> usize {
        self.n.div_ceil(NR)
    }

    /// True when the weight codes were released because a W4 twin serves every row count
    /// (see `Model::slim_w4_oracles`): only scales, sums and bias remain.
    pub fn is_hollow(&self) -> bool {
        self.data.is_empty() && self.mm.is_empty()
    }

    /// Release the canonical int8 codes (`data`, and the VNNI `qsum`); with `keep_mm` the
    /// aarch64 `mm` packing stays and the NEON int8 kernel runs every row count from it.
    pub(crate) fn release_codes(&mut self, keep_mm: bool) {
        self.data = Vec::new();
        self.qsum = Vec::new();
        if !keep_mm {
            self.mm = Vec::new();
        }
    }

    pub fn panel(&self, p: usize) -> &[i8] {
        &self.data[p * self.kp * NR..(p + 1) * self.kp * NR]
    }

    /// Quantise row-major `w` (`n x k`) with an optional bias (engine rule).
    pub fn quantize(w: &[f32], n: usize, k: usize, bias: Option<&[f32]>) -> Self {
        Self::quantize_with(w, n, k, bias, WeightRule::Engine)
    }

    /// Quantise row-major `w` (`n x k`) with an optional bias under `rule`.
    pub fn quantize_with(
        w: &[f32],
        n: usize,
        k: usize,
        bias: Option<&[f32]>,
        rule: WeightRule,
    ) -> Self {
        assert!(n > 0 && k > 0, "PackedI8::quantize empty matrix");
        assert_eq!(
            Some(w.len()),
            n.checked_mul(k),
            "PackedI8::quantize weight length"
        );
        // |sum_k a w| <= kp * 127 * 127 must fit the int32 accumulator.
        assert!(
            k <= MAX_K,
            "PackedI8::quantize k = {k} exceeds the int32 accumulator bound {MAX_K}"
        );
        let kp = k.div_ceil(KG) * KG;
        let panels = n.div_ceil(NR);
        let len = panels
            .checked_mul(kp)
            .and_then(|v| v.checked_mul(NR))
            .expect("PackedI8::quantize size overflow");
        let mut data = vec![0i8; len];
        let mut scale = vec![0.0f32; panels * NR];
        let mut wsum = vec![0.0f32; panels * NR];
        for row in 0..n {
            let wr = &w[row * k..(row + 1) * k];
            let mx = wr.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let s = mx / 127.0;
            scale[row] = s;
            let inv = if mx > 0.0 { 127.0 / mx } else { 0.0 };
            let step = s.max(1e-8);
            let (p, j) = (row / NR, row % NR);
            let mut qsum = 0i64;
            for (kk, &v) in wr.iter().enumerate() {
                let x = match rule {
                    WeightRule::Engine => v * inv,
                    WeightRule::Trainer => v / step,
                };
                let q = x.round_ties_even().clamp(-127.0, 127.0) as i8;
                data[((p * (kp / KG) + kk / KG) * NR + j) * KG + kk % KG] = q;
                qsum += i64::from(q);
            }
            wsum[row] = qsum as f32 * s;
        }
        let mut b = vec![0.0f32; panels * NR];
        if let Some(bias) = bias {
            assert_eq!(bias.len(), n, "PackedI8::quantize bias length");
            b[..n].copy_from_slice(bias);
        }
        Self {
            n,
            k,
            kp,
            data,
            scale,
            wsum,
            qsum: Vec::new(),
            bias: b,
            mm: Vec::new(),
        }
        .with_mm()
    }

    /// Rebuild from stored packed parts (a prepared int8 artifact), validating every length,
    /// the code range (no -128) and the accumulator bound. `bias` has length `n`.
    pub fn from_parts(
        n: usize,
        k: usize,
        data: Vec<i8>,
        scale: &[f32],
        wsum: &[f32],
        bias: &[f32],
    ) -> Result<Self, crate::EngineError> {
        Self::from_parts_owned(n, k, data, scale.to_vec(), wsum.to_vec(), bias)
    }

    /// Zero-copy-ownership variant of [`PackedI8::from_parts`] taking pre-allocated `scale` and
    /// `wsum` vectors directly.
    pub fn from_parts_owned(
        n: usize,
        k: usize,
        data: Vec<i8>,
        scale: Vec<f32>,
        wsum: Vec<f32>,
        bias: &[f32],
    ) -> Result<Self, crate::EngineError> {
        let bad = |m: &str| {
            Err(crate::EngineError::Shape(format!(
                "prepared int8 {n}x{k}: {m}"
            )))
        };
        if n == 0 || k == 0 || k > MAX_K || bias.len() != n {
            return bad("dimensions");
        }
        let kp = k.div_ceil(KG) * KG;
        let panels = n.div_ceil(NR);
        if Some(data.len()) != panels.checked_mul(kp).and_then(|v| v.checked_mul(NR))
            || scale.len() != panels * NR
            || wsum.len() != panels * NR
        {
            return bad("packed lengths");
        }
        if data.contains(&i8::MIN) || scale.iter().chain(&wsum).any(|v| !v.is_finite()) {
            return bad("code range or non-finite scale");
        }
        let mut b = vec![0.0f32; panels * NR];
        b[..n].copy_from_slice(bias);
        Ok(Self {
            n,
            k,
            kp,
            data,
            scale,
            wsum,
            qsum: Vec::new(),
            bias: b,
            mm: Vec::new(),
        }
        .with_mm())
    }

    /// Add ISA-specific auxiliary buffers when supported by this CPU:
    /// - `mm`: aarch64 i8mm `smmla` packing (K a multiple of 8).
    /// - `qsum`: per-channel integer weight sums for x86 AVX-512 VNNI (`vpdpbusd` +128 bias).
    fn with_mm(mut self) -> Self {
        if crate::kernels::wants_mm_packing() && self.kp.is_multiple_of(8) {
            let (kp, panels) = (self.kp, self.panels());
            let mut mm = vec![0i8; self.data.len()];
            for p in 0..panels {
                for kk in 0..kp {
                    for j in 0..NR {
                        let src = ((p * (kp / KG) + kk / KG) * NR + j) * KG + kk % KG;
                        let dst = ((p * (kp / 8) + kk / 8) * (NR / 2) + j / 2) * 16
                            + (j % 2) * 8
                            + kk % 8;
                        mm[dst] = self.data[src];
                    }
                }
            }
            self.mm = mm;
        }
        if crate::kernels::wants_qsum() {
            self.qsum = crate::kernels::compute_qsum(&self.data, self.n, self.kp);
        }
        advise_hugepage(&self.data);
        advise_hugepage(&self.mm);
        self
    }

    /// Rebuild ISA-specific auxiliary buffers after `data` was edited in place (tests).
    #[cfg(test)]
    pub(crate) fn rebuild_mm(&mut self) {
        let me = std::mem::replace(
            self,
            Self {
                qsum: Vec::new(),
                mm: Vec::new(),
                ..self.clone()
            },
        );
        *self = Self {
            qsum: Vec::new(),
            mm: Vec::new(),
            ..me
        }
        .with_mm();
    }

    /// The i8mm packing of panel `p` (empty if not built).
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    pub(crate) fn mm_panel(&self, p: usize) -> &[i8] {
        if self.mm.is_empty() {
            &[]
        } else {
            &self.mm[p * self.kp * NR..(p + 1) * self.kp * NR]
        }
    }

    /// Packed codes, per-channel scales and weight sums (for writing a prepared artifact).
    pub fn parts(&self) -> (&[i8], &[f32], &[f32]) {
        (&self.data, &self.scale, &self.wsum)
    }

    /// Quantise the weights held by an fp32 packing (unpacks, then quantises).
    pub fn from_packed_f32(f: &PackedF32) -> Self {
        Self::from_packed_f32_with(f, WeightRule::Engine)
    }

    /// [`Self::from_packed_f32`] under `rule`.
    pub fn from_packed_f32_with(f: &PackedF32, rule: WeightRule) -> Self {
        assert!(
            f.has_weights(),
            "PackedI8::from_packed_f32 needs fp32 weights"
        );
        let mut w = vec![0.0f32; f.n * f.k];
        for row in 0..f.n {
            let (p, j) = (row / NR, row % NR);
            for kk in 0..f.k {
                w[row * f.k + kk] = f.data[(p * f.k + kk) * NR + j];
            }
        }
        Self::quantize_with(&w, f.n, f.k, Some(&f.bias[..f.n]), rule)
    }

    /// The dequantised weight `s_w[n] * w_q[n][k]` (tests and accounting).
    pub fn dequant(&self, row: usize, kk: usize) -> f32 {
        let (p, j) = (row / NR, row % NR);
        let q = self.data[((p * (self.kp / KG) + kk / KG) * NR + j) * KG + kk % KG];
        f32::from(q) * self.scale[row]
    }
}

/// Largest row count for which the pool split is used (it targets single-stream latency).
const SPLIT_MAX_ROWS: usize = 16;

/// Reusable quantisation buffers (one per worker).
#[derive(Debug, Default)]
pub struct QuantScratch {
    pub a: Vec<i8>,
    /// Precomputed `|a[i]|` populated alongside `a` on AVX2+FMA to avoid `vpabsb` in GEMM.
    pub a_abs: Vec<u8>,
    pub scale: Vec<f32>,
    pub center: Vec<f32>,
    /// 7-bit activation codes (|q| <= 63) and the paired-accumulation kernel.
    pub act7: bool,
    /// T-LUT2 int32 outputs (weight-row major).
    pub acc: Vec<i32>,
    /// Optional panel split of int8 GEMMs across a pool (single-stream latency mode).
    pub split: Option<(
        std::sync::Arc<crate::pool::GemmPool>,
        std::sync::Arc<crate::model::Model>,
    )>,
    /// Phase accounting of the worker that owns this scratch.
    pub prof: crate::prof::Prof,
}

/// Per-row centred quantisation of `rows` rows of width `k` into `a` (row stride `kp`,
/// zero padded), `scale` and `center`.
/// Ensure `q`'s row-quantization scratch buffers have room for `rows * kp` elements.
pub fn prep_quant_scratch(rows: usize, kp: usize, q: &mut QuantScratch, want_abs: bool) {
    if q.a.len() < rows * kp {
        q.a.resize(rows * kp, 0);
    }
    if want_abs && q.a_abs.len() < rows * kp {
        q.a_abs.resize(rows * kp, 0);
    }
    if q.scale.len() < rows {
        q.scale.resize(rows, 0.0);
        q.center.resize(rows, 0.0);
    }
}

fn quantize_rows(
    isa: Isa,
    x: &[f32],
    rows: usize,
    k: usize,
    kp: usize,
    q: &mut QuantScratch,
    want_abs: bool,
) {
    prep_quant_scratch(rows, kp, q, want_abs);
    let qmax = if q.act7 { 63 } else { 127 };
    if want_abs {
        for r in 0..rows {
            let xr = &x[r * k..(r + 1) * k];
            let ar = &mut q.a[r * kp..(r + 1) * kp];
            let aar = &mut q.a_abs[r * kp..(r + 1) * kp];
            (q.scale[r], q.center[r]) =
                crate::kernels::quantize_row_with_abs(isa, xr, &mut ar[..k], &mut aar[..k], qmax);
            ar[k..].fill(0);
            aar[k..].fill(0);
        }
    } else {
        for r in 0..rows {
            let xr = &x[r * k..(r + 1) * k];
            let ar = &mut q.a[r * kp..(r + 1) * kp];
            (q.scale[r], q.center[r]) = crate::kernels::quantize_row_q(isa, xr, &mut ar[..k], qmax);
            ar[k..].fill(0);
        }
    }
}

/// [`linear_i8`] for W4 weights (v6 W1): same activation quantisation and epilogue, so the
/// output equals `linear_i8` on [`PackedW4::to_packed_i8`] bit for bit.
pub fn linear_w4(
    isa: Isa,
    p: &PackedW4,
    x: &[f32],
    rows: usize,
    out: &mut [f32],
    q: &mut QuantScratch,
) {
    assert!(
        x.len() >= rows * p.k && out.len() >= rows * p.n,
        "linear_w4 lengths"
    );
    use crate::prof::Phase;
    let t = q.prof.start();
    quantize_rows(isa, x, rows, p.k, p.kp, q, false);
    q.prof.stop(Phase::Quant, t);
    linear_w4_prequant(isa, p, rows, out, q);
}

/// [`linear_w4`] using activations already quantized into `q` (zero extra quantize pass).
pub fn linear_w4_prequant(
    isa: Isa,
    p: &PackedW4,
    rows: usize,
    out: &mut [f32],
    q: &mut QuantScratch,
) {
    assert!(out.len() >= rows * p.n, "linear_w4_prequant lengths");
    use crate::prof::Phase;
    let t = q.prof.start();
    gemm_w4(
        isa,
        p,
        &q.a[..rows * p.kp],
        &q.scale[..rows],
        &q.center[..rows],
        rows,
        out,
    );
    q.prof.stop(Phase::GemmI8, t);
}

/// `out[r][n] = (sum_k x_q[r][k] w_q[n][k]) * s_a[r] * s_w[n] + c[r] * wsum[n] + b[n]`.
pub fn linear_i8(
    isa: Isa,
    p: &PackedI8,
    x: &[f32],
    rows: usize,
    out: &mut [f32],
    q: &mut QuantScratch,
) {
    assert!(
        x.len() >= rows * p.k && out.len() >= rows * p.n,
        "linear_i8 lengths"
    );
    use crate::prof::Phase;
    let use_abs = linear_i8_wants_abs(isa, p, rows, q);
    let t = q.prof.start();
    quantize_rows(isa, x, rows, p.k, p.kp, q, use_abs);
    q.prof.stop(Phase::Quant, t);
    linear_i8_prequant(isa, p, rows, out, q);
}

/// Whether `linear_i8` / `linear_i8_prequant` uses the precomputed `q.a_abs` fast path.
#[inline]
pub fn linear_i8_wants_abs(isa: Isa, p: &PackedI8, rows: usize, q: &QuantScratch) -> bool {
    let split = q.split.as_ref().is_some_and(|(pool, m)| {
        rows <= SPLIT_MAX_ROWS && p.panels() >= pool.threads() && m.packed_id(p).is_some()
    });
    !split && !q.act7 && isa == Isa::Avx2Fma
}

/// [`linear_i8`] using activations already quantized into `q` (zero extra quantize pass).
pub fn linear_i8_prequant(
    isa: Isa,
    p: &PackedI8,
    rows: usize,
    out: &mut [f32],
    q: &mut QuantScratch,
) {
    assert!(out.len() >= rows * p.n, "linear_i8_prequant lengths");
    use crate::prof::Phase;
    let split_id = q.split.as_ref().and_then(|(pool, m)| {
        (rows <= SPLIT_MAX_ROWS && p.panels() >= pool.threads()).then(|| m.packed_id(p))?
    });
    let use_abs = split_id.is_none() && !q.act7 && isa == Isa::Avx2Fma;
    let t = q.prof.start();
    match (split_id, q.split.as_ref()) {
        (Some(id), Some((pool, m))) => pool.gemm_i8(
            isa,
            m,
            id,
            &q.a[..rows * p.kp],
            &q.scale[..rows],
            &q.center[..rows],
            rows,
            q.act7,
            out,
        ),
        _ if use_abs => crate::kernels::gemm_i8_with_abs(
            isa,
            p,
            &q.a[..rows * p.kp],
            &q.a_abs[..rows * p.kp],
            &q.scale[..rows],
            &q.center[..rows],
            rows,
            out,
        ),
        _ => {
            let gemm = if q.act7 {
                crate::kernels::gemm_i8_a7
            } else {
                crate::kernels::gemm_i8
            };
            gemm(
                isa,
                p,
                &q.a[..rows * p.kp],
                &q.scale[..rows],
                &q.center[..rows],
                rows,
                out,
            );
        }
    }
    q.prof.stop(Phase::GemmI8, t);
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
