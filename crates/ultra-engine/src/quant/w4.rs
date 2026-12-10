//! W4: 4-bit mid-rise weights, per-output-channel scale, int8 activations (v6 W1).
//!
//! - Codes: each weight is a nibble `u` in `0..=15` standing for the odd integer
//!   `q = 2u - 15` in `-15..=15` (mid-rise: 16 levels, no zero level), so `w ~ q * s_w[n]`.
//! - Every `q` is a legal int8 code, so [`PackedW4::to_packed_i8`] gives an int8 layer with
//!   the same integers, scales and weight sums. The int8 engine is therefore a bit-exact
//!   oracle for any W4 model.
//! - Product: `sum_k a q = 2 * sum_k a u - 15 * sum_k a`. The epilogue is the int8 one,
//!   `f32(acc) * (s_a * s_w) + (c_a * wsum + b)`, so [`gemm_w4`] equals `gemm_i8` on the
//!   oracle bit for bit.
//! - Packing (the H51 "K2" layout): K is a multiple of 8. Panel `p` (16 output channels)
//!   holds `kp / 8` blocks of 64 bytes. Byte `j * 4 + i` of block `g` packs channel
//!   `16p + j`: column `8g + i` in the low nibble and column `8g + 4 + i` in the high one.
//!   The AVX2 kernel feeds the nibbles to `vpmaddubsw` as its unsigned operand. A pair
//!   sum is at most `2 * 15 * 128 = 3 840`, so eight of them (30 720) fit i16 and the
//!   widening to i32 is deferred over 8 column groups.

use super::{PackedI8, KG};
use crate::kernels::{Isa, NR};

/// Columns per packed block (two `KG` groups, one per nibble).
pub const W4_KB: usize = 8;
/// Largest nibble value.
pub const W4_UMAX: u8 = 15;

/// Packed W4 weights for one linear layer.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedW4 {
    pub(crate) n: usize,
    pub(crate) k: usize,
    /// `k` (a multiple of [`W4_KB`]); also the activation row stride.
    pub(crate) kp: usize,
    /// `panels * (kp / 8) * 64` bytes.
    pub(crate) data: Vec<u8>,
    pub(crate) scale: Vec<f32>,
    pub(crate) wsum: Vec<f32>,
    pub(crate) bias: Vec<f32>,
    /// aarch64 i8mm packing (empty elsewhere, or when `k` is not a multiple of 16): per panel,
    /// per 16 columns, 8 vectors of 16 bytes, vector `cp` holding channels `2cp, 2cp + 1` of
    /// the panel (8 bytes each); byte `c` of a channel's half holds column `16h + c` in the low
    /// nibble and `16h + 8 + c` in the high one. Fed raw to `usmmla` / `usdot` as the
    /// unsigned operand, so the in-register unpack is one `and` or one `ushr`.
    pub(crate) mm4: Vec<u8>,
}

/// The [`PackedW4::mm4`] layout of row-major nibbles `u` (`n x k`, `k % 16 == 0`).
pub(crate) fn pack_mm4(n: usize, k: usize, u: &[u8]) -> Vec<u8> {
    let panels = n.div_ceil(NR);
    let mut mm = vec![0u8; panels * (k / 16) * 128];
    for row in 0..n {
        let (p, j) = (row / NR, row % NR);
        for h in 0..k / 16 {
            for c in 0..8 {
                let lo = u[row * k + 16 * h + c];
                let hi = u[row * k + 16 * h + 8 + c];
                mm[(p * (k / 16) + h) * 128 + (j / 2) * 16 + (j % 2) * 8 + c] = lo | (hi << 4);
            }
        }
    }
    mm
}

#[inline]
fn byte_index(kp: usize, p: usize, kk: usize, j: usize) -> (usize, bool) {
    let blk = kk / W4_KB;
    let within = kk % W4_KB;
    (
        (p * (kp / W4_KB) + blk) * 64 + j * KG + within % KG,
        within >= KG,
    )
}

impl PackedW4 {
    pub fn n(&self) -> usize {
        self.n
    }
    pub fn k(&self) -> usize {
        self.k
    }
    pub fn kp(&self) -> usize {
        self.kp
    }
    pub fn panels(&self) -> usize {
        self.n.div_ceil(NR)
    }
    /// Resident weight bytes (nibbles plus the three per-channel f32 vectors).
    pub fn bytes(&self) -> usize {
        self.data.len()
            + self.mm4.len()
            + 4 * (self.scale.len() + self.wsum.len() + self.bias.len())
    }

    /// Build from row-major nibbles `u` (`n x k`, each `<= 15`), per-channel scales and an
    /// optional bias. `k` must be a positive multiple of 8.
    pub fn from_nibbles(
        n: usize,
        k: usize,
        u: &[u8],
        scale: &[f32],
        bias: Option<&[f32]>,
    ) -> Result<Self, crate::EngineError> {
        let bad = |m: &str| Err(crate::EngineError::Shape(format!("w4 {n}x{k}: {m}")));
        if n == 0 || k == 0 || !k.is_multiple_of(W4_KB) || k > super::MAX_K {
            return bad("dimensions (k must be a positive multiple of 8)");
        }
        if Some(u.len()) != n.checked_mul(k) || scale.len() != n {
            return bad("lengths");
        }
        if bias.is_some_and(|b| b.len() != n) {
            return bad("bias length");
        }
        if u.iter().any(|&v| v > W4_UMAX) || scale.iter().any(|s| !s.is_finite()) {
            return bad("nibble range or non-finite scale");
        }
        let kp = k;
        let panels = n.div_ceil(NR);
        let mut data = vec![0u8; panels * (kp / W4_KB) * 64];
        let mut sc = vec![0.0f32; panels * NR];
        let mut wsum = vec![0.0f32; panels * NR];
        let mut b = vec![0.0f32; panels * NR];
        for row in 0..n {
            let (p, j) = (row / NR, row % NR);
            let mut qsum = 0i64;
            for kk in 0..k {
                let v = u[row * k + kk];
                let (ix, hi) = byte_index(kp, p, kk, j);
                data[ix] |= if hi { v << 4 } else { v };
                qsum += 2 * i64::from(v) - 15;
            }
            sc[row] = scale[row];
            wsum[row] = qsum as f32 * scale[row];
        }
        if let Some(bias) = bias {
            b[..n].copy_from_slice(bias);
        }
        let mm4 = if crate::kernels::wants_mm_packing() && kp.is_multiple_of(16) {
            pack_mm4(n, k, u)
        } else {
            Vec::new()
        };
        Ok(Self {
            n,
            k,
            kp,
            data,
            scale: sc,
            wsum,
            bias: b,
            mm4,
        })
    }

    /// Round-to-nearest mid-rise quantisation of row-major `w` (`n x k`):
    /// `s = max|w| / 15`, `u = clamp(round_half_even((w / s + 15) / 2), 0, 15)`.
    pub fn quantize_rtn(
        w: &[f32],
        n: usize,
        k: usize,
        bias: Option<&[f32]>,
    ) -> Result<Self, crate::EngineError> {
        if Some(w.len()) != n.checked_mul(k) {
            return Err(crate::EngineError::Shape("w4 rtn: weight length".into()));
        }
        let mut u = vec![0u8; w.len()];
        let mut scale = vec![0.0f32; n];
        for row in 0..n {
            let wr = &w[row * k..(row + 1) * k];
            let mx = wr.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let s = mx / 15.0;
            scale[row] = s;
            let inv = if mx > 0.0 { 15.0 / mx } else { 0.0 };
            for (kk, &v) in wr.iter().enumerate() {
                let x = ((v * inv + 15.0) * 0.5).round_ties_even();
                u[row * k + kk] = x.clamp(0.0, 15.0) as u8;
            }
        }
        Self::from_nibbles(n, k, &u, &scale, bias)
    }

    /// The W4 packing of an int8 layer whose every code is odd and in `-15..=15` (a prepared
    /// artifact declared `codes: "w4"`). Scales, weight sums and bias are taken verbatim, so
    /// the result is bit-exact to `p`. Errors on any other code or on K not a multiple of 8.
    pub fn from_int8_codes(p: &PackedI8) -> Result<Self, crate::EngineError> {
        let (n, k) = (p.n, p.k);
        let bad = |m: &str| Err(crate::EngineError::Integrity(format!("w4 {n}x{k}: {m}")));
        if !k.is_multiple_of(W4_KB) {
            return bad("k is not a multiple of 8");
        }
        let mut u = vec![0u8; n * k];
        for row in 0..n {
            let (pn, j) = (row / NR, row % NR);
            for kk in 0..k {
                let q = p.data[((pn * (p.kp / KG) + kk / KG) * NR + j) * KG + kk % KG];
                if q % 2 == 0 || !(-15..=15).contains(&q) {
                    return bad("code is not an odd integer in -15..=15");
                }
                u[row * k + kk] = ((q + 15) / 2) as u8;
            }
        }
        let mut w = Self::from_nibbles(n, k, &u, &p.scale[..n], Some(&p.bias[..n]))?;
        w.wsum.copy_from_slice(&p.wsum);
        Ok(w)
    }

    /// Release the x86 K2 nibbles when the aarch64 `mm4` packing holds the same codes.
    pub(crate) fn release_k2(&mut self) {
        if !self.mm4.is_empty() {
            self.data = Vec::new();
        }
    }

    /// The nibble of channel `row`, column `kk`.
    pub fn nibble(&self, row: usize, kk: usize) -> u8 {
        if self.data.is_empty() {
            let (p, j, h, c) = (row / NR, row % NR, kk / 16, kk % 16);
            let v = self.mm4[(p * (self.kp / 16) + h) * 128 + (j / 2) * 16 + (j % 2) * 8 + c % 8];
            return if c < 8 { v & 0x0F } else { v >> 4 };
        }
        let (ix, hi) = byte_index(self.kp, row / NR, kk, row % NR);
        if hi {
            self.data[ix] >> 4
        } else {
            self.data[ix] & 0x0F
        }
    }

    /// The integer code `2u - 15` of channel `row`, column `kk`.
    pub fn code(&self, row: usize, kk: usize) -> i8 {
        2 * self.nibble(row, kk) as i8 - 15
    }

    /// The int8 layer with exactly these codes, scales, weight sums and bias (the oracle).
    pub fn to_packed_i8(&self) -> PackedI8 {
        let panels = self.panels();
        let kp8 = self.k.div_ceil(KG) * KG;
        let mut d8 = vec![0i8; panels * kp8 * NR];
        for row in 0..self.n {
            let (p, j) = (row / NR, row % NR);
            for kk in 0..self.k {
                d8[((p * (kp8 / KG) + kk / KG) * NR + j) * KG + kk % KG] = self.code(row, kk);
            }
        }
        PackedI8::from_parts_owned(
            self.n,
            self.k,
            d8,
            self.scale.clone(),
            self.wsum.clone(),
            &self.bias[..self.n],
        )
        .expect("w4 codes are valid int8")
    }
}

/// Whether the W4 kernel beats the int8 tile on its (bit-identical) oracle for `rows` rows.
/// Measured (v6 W1 `w4_bench`, whole-encoder sweep): Zen 2 AVX2 1.87-1.92x at M = 1..4;
/// Apple M3 Ultra NEON, i8mm `usmmla`/`usdot` on `mm4`: 2.5-3.2x at M = 1, 1.2-1.5x at M = 2,
/// 0.74-0.81x at M = 4 (int8 `smmla` is ALU-rich there; W4 pays 2 unpack ops per weight
/// vector). Without i8mm, `sdot`: 2.08x at M = 1, 1.00x at M = 2, 0.67x at M = 4.
pub fn w4_kernel_wins(isa: Isa, rows: usize) -> bool {
    match isa {
        Isa::Avx2Fma | Isa::Avx512Vnni => true,
        // i8mm `usmmla` on `mm4` (v6 W1.2b); without it only the M = 1 `sdot` path wins.
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => rows == 1 || (rows == 2 && crate::kernels::aarch64_neon::has_i8mm()),
        #[cfg(not(target_arch = "aarch64"))]
        Isa::Neon => rows == 1,
        _ => false,
    }
}

/// W4 GEMM with the int8 epilogue; `a` has row stride `w.kp`, `out` row stride `w.n`.
/// Bit-identical to `gemm_i8` on [`PackedW4::to_packed_i8`] for every ISA.
pub fn gemm_w4(
    isa: Isa,
    w: &PackedW4,
    a: &[i8],
    sa: &[f32],
    ca: &[f32],
    rows: usize,
    out: &mut [f32],
) {
    assert!(
        rows.checked_mul(w.kp).is_some_and(|v| a.len() >= v)
            && rows.checked_mul(w.n).is_some_and(|v| out.len() >= v)
            && sa.len() >= rows
            && ca.len() >= rows,
        "gemm_w4 lengths"
    );
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma | Isa::Avx512Vnni if Isa::Avx2Fma.is_available() => {
            crate::kernels::x86_avx2::gemm_w4(w, a, sa, ca, rows, out)
        }
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => {
            if !crate::kernels::aarch64_neon::gemm_w4(w, a, sa, ca, rows, out) {
                gemm_w4_scalar(w, a, sa, ca, rows, out);
            }
        }
        _ => gemm_w4_scalar(w, a, sa, ca, rows, out),
    }
}

/// Portable reference in the int8 scalar kernel's float order.
pub fn gemm_w4_scalar(
    w: &PackedW4,
    a: &[i8],
    sa: &[f32],
    ca: &[f32],
    rows: usize,
    out: &mut [f32],
) {
    let (n, kp) = (w.n, w.kp);
    for col in 0..n {
        for r in 0..rows {
            let ar = &a[r * kp..(r + 1) * kp];
            let (mut au, mut asum) = (0i32, 0i32);
            for (kk, &av) in ar.iter().enumerate() {
                au += i32::from(av) * i32::from(w.nibble(col, kk));
                asum += i32::from(av);
            }
            let acc = 2 * au - 15 * asum;
            let base = ca[r].mul_add(w.wsum[col], w.bias[col]);
            out[r * n + col] = (acc as f32).mul_add(sa[r] * w.scale[col], base);
        }
    }
}

#[cfg(test)]
#[path = "w4_tests.rs"]
mod tests;
