//! Model architecture metadata, weight wrappers (`Linear`, `Norm`, `Block`), and blank certificate.

use crate::kernels::PackedF32;
use crate::quant::PackedI8;

/// Validated architecture. Dense: `lower = n_blocks`, `mid = fin = 0`. Multirate (S_MR):
/// `lower` blocks at 25 Hz, a pair projection to 12.5 Hz, `mid` blocks there, a restoration
/// plus the lower-block skip, then `fin` blocks at 25 Hz.
#[derive(Debug, Clone, PartialEq)]
pub struct Arch {
    pub n_mels: usize,
    pub d: usize,
    /// Total blocks in execution order (`lower + mid + fin`).
    pub n_blocks: usize,
    pub lower: usize,
    pub mid: usize,
    pub fin: usize,
    pub heads: usize,
    pub dh: usize,
    pub ffn: usize,
    pub kernel: usize,
    pub stem_ch: usize,
    /// Frequency bins after the first / second stride-2 convolution (39 / 19 for 80 mels).
    pub f1: usize,
    pub f2: usize,
    pub chunk: usize,
    pub left: usize,
    pub post_block_norm: bool,
    pub vocab: usize,
    pub pred_emb: usize,
    pub joiner: usize,
    pub blank: usize,
    pub max_symbols: usize,
    pub ctx_init: Vec<usize>,
    pub log_floor: f32,
    pub checkpoint_sha256: String,
    pub weights_sha256: String,
    /// Stem conv 2 + projection trained as int8 GEMMs (`qat_stem = "int8"`): they run int8
    /// in every precision, with the trainer's weight rule (see `Model::apply_qat_stem`).
    pub qat_stem_int8: bool,
}

/// A linear layer `y = W x + b`: the fp32 packing always, the int8 packing when requested.
#[derive(Debug, Clone)]
pub struct Linear {
    pub f: PackedF32,
    pub q: Option<PackedI8>,
    /// Ternary layers on x86: the same codes as 2-bit T-LUT2 weights (4x smaller stream).
    pub t: Option<crate::quant::PackedT>,
    /// v6 W4 weights (mid-rise nibbles). When set, `q` holds the same codes as int8 (the
    /// oracle), so every int8 path computes bit-identical outputs.
    pub w4: Option<crate::quant::PackedW4>,
    /// Trained as an int8 GEMM (QAT): runs int8 even in the fp32 engine.
    pub qat_i8: bool,
}

impl Linear {
    pub fn from_fp32(w: &[f32], n: usize, k: usize, b: Option<&[f32]>) -> Self {
        Self::new(w, n, k, b)
    }

    pub(super) fn new(w: &[f32], n: usize, k: usize, b: Option<&[f32]>) -> Self {
        Self {
            f: PackedF32::pack(w, n, k, b),
            q: None,
            t: None,
            w4: None,
            qat_i8: false,
        }
    }

    /// Shape and bias only (its weights come from a prepared int8 artifact): the fp32
    /// weights are never materialised.
    pub(super) fn int8_only(n: usize, k: usize, b: &[f32]) -> Self {
        Self {
            f: PackedF32::bias_only(n, k, b),
            q: None,
            t: None,
            w4: None,
            qat_i8: false,
        }
    }

    /// Whether the fp32 weights are resident (false for prepared-int8 layers).
    pub fn has_fp32(&self) -> bool {
        self.f.has_weights()
    }
    pub fn n(&self) -> usize {
        self.f.n
    }
    pub fn k(&self) -> usize {
        self.f.k
    }
}

#[derive(Debug, Clone)]
pub struct Norm {
    pub g: Vec<f32>,
    pub b: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Block {
    pub ff1_norm: Norm,
    pub ff1_w1: Linear,
    pub ff1_w2: Linear,
    pub att_norm: Norm,
    pub qkv: Linear,
    pub att_out: Linear,
    pub conv_norm: Norm,
    pub pw1: Linear,
    /// Depthwise taps transposed to `[kernel][d]` so one tap is a contiguous channel vector.
    pub dw_w: Vec<f32>,
    pub dw_b: Vec<f32>,
    pub dnorm: Norm,
    pub pw2: Linear,
    pub ff2_norm: Norm,
    pub ff2_w1: Linear,
    pub ff2_w2: Linear,
    pub post_norm: Option<Norm>,
}

/// Precomputed predictor projection halves for compact vocabularies (`vocab <= 1024`, e.g.
/// BPE-500): `h0[t0] + h1[t1]` equals `W_pred @ [emb[t0], emb[t1]] + bias`, turning each
/// predictor step into a single `joiner`-float vector add (~15 ns vs a `320x512` GEMM).
#[derive(Debug, Clone)]
pub struct PredCache {
    /// `W[:, :pred_emb] @ emb[tok] + bias`, shape `[vocab][joiner]`.
    pub h0: Vec<f32>,
    /// `W[:, pred_emb:] @ emb[tok]`, shape `[vocab][joiner]`.
    pub h1: Vec<f32>,
}

/// Exact Cauchy-Schwarz blank-first certificate for the joiner output layer (`0.000%` error).
///
/// For any hidden vector `h` of length `joiner`:
/// `z_v = (w_bar . h) + (w_v - w_bar) . h + b_v <= (w_bar . h) + r_max * ||h||_2 + b_max_nonblank`
/// for all `v != blank`. Whenever `z_blank > upper` (plus FP/quant slack), `argmax == blank`
/// is mathematically certified without running the `V x joiner` joiner GEMM.
#[derive(Debug, Clone)]
pub struct BlankCert {
    pub w_blank: Vec<f32>,
    pub b_blank: f32,
    pub w_bar: Vec<f32>,
    pub r_max: f32,
    pub b_max_nonblank: f32,
    pub max_w_norm: f32,
}

impl BlankCert {
    /// Build from row-major fp32 joiner weights `w[v][j]` and biases `b[v]`.
    pub fn from_row_major(
        w: &[f32],
        b: &[f32],
        vocab: usize,
        jn: usize,
        blank: usize,
    ) -> Option<Self> {
        if vocab < 2 || jn == 0 || blank >= vocab || w.len() != vocab * jn || b.len() != vocab {
            return None;
        }
        let w_blank = w[blank * jn..(blank + 1) * jn].to_vec();
        let b_blank = b[blank];
        let mut w_bar = vec![0.0f32; jn];
        let inv_n = 1.0 / (vocab - 1) as f32;
        let mut b_max_nonblank = f32::NEG_INFINITY;
        for v in 0..vocab {
            if v == blank {
                continue;
            }
            let row = &w[v * jn..(v + 1) * jn];
            for (m, &val) in w_bar.iter_mut().zip(row) {
                *m += val * inv_n;
            }
            b_max_nonblank = b_max_nonblank.max(b[v]);
        }
        let mut r_max = 0.0f32;
        let mut max_w_norm = 0.0f32;
        for v in 0..vocab {
            let row = &w[v * jn..(v + 1) * jn];
            let mut n2 = 0.0f64;
            for &val in row {
                n2 += f64::from(val) * f64::from(val);
            }
            max_w_norm = max_w_norm.max(n2.sqrt() as f32);
            if v == blank {
                continue;
            }
            let mut d2 = 0.0f64;
            for (&val, &m) in row.iter().zip(&w_bar) {
                let d = f64::from(val) - f64::from(m);
                d2 += d * d;
            }
            r_max = r_max.max(d2.sqrt() as f32);
        }
        Some(Self {
            w_blank,
            b_blank,
            w_bar,
            r_max,
            b_max_nonblank,
            max_w_norm,
        })
    }

    /// Build from a packed int8 joiner matrix using its exact dequantised weights `w_q * scale`,
    /// streaming one row (`jn` floats) at a time to avoid a `V x jn` temporary peak allocation.
    pub fn from_packed_i8(q: &PackedI8, blank: usize) -> Option<Self> {
        use crate::kernels::NR;
        use crate::quant::KG;
        let (v, jn) = (q.n(), q.k());
        if v < 2 || jn == 0 || blank >= v {
            return None;
        }
        let unpack_row = |row: usize, dst: &mut [f32]| {
            let (p, j) = (row / NR, row % NR);
            let panel = q.panel(p);
            let s = q.scale[row];
            for (kk, slot) in dst.iter_mut().enumerate() {
                let code = panel[((kk / KG) * NR + j) * KG + kk % KG];
                *slot = f32::from(code) * s;
            }
        };
        let mut w_blank = vec![0.0f32; jn];
        unpack_row(blank, &mut w_blank);
        let b_blank = q.bias[blank];
        let mut w_bar = vec![0.0f32; jn];
        let mut row_buf = vec![0.0f32; jn];
        let inv_n = 1.0 / (v - 1) as f32;
        let mut b_max_nonblank = f32::NEG_INFINITY;
        for row in 0..v {
            if row == blank {
                continue;
            }
            unpack_row(row, &mut row_buf);
            for (m, &val) in w_bar.iter_mut().zip(&row_buf) {
                *m += val * inv_n;
            }
            b_max_nonblank = b_max_nonblank.max(q.bias[row]);
        }
        let mut r_max = 0.0f32;
        let mut max_w_norm = 0.0f32;
        for row in 0..v {
            unpack_row(row, &mut row_buf);
            let mut n2 = 0.0f64;
            for &val in &row_buf {
                n2 += f64::from(val) * f64::from(val);
            }
            max_w_norm = max_w_norm.max(n2.sqrt() as f32);
            if row == blank {
                continue;
            }
            let mut d2 = 0.0f64;
            for (&val, &m) in row_buf.iter().zip(&w_bar) {
                let d = f64::from(val) - f64::from(m);
                d2 += d * d;
            }
            r_max = r_max.max(d2.sqrt() as f32);
        }
        Some(Self {
            w_blank,
            b_blank,
            w_bar,
            r_max,
            b_max_nonblank,
            max_w_norm,
        })
    }

    /// Returns `true` ONLY when `z_blank > z_v` is mathematically certified for every `v != blank`.
    /// `int8_qmax`: `None` for FP32, `Some(127)` for 8-bit int8, `Some(63)` for 7-bit (`--act7`).
    pub fn is_certified_blank(&self, hid: &[f32], int8_qmax: Option<u8>) -> bool {
        let jn = self.w_blank.len();
        debug_assert_eq!(hid.len(), jn);
        let mut z_blank = f64::from(self.b_blank);
        let mut mu = 0.0f64;
        let mut h2 = 0.0f64;
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for ((&h, &wb), &wm) in hid.iter().zip(&self.w_blank).zip(&self.w_bar) {
            if !h.is_finite() {
                return false;
            }
            lo = lo.min(h);
            hi = hi.max(h);
            let hf = f64::from(h);
            z_blank += f64::from(wb) * hf;
            mu += f64::from(wm) * hf;
            h2 += hf * hf;
        }
        let h_norm = h2.sqrt();
        let mut margin = 1e-4f64 * (1.0 + h_norm * f64::from(self.max_w_norm));
        if let Some(qmax) = int8_qmax {
            if qmax == 0 {
                return false;
            }
            // Per-row centred int8 quantisation perturbs each element by <= scale / 2,
            // so ||x_hat - hid||_2 <= (scale / 2) * sqrt(jn) and |(w_v - w_blank).(x_hat - hid)|
            // <= scale * sqrt(jn) * max_w_norm. Exact denominator is 2 * qmax (254 or 126).
            let scale = (f64::from(hi) - f64::from(lo)) / (2.0 * f64::from(qmax));
            margin += scale * (jn as f64).sqrt() * f64::from(self.max_w_norm) + 1e-3;
        }
        let upper = mu + f64::from(self.r_max) * h_norm + f64::from(self.b_max_nonblank) + margin;
        z_blank > upper
    }
}

/// Content SHA-256 digests of the actual `arch.json`-resolved asset files loaded by
/// [`Model::load_with_mode`], independent of on-disk filenames or staging directories.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoadedAssetsIdentity {
    /// Actual SHA-256 of the loaded `files.tokens` file (regardless of filename).
    pub tokens_sha256: Option<String>,
    /// Actual SHA-256 of the loaded `files.bpe` file (when declared/loaded).
    pub bpe_sha256: Option<String>,
    /// Actual SHA-256 of the loaded `files.mel_fbank` file (regardless of filename).
    pub mel_fbank_sha256: Option<String>,
}
