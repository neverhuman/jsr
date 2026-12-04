//! Optional drop-in sidecar Acoustic CTC Phoneme Head (`phone_head.safetensors`).
//!
//! Runs directly on the frozen 25 Hz post-`final_norm` Conformer encoder states (`[T_chunk, d]`)
//! independently of the BPE RNN-T decoder/LM using batched SIMD `PackedF32` GEMM and reusable
//! scratch buffers (zero heap allocations per chunk; zero FLOPs when `Engine::phonemes_enabled`
//! is `false`).

use std::path::Path;

use crate::kernels::{gemm_f32, Isa, PackedF32};
use crate::safetensors::LazyTensors;
use crate::EngineError;

/// Exact 71-class CTC vocabulary (`0 = <blank>`, `1..=70 = MFA ARPAbet phones`).
pub const DEFAULT_PHONE_VOCAB: [&str; 71] = [
    "<blank>", "AA0", "AA1", "AA2", "AE0", "AE1", "AE2", "AH0", "AH1", "AH2", "AO0", "AO1", "AO2",
    "AW0", "AW1", "AW2", "AY0", "AY1", "AY2", "B", "CH", "D", "DH", "EH0", "EH1", "EH2", "ER0",
    "ER1", "ER2", "EY0", "EY1", "EY2", "F", "G", "HH", "IH0", "IH1", "IH2", "IY0", "IY1", "IY2",
    "JH", "K", "L", "M", "N", "NG", "OW0", "OW1", "OW2", "OY0", "OY1", "OY2", "P", "R", "S", "SH",
    "T", "TH", "UH0", "UH1", "UH2", "UW0", "UW1", "UW2", "V", "W", "Y", "Z", "ZH", "spn",
];

/// One CTC-collapsed acoustic phoneme emission with frame index and softmax confidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhoneEmission {
    pub phone_id: u16,
    pub frame: usize,
    pub prob_q16: u16,
}

/// Per-stream streaming CTC collapse state and reusable zero-alloc scratch buffers for [`PhoneHead`].
#[derive(Debug, Clone, Default)]
pub struct PhoneStreamState {
    pub last_id: u16,
    pub frames: usize,
    pub emissions: Vec<PhoneEmission>,
    hid: Vec<f32>,
    logits: Vec<f32>,
}

impl PhoneStreamState {
    pub fn reset(&mut self) {
        self.last_id = 0;
        self.frames = 0;
        self.emissions.clear();
    }
}

/// Compact 2-layer pointwise MLP CTC phoneme head (`d_in -> d_hid -> n_out`, ~460 KiB FP32).
#[derive(Debug, Clone)]
pub struct PhoneHead {
    pub d_in: usize,
    pub d_hid: usize,
    pub n_out: usize,
    fc1: PackedF32, // [d_hid, d_in]
    ln_w: Vec<f32>, // [d_hid]
    ln_b: Vec<f32>, // [d_hid]
    fc2: PackedF32, // [n_out, d_hid]
    vocab: Vec<String>,
}

impl PhoneHead {
    /// Load optional `phone_head.safetensors` next to the model bundle (or via `ISOSYLL_PHONE_HEAD`).
    /// Returns `Ok(None)` when absent so existing bundles stay 100% untouched.
    pub fn load_optional(root: &Path, d_model: usize) -> Result<Option<Self>, EngineError> {
        let candidate = std::env::var_os("ISOSYLL_PHONE_HEAD")
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| root.join("phone_head.safetensors"));
        if !candidate.is_file() {
            return Ok(None);
        }
        Self::load(&candidate, d_model).map(Some)
    }

    /// Load and validate a `phone_head.safetensors` file.
    pub fn load(path: &Path, expected_d_in: usize) -> Result<Self, EngineError> {
        let st = LazyTensors::open(path)?;
        let fc1_shape = st
            .shape("fc1.weight")
            .ok_or_else(|| EngineError::Format("phone_head missing fc1.weight".into()))?
            .to_vec();
        let fc2_shape = st
            .shape("fc2.weight")
            .ok_or_else(|| EngineError::Format("phone_head missing fc2.weight".into()))?
            .to_vec();
        if fc1_shape.len() != 2 || fc2_shape.len() != 2 {
            return Err(EngineError::Shape("phone_head weights must be 2D".into()));
        }
        let (d_hid, d_in) = (fc1_shape[0], fc1_shape[1]);
        let (n_out, d_hid2) = (fc2_shape[0], fc2_shape[1]);
        if d_in != expected_d_in || d_hid != d_hid2 || n_out < 2 {
            return Err(EngineError::Shape(format!(
                "phone_head dims mismatch: fc1={fc1_shape:?} fc2={fc2_shape:?} expected d_in={expected_d_in}"
            )));
        }
        let fc1_w = st.f32("fc1.weight", &[d_hid, d_in])?;
        let fc1_b = st.f32("fc1.bias", &[d_hid])?;
        let ln_w = st.f32("ln.weight", &[d_hid])?;
        let ln_b = st.f32("ln.bias", &[d_hid])?;
        let fc2_w = st.f32("fc2.weight", &[n_out, d_hid])?;
        let fc2_b = st.f32("fc2.bias", &[n_out])?;

        let vocab: Vec<String> = st
            .metadata
            .get("vocab")
            .map(|s| s.split_whitespace().map(str::to_owned).collect())
            .filter(|v: &Vec<String>| v.len() == n_out)
            .unwrap_or_else(|| {
                if n_out == DEFAULT_PHONE_VOCAB.len() {
                    DEFAULT_PHONE_VOCAB.iter().map(|&s| s.to_owned()).collect()
                } else {
                    (0..n_out).map(|i| format!("P{i}")).collect()
                }
            });

        Ok(Self {
            d_in,
            d_hid,
            n_out,
            fc1: PackedF32::pack(&fc1_w, d_hid, d_in, Some(&fc1_b)),
            ln_w,
            ln_b,
            fc2: PackedF32::pack(&fc2_w, n_out, d_hid, Some(&fc2_b)),
            vocab,
        })
    }

    /// Run streaming batched SIMD CTC phoneme decoding on `n_frames` contiguous `[n_frames, d_in]`
    /// encoder rows, reusing `state`'s scratch buffers with zero per-chunk heap allocations.
    pub fn step_chunk(
        &self,
        isa: Isa,
        enc_x: &[f32],
        n_frames: usize,
        state: &mut PhoneStreamState,
    ) {
        let need_in = n_frames * self.d_in;
        if n_frames == 0 || enc_x.len() < need_in {
            return;
        }
        let need_hid = n_frames * self.d_hid;
        if state.hid.len() < need_hid {
            state.hid.resize(need_hid, 0.0);
        }
        let need_log = n_frames * self.n_out;
        if state.logits.len() < need_log {
            state.logits.resize(need_log, 0.0);
        }

        // 1. Batched SIMD fc1 across all frames in the chunk
        gemm_f32(
            isa,
            &self.fc1,
            &enc_x[..need_in],
            n_frames,
            &mut state.hid[..need_hid],
        );

        // 2. SiLU + LayerNorm (eps = 1e-5) per frame in-place
        let inv_h = 1.0 / (self.d_hid as f32);
        for f in 0..n_frames {
            let row = &mut state.hid[f * self.d_hid..(f + 1) * self.d_hid];
            let mut sum = 0.0f32;
            for v in row.iter_mut() {
                let s = *v / (1.0 + (-*v).exp());
                *v = s;
                sum += s;
            }
            let mean = sum * inv_h;
            let mut var = 0.0f32;
            for &v in row.iter() {
                let d = v - mean;
                var += d * d;
            }
            let rstd = 1.0 / (var * inv_h + 1e-5).sqrt();
            for ((v, &lw), &lb) in row.iter_mut().zip(&self.ln_w).zip(&self.ln_b) {
                *v = (*v - mean) * rstd * lw + lb;
            }
        }

        // 3. Batched SIMD fc2 across all frames in the chunk
        gemm_f32(
            isa,
            &self.fc2,
            &state.hid[..need_hid],
            n_frames,
            &mut state.logits[..need_log],
        );

        // 4. Greedy CTC collapse + per-emission softmax confidence
        for f in 0..n_frames {
            let logits = &state.logits[f * self.n_out..(f + 1) * self.n_out];
            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (o, &acc) in logits.iter().enumerate() {
                if acc > best_val {
                    best_val = acc;
                    best_id = o;
                }
            }
            let id_u16 = best_id as u16;
            if id_u16 != 0 && id_u16 != state.last_id {
                let mut z = 0.0f32;
                for &v in logits {
                    z += (v - best_val).exp();
                }
                let prob = (1.0 / z).clamp(0.0, 1.0);
                let prob_q16 = (prob * 65535.0).round() as u16;
                state.emissions.push(PhoneEmission {
                    phone_id: id_u16,
                    frame: state.frames,
                    prob_q16,
                });
            }
            state.last_id = id_u16;
            state.frames += 1;
        }
    }

    /// Format collapsed phoneme emissions as space-separated ARPAbet (`"HH OW1 M ..."`).
    pub fn format_emissions(&self, emissions: &[PhoneEmission]) -> String {
        let mut out = String::with_capacity(emissions.len() * 4);
        for (i, e) in emissions.iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            let sym = self
                .vocab
                .get(usize::from(e.phone_id))
                .map(String::as_str)
                .unwrap_or("?");
            out.push_str(sym);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_head() -> PhoneHead {
        let (d_in, d_hid, n_out) = (8, 6, 5);
        let fc1_w: Vec<f32> = (0..d_hid * d_in)
            .map(|i| ((i as f32 * 0.37).sin()) * 0.5)
            .collect();
        let fc1_b = vec![0.05; d_hid];
        let fc2_w: Vec<f32> = (0..n_out * d_hid)
            .map(|i| ((i as f32 * 0.73).cos()) * 0.6)
            .collect();
        let fc2_b = vec![0.0, 0.2, -0.1, 0.3, 0.1];
        PhoneHead {
            d_in,
            d_hid,
            n_out,
            fc1: PackedF32::pack(&fc1_w, d_hid, d_in, Some(&fc1_b)),
            ln_w: vec![1.0; d_hid],
            ln_b: vec![0.0; d_hid],
            fc2: PackedF32::pack(&fc2_w, n_out, d_hid, Some(&fc2_b)),
            vocab: vec![
                "<blank>".into(),
                "HH".into(),
                "OW1".into(),
                "M".into(),
                "K".into(),
            ],
        }
    }

    #[test]
    fn streaming_chunk_matches_full_utterance_ctc() {
        let head = synthetic_head();
        let n_frames = 17usize;
        let enc: Vec<f32> = (0..n_frames * head.d_in)
            .map(|i| ((i as f32) * 0.19).sin() * 2.0)
            .collect();

        for isa in [Isa::Scalar, Isa::detect()] {
            let mut st_full = PhoneStreamState::default();
            head.step_chunk(isa, &enc, n_frames, &mut st_full);

            let mut st_stream = PhoneStreamState::default();
            for chunk_start in (0..n_frames).step_by(4) {
                let take = (n_frames - chunk_start).min(4);
                let slice = &enc[chunk_start * head.d_in..(chunk_start + take) * head.d_in];
                head.step_chunk(isa, slice, take, &mut st_stream);
            }

            assert_eq!(st_full.emissions, st_stream.emissions);
            assert_eq!(
                head.format_emissions(&st_full.emissions),
                head.format_emissions(&st_stream.emissions)
            );
        }
    }
}
