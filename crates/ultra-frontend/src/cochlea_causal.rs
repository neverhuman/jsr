//! Fast, strictly causal, 0-ULP cross-ISA acoustic feature expansion (`cochlea_v6`).
//!
//! Designed to add high-leverage acoustic cues at `< 1.5%` CPU and `0 ms` extra algorithmic
//! lookahead by reusing the already-computed 512-pt complex RFFT and pre-log mel energies from
//! [`TrainerMelConfig::frame_f32_portable_spectrum`]:
//!
//! - **Ch0 (`log_mel`, 80-d):** Bit-identical to [`crate::TrainerLogMel`].
//! - **Ch1 (`dual_pcen`, 80-d):** Zero-extra-FFT Dual-`tau` `sqrt`-PCEN (`tau_f = 60 ms`,
//!   `tau_s = 400 ms`, `r = 0.5` using exact IEEE `f64::sqrt`, cold-start floor prior).
//! - **Ch2 (`transient_10ms`, 80-d):** Trailing 160-sample (10 ms) 256-pt portable RFFT mel
//!   contrast `ln(E_10ms + 1e-6) - ln(E_25ms + 1e-6)` with zero extra lookahead, sharpening
//!   word-initial stops and plosives.
//! - **Side (`phase_if8`, 24-d = 16 Re/Im + 8 validity bits):** Zero-extra-FFT carrier-compensated
//!   temporal phase coherence `X_t[k] * conj(X_{t-1}[k]) * exp(-j 2 pi k H / 512)` pooled over
//!   8 fixed Hz bands `[80, 200, 400, 800, 1500, 2500, 4000, 6000, 7800]`. Strictly masked
//!   invalid at `t = 0` and after continuity gaps/sleep wakes.
#![forbid(unsafe_code)]

use std::sync::Arc;

use crate::mel::{FFT_SIZE, HOP_SAMPLES, MEL_BINS, WIN_SAMPLES};
use crate::portable_math::{
    build_portable_fft_bitrev, build_portable_fft_twiddles, fft_in_place_portable_with_bitrev,
    ln_portable_f32, power_f32_from_complex_f64, sin_cos_portable,
};
use crate::trainer_mel::{TrainerMelConfig, SPEC_BINS};

/// 10 ms trailing transient window (160 samples at 16 kHz = exact zero extra lookahead).
pub const TRANSIENT_WIN: usize = HOP_SAMPLES;
/// 256-point FFT for the 10 ms trailing transient branch.
pub const TRANSIENT_FFT: usize = 256;
pub const TRANSIENT_BINS: usize = TRANSIENT_FFT / 2 + 1;
/// 8 harmonic/phase bands -> 16 (Re, Im) + 8 validity bits = 24 floats.
pub const PHASE_BANDS: usize = 8;
pub const PHASE_IF8_DIMS: usize = PHASE_BANDS * 3;

/// Fixed Hz edges for the 8 `Harmonic-IF-8` phase-coherence bands (512-pt FFT @ 16 kHz, 31.25 Hz/bin).
const PHASE_BAND_EDGES_HZ: [f64; PHASE_BANDS + 1] = [
    80.0, 200.0, 400.0, 800.0, 1500.0, 2500.0, 4000.0, 6000.0, 7800.0,
];

/// Immutable configuration for [`StreamingCochleaV6`].
#[derive(Debug, Clone)]
pub struct CochleaV6Config {
    pub mel_cfg: Arc<TrainerMelConfig>,
    /// Fast PCEN IIR weight (`1 - exp(-0.01 / 0.060)`).
    pub lambda_fast: f64,
    /// Slow PCEN IIR weight (`1 - exp(-0.01 / 0.400)`).
    pub lambda_slow: f64,
    pub pcen_eps: f64,
    pub pcen_delta: f64,
    /// Cold-start smoother prior to prevent frame-0 transient spikes.
    pub cold_prior: f64,
    pub enable_transient_10ms: bool,
    pub enable_phase_if8: bool,
    // Precomputed portable 256-pt transient FFT & sparse mel tables.
    win_10ms: [f32; TRANSIENT_WIN],
    tw256_re: [f64; TRANSIENT_FFT],
    tw256_im: [f64; TRANSIENT_FFT],
    bitrev256: Vec<(u16, u16)>,
    fbank256_sparse: Vec<(u16, f64)>,
    fbank256_offsets: [u16; MEL_BINS + 1],
    // Precomputed carrier-compensation phasor `exp(-j 2 pi k H / 512)` for `k in 0..SPEC_BINS`.
    carrier_re: [f64; SPEC_BINS],
    carrier_im: [f64; SPEC_BINS],
    band_bin_ranges: [(usize, usize); PHASE_BANDS],
}

impl CochleaV6Config {
    pub fn new(mel_cfg: Arc<TrainerMelConfig>) -> Self {
        let mut win_10ms = [0.0f32; TRANSIENT_WIN];
        for (n, slot) in win_10ms.iter_mut().enumerate() {
            let ang = 2.0 * std::f64::consts::PI * (n as f64) / ((TRANSIENT_WIN - 1) as f64);
            let (_, c) = sin_cos_portable(ang);
            *slot = (0.5 - 0.5 * c) as f32;
        }
        let (tw256_re, tw256_im) = build_portable_fft_twiddles::<TRANSIENT_FFT>();
        let bitrev256 = build_portable_fft_bitrev::<TRANSIENT_FFT>();

        // Build sparse 129x80 HTK mel filterbank for 256-pt FFT (20..7600 Hz).
        let hz_to_mel = |f: f64| 1127.0 * (1.0 + f / 700.0).ln();
        let mel: Vec<f64> = (0..TRANSIENT_BINS)
            .map(|k| hz_to_mel((k as f64) * 8000.0 / ((TRANSIENT_BINS - 1) as f64)))
            .collect();
        let (lo_m, hi_m) = (hz_to_mel(20.0), hz_to_mel(7600.0));
        let edges: Vec<f64> = (0..MEL_BINS + 2)
            .map(|i| lo_m + (hi_m - lo_m) * (i as f64) / ((MEL_BINS + 1) as f64))
            .collect();
        let mut fbank256_sparse = Vec::with_capacity(TRANSIENT_BINS * 3);
        let mut fbank256_offsets = [0u16; MEL_BINS + 1];
        for b in 0..MEL_BINS {
            fbank256_offsets[b] = fbank256_sparse.len() as u16;
            let (lo, mid, hi) = (edges[b], edges[b + 1], edges[b + 2]);
            for (k, &mk) in mel.iter().enumerate() {
                let w = ((mk - lo) / (mid - lo))
                    .min((hi - mk) / (hi - mid))
                    .max(0.0);
                if w > 0.0 {
                    fbank256_sparse.push((k as u16, w));
                }
            }
        }
        fbank256_offsets[MEL_BINS] = fbank256_sparse.len() as u16;

        let mut carrier_re = [1.0f64; SPEC_BINS];
        let mut carrier_im = [0.0f64; SPEC_BINS];
        for k in 0..SPEC_BINS {
            let ang =
                -2.0 * std::f64::consts::PI * (k as f64) * (HOP_SAMPLES as f64) / (FFT_SIZE as f64);
            let (s, c) = sin_cos_portable(ang);
            carrier_re[k] = c;
            carrier_im[k] = s;
        }

        let bin_hz = 16_000.0 / (FFT_SIZE as f64);
        let mut band_bin_ranges = [(1usize, 1usize); PHASE_BANDS];
        for b in 0..PHASE_BANDS {
            let k_lo = ((PHASE_BAND_EDGES_HZ[b] / bin_hz).ceil() as usize).clamp(1, SPEC_BINS - 2);
            let k_hi =
                ((PHASE_BAND_EDGES_HZ[b + 1] / bin_hz).floor() as usize).clamp(k_lo, SPEC_BINS - 2);
            band_bin_ranges[b] = (k_lo, k_hi + 1);
        }

        Self {
            mel_cfg,
            lambda_fast: 0.153_518_275_109_385_98,
            lambda_slow: 0.024_690_087_971_667_385,
            pcen_eps: 1e-6,
            pcen_delta: 2.0,
            cold_prior: 1e-3,
            enable_transient_10ms: true,
            enable_phase_if8: true,
            win_10ms,
            tw256_re,
            tw256_im,
            bitrev256,
            fbank256_sparse,
            fbank256_offsets,
            carrier_re,
            carrier_im,
            band_bin_ranges,
        }
    }
}

/// One 10 ms frame emitted by [`StreamingCochleaV6`].
#[derive(Debug, Clone)]
pub struct CochleaV6Frame {
    /// Ch0: bit-exact `TrainerLogMel` + GlobalCMVN.
    pub log_mel: [f32; MEL_BINS],
    /// Ch1: zero-extra-FFT Dual-`tau` `sqrt`-PCEN.
    pub dual_pcen: [f32; MEL_BINS],
    /// Ch2: trailing 10 ms transient contrast `ln(E_10ms + 1e-6) - ln(E_25ms + 1e-6)`.
    pub transient_10ms: [f32; MEL_BINS],
    /// Side: 16 carrier-compensated Re/Im phase coherence values + 8 validity flags (`0.0`/`1.0`).
    pub phase_if8: [f32; PHASE_IF8_DIMS],
    /// Pre-log linear 80-bin mel energies (for `RegimeEstimator` reuse).
    pub mel_energy: [f32; MEL_BINS],
}

/// Strictly causal streaming `cochlea_v6` extractor.
#[derive(Debug, Clone)]
pub struct StreamingCochleaV6 {
    cfg: Arc<CochleaV6Config>,
    buf: Vec<f32>,
    read_pos: usize,
    m_fast: [f64; MEL_BINS],
    m_slow: [f64; MEL_BINS],
    pcen_primed: bool,
    prev_re: [f64; SPEC_BINS],
    prev_im: [f64; SPEC_BINS],
    has_prev_spec: bool,
    frames_emitted: u64,
}

impl StreamingCochleaV6 {
    pub fn new(cfg: Arc<CochleaV6Config>) -> Self {
        Self {
            cfg,
            buf: Vec::with_capacity(WIN_SAMPLES * 4),
            read_pos: 0,
            m_fast: [0.0; MEL_BINS],
            m_slow: [0.0; MEL_BINS],
            pcen_primed: false,
            prev_re: [0.0; SPEC_BINS],
            prev_im: [0.0; SPEC_BINS],
            has_prev_spec: false,
            frames_emitted: 0,
        }
    }

    pub fn frames_emitted(&self) -> u64 {
        self.frames_emitted
    }

    /// Reset all temporal state at a sleep-wake or stream-endpoint boundary.
    pub fn reset_at_boundary(&mut self) {
        self.buf.clear();
        self.read_pos = 0;
        self.m_fast = [0.0; MEL_BINS];
        self.m_slow = [0.0; MEL_BINS];
        self.pcen_primed = false;
        self.prev_re = [0.0; SPEC_BINS];
        self.prev_im = [0.0; SPEC_BINS];
        self.has_prev_spec = false;
    }

    /// Mark an audio continuity gap so the next frame's phase-coherence validity bits are `0.0`.
    pub fn mark_continuity_gap(&mut self) {
        self.has_prev_spec = false;
    }

    /// Push 16 kHz mono PCM16 samples and emit every complete causal 10 ms [`CochleaV6Frame`].
    pub fn push_i16(&mut self, pcm: &[i16]) -> Vec<CochleaV6Frame> {
        self.buf.reserve(pcm.len());
        for &s in pcm {
            self.buf.push(f32::from(s) / 32_768.0);
        }
        let mut out = Vec::new();
        let mut frame = [0.0f32; WIN_SAMPLES];
        while self.buf.len() - self.read_pos >= WIN_SAMPLES {
            let start = self.read_pos;
            frame.copy_from_slice(&self.buf[start..start + WIN_SAMPLES]);
            out.push(self.process_window(&frame));
            self.read_pos += HOP_SAMPLES;
            self.frames_emitted += 1;
        }
        if self.read_pos >= WIN_SAMPLES * 2 {
            self.buf.drain(..self.read_pos);
            self.read_pos = 0;
        }
        out
    }

    fn process_window(&mut self, frame: &[f32]) -> CochleaV6Frame {
        let spec = self.cfg.mel_cfg.frame_f32_portable_spectrum(frame);

        // Ch1: Dual-tau sqrt-PCEN (zero extra FFTs, zero powf).
        let mut dual_pcen = [0.0f32; MEL_BINS];
        let sqrt_delta = self.cfg.pcen_delta.sqrt();
        for (b, slot) in dual_pcen.iter_mut().enumerate() {
            let e = f64::from(spec.mel_energy[b]).max(0.0);
            if !self.pcen_primed {
                let init = e.max(self.cfg.cold_prior);
                self.m_fast[b] = init;
                self.m_slow[b] = init;
            } else {
                self.m_fast[b] =
                    (1.0 - self.cfg.lambda_fast) * self.m_fast[b] + self.cfg.lambda_fast * e;
                self.m_slow[b] =
                    (1.0 - self.cfg.lambda_slow) * self.m_slow[b] + self.cfg.lambda_slow * e;
            }
            let pf = (e / (self.cfg.pcen_eps + self.m_fast[b].sqrt()) + self.cfg.pcen_delta).sqrt()
                - sqrt_delta;
            let ps = (e / (self.cfg.pcen_eps + self.m_slow[b].sqrt()) + self.cfg.pcen_delta).sqrt()
                - sqrt_delta;
            *slot = (0.5 * (pf + ps)) as f32;
        }
        self.pcen_primed = true;

        // Ch2: Trailing 10 ms (160 samples) 256-pt RFFT contrast (0 ms added lookahead).
        let mut transient_10ms = [0.0f32; MEL_BINS];
        if self.cfg.enable_transient_10ms {
            let tail = &frame[WIN_SAMPLES - TRANSIENT_WIN..WIN_SAMPLES];
            let mean =
                (tail.iter().map(|&x| f64::from(x)).sum::<f64>() / (TRANSIENT_WIN as f64)) as f32;
            let mut re256 = [0.0f64; TRANSIENT_FFT];
            let mut im256 = [0.0f64; TRANSIENT_FFT];
            for i in 0..TRANSIENT_WIN {
                re256[i] = f64::from((tail[i] - mean) * self.cfg.win_10ms[i]);
            }
            fft_in_place_portable_with_bitrev::<TRANSIENT_FFT>(
                &mut re256,
                &mut im256,
                &self.cfg.tw256_re,
                &self.cfg.tw256_im,
                &self.cfg.bitrev256,
            );
            let mut p256 = [0.0f64; TRANSIENT_BINS];
            for k in 0..TRANSIENT_BINS {
                p256[k] = f64::from(power_f32_from_complex_f64(re256[k], im256[k]));
            }
            let floor = self.cfg.mel_cfg.log_floor;
            for (b, slot) in transient_10ms.iter_mut().enumerate() {
                let lo = self.cfg.fbank256_offsets[b] as usize;
                let hi = self.cfg.fbank256_offsets[b + 1] as usize;
                let mut e10 = 0.0f64;
                for &(k, w) in &self.cfg.fbank256_sparse[lo..hi] {
                    e10 += p256[k as usize] * w;
                }
                let l10 = ln_portable_f32((e10 as f32) + floor);
                let l25 = ln_portable_f32(spec.mel_energy[b] + floor);
                *slot = l10 - l25;
            }
        }

        // Side: Zero-extra-FFT carrier-compensated temporal phase coherence (`Harmonic-IF-8`).
        let mut phase_if8 = [0.0f32; PHASE_IF8_DIMS];
        if self.cfg.enable_phase_if8 && self.has_prev_spec {
            for b in 0..PHASE_BANDS {
                let (k0, k1) = self.cfg.band_bin_ranges[b];
                let mut sum_re = 0.0f64;
                let mut sum_im = 0.0f64;
                let mut sum_norm = 0.0f64;
                for k in k0..k1 {
                    let xr = spec.spec_re[k];
                    let xi = spec.spec_im[k];
                    let pr = self.prev_re[k];
                    let pi = self.prev_im[k];
                    // X_t * conj(X_{t-1})
                    let cr = xr * pr + xi * pi;
                    let ci = xi * pr - xr * pi;
                    // Remove bin-center carrier advance exp(-j 2 pi k H / 512)
                    let rr = cr * self.cfg.carrier_re[k] - ci * self.cfg.carrier_im[k];
                    let ri = cr * self.cfg.carrier_im[k] + ci * self.cfg.carrier_re[k];
                    sum_re += rr;
                    sum_im += ri;
                    let p_cur = xr * xr + xi * xi;
                    let p_prv = pr * pr + pi * pi;
                    sum_norm += (p_cur * p_prv).sqrt();
                }
                if sum_norm > 1e-10 {
                    let inv = 1.0 / sum_norm;
                    phase_if8[2 * b] = (sum_re * inv).clamp(-1.0, 1.0) as f32;
                    phase_if8[2 * b + 1] = (sum_im * inv).clamp(-1.0, 1.0) as f32;
                    phase_if8[2 * PHASE_BANDS + b] = 1.0;
                }
            }
        }
        self.prev_re = spec.spec_re;
        self.prev_im = spec.spec_im;
        self.has_prev_spec = true;

        CochleaV6Frame {
            log_mel: spec.log_mel_cmvn,
            dual_pcen,
            transient_10ms,
            phase_if8,
            mel_energy: spec.mel_energy,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trainer_mel::GlobalCmvn;

    #[test]
    fn cochlea_v6_is_packet_invariant_and_matches_trainer_mel() {
        let mel_cfg =
            Arc::new(TrainerMelConfig::default_htk(GlobalCmvn::identity()).expect("default htk"));
        let cfg = Arc::new(CochleaV6Config::new(Arc::clone(&mel_cfg)));

        let pcm: Vec<i16> = (0..4_800)
            .map(|i| {
                let t = (i as f64) / 16_000.0;
                let s = (2.0 * std::f64::consts::PI * 220.0 * t).sin() * 0.5
                    + (2.0 * std::f64::consts::PI * 1100.0 * t).sin() * 0.25;
                (s * 18_000.0) as i16
            })
            .collect();

        let mut whole = StreamingCochleaV6::new(Arc::clone(&cfg));
        let f_whole = whole.push_i16(&pcm);
        assert_eq!(f_whole.len(), 28);

        let mut chunked = StreamingCochleaV6::new(Arc::clone(&cfg));
        let mut f_chunked = Vec::new();
        for ch in pcm.chunks(137) {
            f_chunked.extend(chunked.push_i16(ch));
        }
        assert_eq!(f_whole.len(), f_chunked.len());
        for (a, b) in f_whole.iter().zip(f_chunked.iter()) {
            assert_eq!(a.log_mel, b.log_mel);
            assert_eq!(a.dual_pcen, b.dual_pcen);
            assert_eq!(a.transient_10ms, b.transient_10ms);
            assert_eq!(a.phase_if8, b.phase_if8);
        }

        // Frame 0 has validity == 0.0 for all 8 phase bands; steady harmonic frames have valid == 1.0.
        assert!(f_whole[0].phase_if8[16..24].iter().all(|&v| v == 0.0));
        assert!(f_whole[5].phase_if8[16..24].contains(&1.0));
        // Ch0 is 0-ULP bit-identical to TrainerLogMel.
        let mut base = crate::TrainerLogMel::new(mel_cfg);
        let base_frames = base.push_i16(&pcm);
        assert_eq!(base_frames.len(), f_whole.len());
        for (a, b) in f_whole.iter().zip(base_frames.iter()) {
            for (&va, &vb) in a.log_mel.iter().zip(b.iter()) {
                assert_eq!(va.to_bits(), vb.to_bits());
            }
        }
    }
}
