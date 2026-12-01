//! Exact 128-bin Hugging Face Whisper log-Mel spectrogram (`n_fft=400`, `hop=160`, `30s=3000`
//! frames, Slaney mel filterbank, `log10` + max-8.0 clamp + `(x + 4) / 4`), pure Rust via `rustfft`.
#![forbid(unsafe_code)]

use std::f64::consts::PI;

use rustfft::num_complex::Complex;
use rustfft::FftPlanner;

pub const WHISPER_SAMPLE_RATE: usize = 16_000;
pub const WHISPER_N_FFT: usize = 400;
pub const WHISPER_HOP: usize = 160;
pub const WHISPER_CHUNK_SAMPLES: usize = 480_000; // 30 seconds
pub const WHISPER_FRAMES: usize = 3_000;
pub const WHISPER_N_MELS: usize = 128;

/// Precomputed Slaney 128-bin mel filterbank + periodic Hann window for Whisper `large-v3-turbo`.
#[derive(Debug, Clone)]
pub struct WhisperMelFrontend {
    n_mels: usize,
    n_bins: usize,
    window: Vec<f32>,
    /// Row-major `[n_mels, n_bins]`.
    mel_filters: Vec<f32>,
}

impl WhisperMelFrontend {
    pub fn new(n_mels: usize) -> Self {
        let n_bins = WHISPER_N_FFT / 2 + 1;
        // Periodic Hann window matching `torch.hann_window(400)` / OpenAI Whisper.
        let window: Vec<f32> = (0..WHISPER_N_FFT)
            .map(|n| (0.5 * (1.0 - (2.0 * PI * n as f64 / WHISPER_N_FFT as f64).cos())) as f32)
            .collect();
        let mel_filters = build_slaney_mel_filters(n_mels, WHISPER_N_FFT, WHISPER_SAMPLE_RATE);
        Self {
            n_mels,
            n_bins,
            window,
            mel_filters,
        }
    }

    pub fn n_mels(&self) -> usize {
        self.n_mels
    }

    /// Compute Whisper `[n_mels, 3000]` row-major log-Mel features from 16 kHz mono PCM16 audio
    /// (zero-padded or truncated to 30 seconds to match `WhisperFeatureExtractor`).
    pub fn compute_30s(&self, pcm_16k: &[i16]) -> Vec<f32> {
        let mut samples = vec![0.0_f32; WHISPER_CHUNK_SAMPLES];
        let copy_len = pcm_16k.len().min(WHISPER_CHUNK_SAMPLES);
        for (dst, &s) in samples[..copy_len].iter_mut().zip(&pcm_16k[..copy_len]) {
            *dst = f32::from(s) / 32768.0;
        }
        self.compute_f32_30s(&samples)
    }

    /// Compute `[n_mels, 3000]` log-Mel features from `[-1, 1]` f32 30-second audio.
    pub fn compute_f32_30s(&self, samples: &[f32]) -> Vec<f32> {
        let pad = WHISPER_N_FFT / 2;
        let len = samples.len().min(WHISPER_CHUNK_SAMPLES);
        // Reflect-pad `pad` samples on both ends (matches `torch.stft(..., center=True)`).
        let mut padded = vec![0.0_f32; WHISPER_CHUNK_SAMPLES + 2 * pad];
        padded[pad..pad + len].copy_from_slice(&samples[..len]);
        for i in 0..pad {
            let src = (pad - i).min(WHISPER_CHUNK_SAMPLES - 1);
            padded[i] = padded[pad + src];
            let tail_src = WHISPER_CHUNK_SAMPLES.saturating_sub(2 + i);
            padded[pad + WHISPER_CHUNK_SAMPLES + i] = padded[pad + tail_src];
        }

        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(WHISPER_N_FFT);
        let mut scratch = vec![Complex::new(0.0_f32, 0.0_f32); WHISPER_N_FFT];
        let mut power = vec![0.0_f32; self.n_bins];

        let mut mel = vec![0.0_f32; self.n_mels * WHISPER_FRAMES];
        let mut global_max = f32::NEG_INFINITY;

        for frame in 0..WHISPER_FRAMES {
            let start = frame * WHISPER_HOP;
            for i in 0..WHISPER_N_FFT {
                scratch[i] = Complex::new(padded[start + i] * self.window[i], 0.0);
            }
            fft.process(&mut scratch);
            for (b, c) in scratch[..self.n_bins].iter().enumerate() {
                power[b] = c.re * c.re + c.im * c.im;
            }
            for m in 0..self.n_mels {
                let frow = &self.mel_filters[m * self.n_bins..(m + 1) * self.n_bins];
                let mut acc = 0.0_f32;
                for (fv, pv) in frow.iter().zip(power.iter()) {
                    acc += fv * pv;
                }
                let log_val = acc.max(1e-10).log10();
                if log_val > global_max {
                    global_max = log_val;
                }
                mel[m * WHISPER_FRAMES + frame] = log_val;
            }
        }

        let floor = global_max - 8.0;
        for v in &mut mel {
            *v = (v.max(floor) + 4.0) * 0.25;
        }
        mel
    }

    /// Compute variable-length `[n_mels, padded_frames]` log-Mel features matching
    /// `Qwen3ASRFeatureExtractor` (`min_samples=8000`, `n_fft=400`, `hop=160`, center reflect-pad,
    /// drop final STFT frame, Slaney log10 + `(x + 4) / 4`, right-pad to a multiple of `pad_multiple`).
    /// Returns `(mel_row_major, valid_frames, padded_frames)`.
    pub fn compute_variable_len(
        &self,
        pcm_16k: &[i16],
        min_samples: usize,
        pad_multiple: usize,
    ) -> (Vec<f32>, usize, usize) {
        let len = pcm_16k.len().max(min_samples).min(WHISPER_CHUNK_SAMPLES);
        let mut samples = vec![0.0_f32; len];
        let copy_len = pcm_16k.len().min(len);
        for (dst, &s) in samples[..copy_len].iter_mut().zip(&pcm_16k[..copy_len]) {
            *dst = f32::from(s) / 32768.0;
        }
        let valid_frames = len / WHISPER_HOP;
        let mult = pad_multiple.max(1);
        let rem = valid_frames % mult;
        let padded_frames = if rem == 0 {
            valid_frames
        } else {
            valid_frames + (mult - rem)
        };

        let pad = WHISPER_N_FFT / 2;
        let mut padded = vec![0.0_f32; len + 2 * pad];
        padded[pad..pad + len].copy_from_slice(&samples);
        for i in 0..pad {
            let src = (pad - i).min(len - 1);
            padded[i] = padded[pad + src];
            let tail_src = len.saturating_sub(2 + i);
            padded[pad + len + i] = padded[pad + tail_src];
        }

        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(WHISPER_N_FFT);
        let mut scratch = vec![Complex::new(0.0_f32, 0.0_f32); WHISPER_N_FFT];
        let mut power = vec![0.0_f32; self.n_bins];

        let mut mel = vec![0.0_f32; self.n_mels * padded_frames];
        let mut global_max = f32::NEG_INFINITY;

        for frame in 0..valid_frames {
            let start = frame * WHISPER_HOP;
            for i in 0..WHISPER_N_FFT {
                scratch[i] = Complex::new(padded[start + i] * self.window[i], 0.0);
            }
            fft.process(&mut scratch);
            for (b, c) in scratch[..self.n_bins].iter().enumerate() {
                power[b] = c.re * c.re + c.im * c.im;
            }
            for m in 0..self.n_mels {
                let frow = &self.mel_filters[m * self.n_bins..(m + 1) * self.n_bins];
                let mut acc = 0.0_f32;
                for (fv, pv) in frow.iter().zip(power.iter()) {
                    acc += fv * pv;
                }
                let log_val = acc.max(1e-10).log10();
                if log_val > global_max {
                    global_max = log_val;
                }
                mel[m * padded_frames + frame] = log_val;
            }
        }

        let floor = global_max - 8.0;
        for m in 0..self.n_mels {
            let row = &mut mel[m * padded_frames..m * padded_frames + valid_frames];
            for v in row {
                *v = (v.max(floor) + 4.0) * 0.25;
            }
        }
        (mel, valid_frames, padded_frames)
    }
}

/// Slaney-normalized Mel filterbank matching `librosa.filters.mel(..., norm="slaney")` / Whisper.
fn hz_to_mel_slaney(hz: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4_f64.ln() / 27.0;
    if hz >= min_log_hz {
        min_log_mel + (hz / min_log_hz).ln() / logstep
    } else {
        hz / f_sp
    }
}

fn mel_to_hz_slaney(mel: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4_f64.ln() / 27.0;
    if mel >= min_log_mel {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    } else {
        mel * f_sp
    }
}

fn build_slaney_mel_filters(n_mels: usize, n_fft: usize, sr: usize) -> Vec<f32> {
    let n_bins = n_fft / 2 + 1;
    let f_max = sr as f64 / 2.0;
    let mel_min = hz_to_mel_slaney(0.0);
    let mel_max = hz_to_mel_slaney(f_max);
    let mut mel_pts = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let m = mel_min + (mel_max - mel_min) * (i as f64) / ((n_mels + 1) as f64);
        mel_pts.push(mel_to_hz_slaney(m));
    }
    let fft_freqs: Vec<f64> = (0..n_bins)
        .map(|b| (b as f64) * (sr as f64) / (n_fft as f64))
        .collect();

    let mut weights = vec![0.0_f32; n_mels * n_bins];
    for m in 0..n_mels {
        let f_left = mel_pts[m];
        let f_center = mel_pts[m + 1];
        let f_right = mel_pts[m + 2];
        let enorm = 2.0 / (f_right - f_left);
        for (b, &freq) in fft_freqs.iter().enumerate() {
            let lower = (freq - f_left) / (f_center - f_left);
            let upper = (f_right - freq) / (f_right - f_center);
            let w = lower.min(upper).max(0.0) * enorm;
            weights[m * n_bins + b] = w as f32;
        }
    }
    weights
}
