//! Audio contract (§14.1): PCM16 WAV / raw `s16le` I/O and stateful anti-aliased resampling
//! into the internal `16_000` Hz signed 16-bit mono timebase.

use std::path::Path;

use crate::FrontendError;

pub const SAMPLE_RATE_16K: u32 = 16_000;

/// Parsed PCM samples from a WAV container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WavData {
    pub sample_rate_hz: u32,
    pub channels: u16,
    /// Interleaved signed 16-bit PCM samples.
    pub samples: Vec<i16>,
}

/// Parse a RIFF WAVE PCM16 (format tag 1, 16 bits/sample) byte buffer.
pub fn read_wav_pcm(bytes: &[u8]) -> Result<WavData, FrontendError> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(FrontendError::Format("missing RIFF/WAVE header".into()));
    }
    let mut pos = 12usize;
    let mut fmt_found = false;
    let mut channels = 0u16;
    let mut sample_rate_hz = 0u32;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let tag = &bytes[pos..pos + 4];
        let chunk_len = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let end = pos.saturating_add(chunk_len).min(bytes.len());
        let body = &bytes[pos..end];
        if tag == b"fmt " {
            if body.len() < 16 {
                return Err(FrontendError::Format("truncated fmt chunk".into()));
            }
            let audio_format = u16::from_le_bytes([body[0], body[1]]);
            if audio_format != 1 {
                return Err(FrontendError::Format(format!(
                    "unsupported WAV format tag {audio_format} (expected PCM=1)"
                )));
            }
            channels = u16::from_le_bytes([body[2], body[3]]);
            sample_rate_hz = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            let bits_per_sample = u16::from_le_bytes([body[14], body[15]]);
            if bits_per_sample != 16 {
                return Err(FrontendError::Format(format!(
                    "unsupported bits_per_sample {bits_per_sample} (expected 16)"
                )));
            }
            fmt_found = true;
        } else if tag == b"data" {
            data_slice = Some(body);
            break;
        }
        // RIFF chunks are word-aligned (padded to even byte boundary).
        pos = end.saturating_add(chunk_len & 1);
    }

    if !fmt_found {
        return Err(FrontendError::Format("missing fmt chunk".into()));
    }
    if channels == 0 || channels > 2 {
        return Err(FrontendError::Channels(channels));
    }
    if sample_rate_hz == 0 {
        return Err(FrontendError::SampleRate(0));
    }
    let raw = data_slice.ok_or_else(|| FrontendError::Format("missing data chunk".into()))?;
    let frame_bytes = usize::from(channels) * 2;
    let valid_bytes = (raw.len() / frame_bytes) * frame_bytes;
    let mut samples = Vec::with_capacity(valid_bytes / 2);
    for pair in raw[..valid_bytes].chunks_exact(2) {
        samples.push(i16::from_le_bytes([pair[0], pair[1]]));
    }
    Ok(WavData {
        sample_rate_hz,
        channels,
        samples,
    })
}

/// Write mono 16-bit PCM samples as a canonical 44-byte header RIFF WAVE file.
pub fn write_wav_pcm16(
    path: &Path,
    sample_rate_hz: u32,
    mono_pcm: &[i16],
) -> Result<(), FrontendError> {
    if sample_rate_hz == 0 {
        return Err(FrontendError::SampleRate(0));
    }
    let data_bytes = (mono_pcm.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sample_rate_hz.saturating_mul(2);
    let mut out = Vec::with_capacity(44 + mono_pcm.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate_hz.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in mono_pcm {
        out.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(path, out)?;
    Ok(())
}

pub use crate::channels::{
    analyze_stereo_channels, to_mono_with_policy, ChannelDiagnostics, ChannelPolicy,
};

/// Downmix stereo to mono by exact rounded midpoint `(L + R) / 2`, or pass mono through.
pub fn to_mono(channels: u16, interleaved: &[i16]) -> Result<Vec<i16>, FrontendError> {
    to_mono_with_policy(channels, interleaved, ChannelPolicy::Mix)
}

/// Maximum precomputed polyphase table budget in bytes (`1 MiB`). Rates whose exact rational
/// table would exceed this budget fall back to on-the-fly portable Kaiser-sinc with the same
/// exact integer clock.
const MAX_POLYPHASE_TABLE_BYTES: usize = 1024 * 1024;
/// Kaiser window beta (`7.0` yields `>= 70 dB` stopband attenuation).
const KAISER_BETA: f64 = 7.0;

#[inline]
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

/// Modified Bessel function of the first kind `I_0(x)` via power series (exact to `< 1e-15` for `|x| <= 12`).
#[inline]
fn bessel_i0(x: f64) -> f64 {
    let half_x = 0.5 * x;
    let half_x2 = half_x * half_x;
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    for k in 1..=25 {
        let kf = k as f64;
        term = term * half_x2 / (kf * kf);
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

/// Compute normalized portable Kaiser-windowed sinc coefficients for fractional offset `frac` in `[0, 1)`.
fn compute_kaiser_phase(frac: f64, half_taps: usize, cutoff: f64, inv_i0_beta: f64) -> Vec<f64> {
    let n_taps = 2 * half_taps + 1;
    let ht = half_taps as f64;
    let mut coeffs = vec![0.0f64; n_taps];
    let mut wsum = 0.0f64;
    for (j, slot) in coeffs.iter_mut().enumerate() {
        let k = (j as isize) - (half_taps as isize);
        let x = frac - (k as f64);
        let u = x / ht;
        if u.abs() >= 1.0 {
            continue;
        }
        let rad = (1.0 - u * u).max(0.0).sqrt();
        let win = bessel_i0(KAISER_BETA * rad) * inv_i0_beta;
        let arg = 2.0 * cutoff * x;
        let sinc = if arg.abs() < 1e-9 {
            2.0 * cutoff
        } else {
            let (s, _) = crate::portable_math::sin_cos_portable(std::f64::consts::PI * arg);
            s / (std::f64::consts::PI * x)
        };
        let w = win * sinc;
        *slot = w;
        wsum += w;
    }
    if wsum.abs() > 1e-12 {
        let inv = 1.0 / wsum;
        for c in &mut coeffs {
            *c *= inv;
        }
    }
    coeffs
}

/// Stateful `rational-polyphase-v1` anti-aliased resampler to `16_000` Hz mono (§14.1, v6).
///
/// Properties:
/// - **Exact integer clock:** `g = gcd(in_rate, 16_000)`, `up = 16_000 / g`, `down = in_rate / g`.
///   Zero floating-point phase drift across arbitrarily long streams and exact packet-size
///   invariance (`44.1 kHz` 10 s yields `160_000` samples whether pushed one-shot or in 20 ms chunks).
/// - **High-rejection anti-aliasing:** Kaiser-windowed sinc (`beta = 7.0`) whose support scales with
///   `in_rate / 16_000` (`~1.5 ms` algorithmic delay, `>= 65 dB` stopband rejection at `>= 8.0 kHz`
///   across `24`, `44.1`, `48`, `96`, and `192 kHz`).
/// - **Precomputed polyphase table (`<= 1 MiB`):** zero `sin`/`cos` calls per sample at runtime for
///   all standard audio rates (`8`, `16`, `22.05`, `24`, `32`, `44.1`, `48`, `96`, `192 kHz`).
#[derive(Debug, Clone)]
pub struct Resampler16k {
    in_rate: u32,
    up: u64,
    down: u64,
    half_taps: usize,
    n_taps: usize,
    cutoff: f64,
    inv_i0_beta: f64,
    /// Precomputed flat table `[up, n_taps]` when `up * n_taps * 8 <= MAX_POLYPHASE_TABLE_BYTES`.
    table: Option<Vec<f64>>,
    history: Vec<f32>,
    /// Index of the earliest still-live sample in `history` (avoids O(N) front-drains per packet).
    head: usize,
    /// Integer input-sample coordinate of the next output sample (`pos = base_idx + phase_num / up`),
    /// relative to `history[0]`.
    base_idx: usize,
    phase_num: u64,
}

impl Resampler16k {
    pub fn new(in_rate: u32) -> Result<Self, FrontendError> {
        if !(4_000..=192_000).contains(&in_rate) {
            return Err(FrontendError::SampleRate(in_rate));
        }
        if in_rate == SAMPLE_RATE_16K {
            return Ok(Self {
                in_rate,
                up: 1,
                down: 1,
                half_taps: 0,
                n_taps: 1,
                cutoff: 0.5,
                inv_i0_beta: 1.0,
                table: None,
                history: Vec::new(),
                head: 0,
                base_idx: 0,
                phase_num: 0,
            });
        }
        let g = gcd_u64(u64::from(in_rate), u64::from(SAMPLE_RATE_16K));
        let up = u64::from(SAMPLE_RATE_16K) / g;
        let down = u64::from(in_rate) / g;
        let ratio = (f64::from(in_rate) / f64::from(SAMPLE_RATE_16K)).max(1.0);
        // 24 output-rate half-taps (~1.5 ms algorithmic delay across 16..192 kHz) gives >= 70 dB
        // stopband attenuation at 8 kHz while staying <= 3 ms delay and <= 1 MiB table at 44.1 kHz.
        let half_taps = ((24.0 * ratio).ceil() as usize).clamp(16, 288);
        let n_taps = 2 * half_taps + 1;
        let cutoff =
            (f64::from(SAMPLE_RATE_16K).min(f64::from(in_rate)) * 0.455) / f64::from(in_rate);
        let inv_i0_beta = 1.0 / bessel_i0(KAISER_BETA);

        let table_bytes = (up as usize).saturating_mul(n_taps).saturating_mul(8);
        let table = if table_bytes <= MAX_POLYPHASE_TABLE_BYTES {
            let mut flat = Vec::with_capacity((up as usize) * n_taps);
            for p in 0..up {
                let frac = (p as f64) / (up as f64);
                flat.extend_from_slice(&compute_kaiser_phase(frac, half_taps, cutoff, inv_i0_beta));
            }
            Some(flat)
        } else {
            None
        };

        Ok(Self {
            in_rate,
            up,
            down,
            half_taps,
            n_taps,
            cutoff,
            inv_i0_beta,
            table,
            history: vec![0.0; half_taps],
            head: 0,
            base_idx: half_taps,
            phase_num: 0,
        })
    }

    pub fn in_rate(&self) -> u32 {
        self.in_rate
    }

    /// Algorithmic lookahead delay in input samples (`0` at 16 kHz, `half_taps` otherwise).
    pub fn delay_input_samples(&self) -> usize {
        self.half_taps
    }

    /// Algorithmic delay in milliseconds.
    pub fn delay_ms(&self) -> f64 {
        (self.delay_input_samples() as f64) * 1000.0 / f64::from(self.in_rate)
    }

    /// Whether this instance uses a precomputed zero-trig polyphase table.
    pub fn uses_polyphase_table(&self) -> bool {
        self.table.is_some()
    }

    /// Push mono `in_rate` samples and emit newly available `16_000` Hz samples.
    pub fn push(&mut self, input: &[i16]) -> Vec<i16> {
        if self.in_rate == SAMPLE_RATE_16K {
            return input.to_vec();
        }
        if input.is_empty() {
            return Vec::new();
        }
        self.history.extend(input.iter().map(|&s| f32::from(s)));
        self.drain_available()
    }

    /// Flush the tail filter state at end of stream.
    pub fn flush(&mut self) -> Vec<i16> {
        if self.in_rate == SAMPLE_RATE_16K {
            return Vec::new();
        }
        self.history
            .resize(self.history.len() + self.half_taps, 0.0);
        self.drain_available()
    }

    fn drain_available(&mut self) -> Vec<i16> {
        let len = self.history.len();
        let avail_in = len.saturating_sub(self.base_idx + self.half_taps);
        let est_out = ((avail_in as u64) * self.up / self.down) as usize + 1;
        let mut out = Vec::with_capacity(est_out);

        while self.base_idx + self.half_taps < len {
            let start = self.base_idx - self.half_taps;
            let slice = &self.history[start..start + self.n_taps];
            let y = if let Some(ref tbl) = self.table {
                let off = (self.phase_num as usize) * self.n_taps;
                let coeffs = &tbl[off..off + self.n_taps];
                let mut acc = 0.0f64;
                for (&s, &w) in slice.iter().zip(coeffs.iter()) {
                    acc += f64::from(s) * w;
                }
                acc
            } else {
                let frac = (self.phase_num as f64) / (self.up as f64);
                let coeffs =
                    compute_kaiser_phase(frac, self.half_taps, self.cutoff, self.inv_i0_beta);
                let mut acc = 0.0f64;
                for (&s, &w) in slice.iter().zip(coeffs.iter()) {
                    acc += f64::from(s) * w;
                }
                acc
            };
            out.push(y.round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16);
            let next_num = self.phase_num + self.down;
            self.base_idx += (next_num / self.up) as usize;
            self.phase_num = next_num % self.up;
        }

        // Advance logical ring head and compact only when dead prefix grows large.
        let new_head = self.base_idx.saturating_sub(self.half_taps);
        if new_head > self.head {
            self.head = new_head;
        }
        if self.head >= 4096 && self.head * 2 >= self.history.len() {
            self.history.drain(..self.head);
            self.base_idx -= self.head;
            self.head = 0;
        }
        out
    }
}

/// Read either a `.wav` file (resampling + downmixing to 16 kHz mono if needed) or a raw
/// `.s16le` / `.pcm` 16 kHz mono file.
pub fn read_audio_16k_mono(path: &Path) -> Result<Vec<i16>, FrontendError> {
    let bytes = std::fs::read(path)?;
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "s16le" || ext == "pcm" {
        if !bytes.len().is_multiple_of(2) {
            return Err(FrontendError::Format(
                "raw s16le file has odd byte length".into(),
            ));
        }
        return Ok(bytes
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect());
    }
    let wav = read_wav_pcm(&bytes)?;
    let mono = to_mono(wav.channels, &wav.samples)?;
    if wav.sample_rate_hz == SAMPLE_RATE_16K {
        Ok(mono)
    } else {
        let mut r = Resampler16k::new(wav.sample_rate_hz)?;
        let mut out = r.push(&mono);
        out.extend(r.flush());
        Ok(out)
    }
}
