//! Native-input visualization DSP. Never called from the CoreAudio callback.

use std::sync::Arc;

use rustfft::{num_complex::Complex, Fft, FftPlanner};

pub const WAVEFORM_POINTS: usize = 160;
const FFT_SIZE: usize = 1_024;
const SPECTRUM_BINS: usize = 64;

#[derive(Debug, Clone, PartialEq)]
pub struct SignalSnapshot {
    pub waveform: Vec<f32>,
    pub peak: f32,
    pub rms: f32,
    pub clipped: bool,
}

impl Default for SignalSnapshot {
    fn default() -> Self {
        Self {
            waveform: vec![0.0; WAVEFORM_POINTS],
            peak: 0.0,
            rms: 0.0,
            clipped: false,
        }
    }
}

#[derive(Default)]
pub struct SignalMeter {
    signal: SignalSnapshot,
}

impl SignalMeter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn update(&mut self, samples: &[f32]) {
        self.signal.peak = 0.0;
        self.signal.rms = 0.0;
        self.signal.clipped = false;
        self.signal.waveform.fill(0.0);
        if samples.is_empty() {
            return;
        }
        let mut sum = 0.0_f64;
        for &value in samples {
            let value = if value.is_finite() { value } else { 0.0 };
            self.signal.peak = self.signal.peak.max(value.abs());
            self.signal.clipped |= value.abs() >= 0.999_969;
            sum += f64::from(value).powi(2);
        }
        self.signal.rms = (sum / samples.len() as f64).sqrt() as f32;
        for (i, dest) in self.signal.waveform.iter_mut().enumerate() {
            let start = i * samples.len() / WAVEFORM_POINTS;
            let end = ((i + 1) * samples.len() / WAVEFORM_POINTS).max(start + 1);
            let mut peak = 0.0_f32;
            for &value in &samples[start.min(samples.len() - 1)..end.min(samples.len())] {
                if value.is_finite() && value.abs() > peak.abs() {
                    peak = value;
                }
            }
            *dest = peak.clamp(-1.0, 1.0);
        }
    }

    pub fn snapshot(&self) -> SignalSnapshot {
        self.signal.clone()
    }
}

/// One planned FFT, a rolling input window, and reusable working storage.
pub struct Spectrum {
    fft: Arc<dyn Fft<f32>>,
    scratch: Vec<Complex<f32>>,
    input: Vec<Complex<f32>>,
    ring: [f32; FFT_SIZE],
    window: [f32; FFT_SIZE],
    bins: [f32; SPECTRUM_BINS],
}

impl Spectrum {
    pub fn new() -> Self {
        let fft = FftPlanner::new().plan_fft_forward(FFT_SIZE);
        let scratch = vec![Complex::default(); fft.get_inplace_scratch_len()];
        Self {
            fft,
            scratch,
            input: vec![Complex::default(); FFT_SIZE],
            ring: [0.0; FFT_SIZE],
            window: std::array::from_fn(|i| {
                0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / (FFT_SIZE - 1) as f32).cos()
            }),
            bins: [0.0; SPECTRUM_BINS],
        }
    }

    /// Replace the contiguous source window; overlapping UI snapshots must never be appended.
    pub fn replace_window(&mut self, samples: &[f32]) {
        let samples = &samples[samples.len().saturating_sub(FFT_SIZE)..];
        self.ring.fill(0.0);
        for (dest, &sample) in self.ring[FFT_SIZE - samples.len()..]
            .iter_mut()
            .zip(samples)
        {
            *dest = if sample.is_finite() { sample } else { 0.0 };
        }
    }

    /// Return log-frequency relative magnitudes in [0, 1], mapped from -80 to 0 dBFS.
    pub fn analyze(&mut self) -> &[f32] {
        for (i, value) in self.input.iter_mut().enumerate() {
            *value = Complex::new(self.ring[i] * self.window[i], 0.0);
        }
        self.fft
            .process_with_scratch(&mut self.input, &mut self.scratch);
        for (i, output) in self.bins.iter_mut().enumerate() {
            let lo = (512.0_f32.powf(i as f32 / SPECTRUM_BINS as f32) as usize).max(1);
            let hi = (512.0_f32.powf((i + 1) as f32 / SPECTRUM_BINS as f32) as usize)
                .max(lo + 1)
                .min(FFT_SIZE / 2);
            let peak = self.input[lo..hi]
                .iter()
                .map(|x| x.norm() * (4.0 / FFT_SIZE as f32))
                .fold(0.0_f32, f32::max);
            let db = 20.0 * peak.max(1e-8).log10();
            *output = ((db + 80.0) / 80.0).clamp(0.0, 1.0);
        }
        &self.bins
    }
}

pub fn dbfs(value: f32) -> String {
    if value <= 1e-5 || !value.is_finite() {
        "−∞".into()
    } else {
        format!("{:.1}", 20.0 * value.log10())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_meter_reports_clipping_and_handles_short_nonfinite_blocks() {
        let mut meter = SignalMeter::new();
        meter.update(&[0.5, -1.0, f32::NAN, f32::INFINITY]);
        let s = meter.snapshot();
        assert_eq!(s.peak, 1.0);
        assert!((s.rms - (1.25_f32 / 4.0).sqrt()).abs() < 1e-6);
        assert!(s.clipped);
        assert!(s.waveform.iter().all(|v| v.is_finite()));
        meter.update(&[]);
        assert_eq!(meter.snapshot().peak, 0.0);
    }

    #[test]
    fn fft_silence_and_tone_use_reused_storage() {
        let mut fft = Spectrum::new();
        assert!(fft.analyze().iter().all(|&x| x == 0.0));
        let tone: Vec<_> = (0..FFT_SIZE)
            .map(|i| (std::f32::consts::TAU * 32.0 * i as f32 / FFT_SIZE as f32).sin() * 0.5)
            .collect();
        fft.replace_window(&tone);
        let bins = fft.analyze();
        assert!(bins.iter().copied().fold(0.0_f32, f32::max) > 0.8);
        assert!(bins.iter().all(|x| (0.0..=1.0).contains(x)));
        let input_capacity = fft.input.capacity();
        let scratch_capacity = fft.scratch.capacity();
        for _ in 0..10 {
            fft.analyze();
        }
        assert_eq!(fft.input.capacity(), input_capacity);
        assert_eq!(fft.scratch.capacity(), scratch_capacity);
    }

    #[test]
    fn replacing_overlapping_windows_does_not_duplicate_audio() {
        let mut fft = Spectrum::new();
        let first: Vec<_> = (0..FFT_SIZE).map(|sample| sample as f32).collect();
        let second: Vec<_> = (320..FFT_SIZE + 320).map(|sample| sample as f32).collect();
        fft.replace_window(&first);
        fft.replace_window(&second);
        assert_eq!(fft.ring.as_slice(), second);
        fft.replace_window(&[1.0, 2.0]);
        assert!(fft.ring[..FFT_SIZE - 2].iter().all(|&value| value == 0.0));
        assert_eq!(&fft.ring[FFT_SIZE - 2..], &[1.0, 2.0]);
    }
}
