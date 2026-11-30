//! Zero-dependency, time-based pure-Rust Cinema FX engine (`V5 Cinema`, `#![forbid(unsafe_code)]`).
#![forbid(unsafe_code)]

use std::collections::VecDeque;

const MAX_DT_S: f32 = 0.1;
const WAVE_TRAIL_FRAMES: usize = 4;

/// Critically-damped harmonic spring (`ω = 14 rad/s`) for silky meters without overshoot.
#[derive(Debug, Default, Clone, Copy)]
pub struct Spring {
    pub value: f32,
    velocity: f32,
}

impl Spring {
    pub fn step(&mut self, target: f32, dt_s: f32, enabled: bool) -> f32 {
        if !enabled || !target.is_finite() {
            self.value = if target.is_finite() { target } else { 0.0 };
            self.velocity = 0.0;
            return self.value;
        }
        let dt = dt_s.clamp(0.0, MAX_DT_S);
        let omega = 14.0_f32;
        let x = self.value - target;
        let exp = (-omega * dt).exp();
        let next_x = (x + (self.velocity + omega * x) * dt) * exp;
        let next_v = (self.velocity - (self.velocity + omega * x) * omega * dt) * exp;
        self.value = target + next_x;
        self.velocity = next_v;
        self.value
    }
}

/// 4-frame stepped phosphor persistence trail for `V5 Cinema` waveforms.
#[derive(Debug, Default, Clone)]
pub struct WaveTrail {
    frames: VecDeque<Vec<f32>>,
}

impl WaveTrail {
    pub fn push(&mut self, waveform: &[f32]) {
        if self.frames.len() == WAVE_TRAIL_FRAMES {
            self.frames.pop_front();
        }
        self.frames.push_back(waveform.to_vec());
    }

    pub fn clear(&mut self) {
        self.frames.clear();
    }

    /// Blend current waveform with decaying ghost peaks from prior frames.
    pub fn blended_peak(&self, index: usize, total: usize, current: f32) -> f32 {
        const WEIGHTS: [f32; 4] = [0.22, 0.38, 0.58, 0.78];
        let mut best = current;
        let offset = WAVE_TRAIL_FRAMES.saturating_sub(self.frames.len());
        for (i, frame) in self.frames.iter().enumerate() {
            if frame.is_empty() || total == 0 {
                continue;
            }
            let pos = (index * frame.len()) / total;
            let v = frame[pos.min(frame.len() - 1)] * WEIGHTS[(i + offset).min(3)];
            if v.abs() > best.abs() {
                best = v;
            }
        }
        best
    }
}

/// Smooth 0.2 Hz breathing luminance modulation `[0.0, 1.0]` for Night Ambient borders.
pub fn night_breath(now_ms: u64) -> f32 {
    let phase = (now_ms as f32 * 0.001) * std::f32::consts::TAU * 0.2;
    0.5 + 0.5 * phase.sin()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spring_converges_cleanly_without_overshoot() {
        let mut s = Spring::default();
        for _ in 0..40 {
            let v = s.step(1.0, 0.016, true);
            assert!((0.0..=1.01).contains(&v), "overshoot {v}");
        }
        assert!((s.value - 1.0).abs() < 0.02);
        // Stall-safe clamp
        let v = s.step(0.0, 99.0, true);
        assert!(v.is_finite());
    }

    #[test]
    fn wave_trail_blends_and_bounds_history() {
        let mut t = WaveTrail::default();
        for _ in 0..10 {
            t.push(&[0.8; 16]);
        }
        assert_eq!(t.frames.len(), WAVE_TRAIL_FRAMES);
        assert!(t.blended_peak(4, 16, 0.1) > 0.5);
        assert!((0.0..=1.0).contains(&night_breath(1_250)));
    }
}
