//! Real PCM reblocking. Padding is confined to the final detector calls.

use ultra_gate::{GateConfig, Sentinel0, HOP};

pub(super) const EARSHOT_FRAME: usize = 256;
const STARTUP_SAMPLES: u64 = 1_280;

pub(super) trait Classifier: Send {
    fn predict(&mut self, frame: &[i16; EARSHOT_FRAME]) -> f32;
}

struct Earshot(Box<earshot::Detector>);

impl Classifier for Earshot {
    fn predict(&mut self, frame: &[i16; EARSHOT_FRAME]) -> f32 {
        self.0.predict_i16(frame)
    }
}

#[derive(Default)]
pub(super) struct Detection {
    pub(super) earshot: bool,
    pub(super) sentinel: bool,
    pub(super) startup_audible: bool,
}

pub(super) struct Detectors {
    classifier: Box<dyn Classifier>,
    sentinel: Sentinel0,
    frame: [i16; EARSHOT_FRAME],
    frame_len: usize,
    hop: [i16; HOP],
    hop_len: usize,
    pub(super) earshot_frames: u64,
    pub(super) sentinel_hops: u64,
    pub(super) padded_earshot_samples: u64,
    pub(super) padded_sentinel_samples: u64,
}

impl Default for Detectors {
    fn default() -> Self {
        Self::new(Box::new(Earshot(earshot::Detector::default_boxed())))
    }
}

impl Detectors {
    pub(super) fn new(classifier: Box<dyn Classifier>) -> Self {
        Self {
            classifier,
            sentinel: Sentinel0::new(GateConfig::default()),
            frame: [0; EARSHOT_FRAME],
            frame_len: 0,
            hop: [0; HOP],
            hop_len: 0,
            earshot_frames: 0,
            sentinel_hops: 0,
            padded_earshot_samples: 0,
            padded_sentinel_samples: 0,
        }
    }

    fn predict(&mut self) -> Result<bool, String> {
        self.earshot_frames += 1;
        // The public 1.2.2 API returns -1 for invalid input and otherwise a probability.
        // Reblocking makes the input length exact; also reject invalid detector outputs.
        let score = super::panic_recovery::recover(|| self.classifier.predict(&self.frame))
            .map_err(|()| "Earshot classifier panicked".to_owned())?;
        if !score.is_finite() || !(0.0..=1.0).contains(&score) {
            return Err(format!(
                "Earshot returned invalid speech probability {score}"
            ));
        }
        Ok(score >= 0.5)
    }

    pub(super) fn push(&mut self, sample: i16, source_end: u64) -> Result<Detection, String> {
        self.frame[self.frame_len] = sample;
        self.frame_len += 1;
        self.hop[self.hop_len] = sample;
        self.hop_len += 1;
        let mut result = Detection::default();
        if self.frame_len == EARSHOT_FRAME {
            self.frame_len = 0;
            result.earshot = self.predict()?;
        }
        if self.hop_len == HOP {
            self.hop_len = 0;
            self.sentinel_hops += 1;
            result.sentinel = super::panic_recovery::recover(|| self.sentinel.push_hop(&self.hop))
                .map_err(|()| "Sentinel acoustic detector panicked".to_owned())?
                .hot;
            // Protect initial speech while Sentinel is warming up and Earshot is
            // filling its context. This acoustic safeguard never fires on zeros.
            result.startup_audible = source_end <= STARTUP_SAMPLES && audible(&self.hop);
        }
        Ok(result)
    }

    pub(super) fn finish(&mut self) -> Result<Detection, String> {
        let mut result = Detection::default();
        if self.frame_len > 0 {
            self.padded_earshot_samples += (EARSHOT_FRAME - self.frame_len) as u64;
            self.frame[self.frame_len..].fill(0);
            self.frame_len = 0;
            result.earshot = self.predict()?;
        }
        if self.hop_len > 0 {
            self.padded_sentinel_samples += (HOP - self.hop_len) as u64;
            self.hop[self.hop_len..].fill(0);
            self.hop_len = 0;
            self.sentinel_hops += 1;
            result.sentinel = super::panic_recovery::recover(|| self.sentinel.push_hop(&self.hop))
                .map_err(|()| "Sentinel acoustic detector panicked".to_owned())?
                .hot;
        }
        Ok(result)
    }
}

fn audible(samples: &[i16]) -> bool {
    let energy: u64 = samples
        .iter()
        .map(|&sample| {
            let sample = i64::from(sample);
            (sample * sample) as u64
        })
        .sum();
    samples.iter().any(|s| i32::from(*s).unsigned_abs() >= 16)
        && energy >= samples.len() as u64 * 64
}
