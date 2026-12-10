//! Global cepstral mean and variance normalisation (CMVN) table for `TrainerLogMel`.

use crate::trainer_mel::SPEC_BINS;
use crate::{FrontendError, MEL_BINS};

/// Output of a single 0-ULP portable 512-pt RFFT + mel projection frame, exposing pre-log mel
/// energies and complex FFT bins for zero-extra-FFT downstream consumers (`cochlea_v6`, `regime`).
#[derive(Debug, Clone)]
pub struct PortableFrameSpectrum {
    pub log_mel_cmvn: [f32; MEL_BINS],
    pub mel_energy: [f32; MEL_BINS],
    pub spec_re: [f64; SPEC_BINS],
    pub spec_im: [f64; SPEC_BINS],
}

/// Validated global affine CMVN statistics (`(x - mean) * istd`).
#[derive(Debug, Clone, PartialEq)]
pub struct GlobalCmvn {
    mean: [f32; MEL_BINS],
    istd: [f32; MEL_BINS],
}

impl GlobalCmvn {
    /// Construct validated 80-bin CMVN statistics; refuses non-finite values or `istd <= 0`.
    pub fn new(mean_slice: &[f32], istd_slice: &[f32]) -> Result<Self, FrontendError> {
        if mean_slice.len() != MEL_BINS || istd_slice.len() != MEL_BINS {
            return Err(FrontendError::Format(format!(
                "CMVN expects {MEL_BINS} mean/istd values, got {}/{}",
                mean_slice.len(),
                istd_slice.len()
            )));
        }
        let (mut mean, mut istd) = ([0.0f32; MEL_BINS], [0.0f32; MEL_BINS]);
        for i in 0..MEL_BINS {
            let (m, s) = (mean_slice[i], istd_slice[i]);
            if !m.is_finite() || !s.is_finite() || s <= 0.0 {
                return Err(FrontendError::Format(format!(
                    "non-finite or non-positive CMVN entry at bin {i}: mean={m}, istd={s}"
                )));
            }
            (mean[i], istd[i]) = (m, s);
        }
        Ok(Self { mean, istd })
    }

    /// Identity CMVN (`mean = 0`, `istd = 1`) for raw log-mel inspection.
    pub fn identity() -> Self {
        Self {
            mean: [0.0; MEL_BINS],
            istd: [1.0; MEL_BINS],
        }
    }

    #[inline]
    pub fn apply_in_place(&self, row: &mut [f32; MEL_BINS]) {
        for ((v, &m), &s) in row.iter_mut().zip(&self.mean).zip(&self.istd) {
            *v = (*v - m) * s;
        }
    }

    #[inline]
    pub fn mean(&self) -> &[f32; MEL_BINS] {
        &self.mean
    }

    #[inline]
    pub fn istd(&self) -> &[f32; MEL_BINS] {
        &self.istd
    }
}
