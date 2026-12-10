//! Session-level stereo channel diagnostics and anti-phase-safe mono downmixing.
#![forbid(unsafe_code)]

use crate::FrontendError;

/// Policy for converting stereo capture to mono without blind anti-phase cancellation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChannelPolicy {
    /// Standard rounded midpoint `(L + R) / 2`.
    #[default]
    Mix,
    /// Select left channel only.
    Left,
    /// Select right channel only.
    Right,
    /// Use session-level coherence diagnostics: fall back to the stronger single channel when
    /// stereo channels are strongly anti-phase (`coherence < -0.5`), otherwise mix.
    AutoCoherence,
}

/// Session-level stereo diagnostics (clipping, RMS, inter-channel coherence, recommended policy).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChannelDiagnostics {
    pub left_rms: f64,
    pub right_rms: f64,
    pub coherence: f64,
    pub clipped_samples: usize,
    pub recommended: ChannelPolicy,
}

/// Inspect an interleaved stereo PCM16 buffer for clipping, imbalance, and anti-phase cancellation.
pub fn analyze_stereo_channels(interleaved: &[i16]) -> Result<ChannelDiagnostics, FrontendError> {
    if !interleaved.len().is_multiple_of(2) {
        return Err(FrontendError::Format(
            "odd sample count in stereo PCM".into(),
        ));
    }
    let n = interleaved.len() / 2;
    if n == 0 {
        return Ok(ChannelDiagnostics {
            left_rms: 0.0,
            right_rms: 0.0,
            coherence: 0.0,
            clipped_samples: 0,
            recommended: ChannelPolicy::Mix,
        });
    }
    let mut sum_l2 = 0.0f64;
    let mut sum_r2 = 0.0f64;
    let mut sum_lr = 0.0f64;
    let mut clipped = 0usize;
    for lr in interleaved.chunks_exact(2) {
        if lr[0] == i16::MIN || lr[0] == i16::MAX {
            clipped += 1;
        }
        if lr[1] == i16::MIN || lr[1] == i16::MAX {
            clipped += 1;
        }
        let l = f64::from(lr[0]);
        let r = f64::from(lr[1]);
        sum_l2 += l * l;
        sum_r2 += r * r;
        sum_lr += l * r;
    }
    let inv_n = 1.0 / (n as f64);
    let left_rms = (sum_l2 * inv_n).sqrt();
    let right_rms = (sum_r2 * inv_n).sqrt();
    let denom = (sum_l2 * sum_r2).sqrt();
    let coherence = if denom > 1e-12 {
        (sum_lr / denom).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let recommended = if coherence < -0.5 {
        if left_rms >= right_rms {
            ChannelPolicy::Left
        } else {
            ChannelPolicy::Right
        }
    } else if left_rms > 0.0 && right_rms <= left_rms * 0.05 {
        ChannelPolicy::Left
    } else if right_rms > 0.0 && left_rms <= right_rms * 0.05 {
        ChannelPolicy::Right
    } else {
        ChannelPolicy::Mix
    };
    Ok(ChannelDiagnostics {
        left_rms,
        right_rms,
        coherence,
        clipped_samples: clipped,
        recommended,
    })
}

/// Convert mono or interleaved stereo PCM16 to mono under an explicit [`ChannelPolicy`].
pub fn to_mono_with_policy(
    channels: u16,
    interleaved: &[i16],
    policy: ChannelPolicy,
) -> Result<Vec<i16>, FrontendError> {
    match channels {
        1 => Ok(interleaved.to_vec()),
        2 => {
            if !interleaved.len().is_multiple_of(2) {
                return Err(FrontendError::Format(
                    "odd sample count in stereo PCM".into(),
                ));
            }
            let effective = match policy {
                ChannelPolicy::AutoCoherence => analyze_stereo_channels(interleaved)?.recommended,
                other => other,
            };
            match effective {
                ChannelPolicy::Mix | ChannelPolicy::AutoCoherence => Ok(interleaved
                    .chunks_exact(2)
                    .map(|lr| ((i32::from(lr[0]) + i32::from(lr[1])) / 2) as i16)
                    .collect()),
                ChannelPolicy::Left => Ok(interleaved.chunks_exact(2).map(|lr| lr[0]).collect()),
                ChannelPolicy::Right => Ok(interleaved.chunks_exact(2).map(|lr| lr[1]).collect()),
            }
        }
        other => Err(FrontendError::Channels(other)),
    }
}
