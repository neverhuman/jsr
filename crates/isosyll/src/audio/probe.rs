//! Read-only microphone inspection and the capture identity shared with Train.

use super::{AudioError, AudioFormat};
use ultra_personal::DeviceIdentity;

impl AudioFormat {
    pub(crate) fn device_identity(&self) -> DeviceIdentity {
        DeviceIdentity {
            os: std::env::consts::OS.to_owned(),
            backend: if self.is_microphone { "mic" } else { "file" }.to_owned(),
            device_id: self.device_id.clone(),
            device_name: self.label.clone(),
            sample_rate_hz: self.sample_rate,
            channels: self.channels,
            sample_format: self.sample_format.clone(),
            channel_policy: if self.channels == 1 {
                "mono"
            } else {
                "downmix"
            }
            .to_owned(),
        }
    }
}

/// Never opens a stream or asks for microphone samples. Unsupported backends
/// return no identity, so automatic selection cannot guess a profile.
pub(crate) fn input(device: Option<&str>) -> Result<Option<AudioFormat>, String> {
    #[cfg(target_os = "macos")]
    {
        super::macos::probe(device)
            .map(Some)
            .map_err(|e| e.to_string())
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = device;
        Ok(None)
    }
}

pub(super) fn verify_input(expected: &AudioFormat, actual: &AudioFormat) -> Result<(), AudioError> {
    let stable = expected.device_id.as_ref().is_some_and(|id| !id.is_empty());
    if !stable || !expected.is_microphone || expected.device_identity() != actual.device_identity()
    {
        return Err(AudioError::Backend(
            "microphone identity or capture chain changed after model selection; restart to select the new microphone model".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
#[path = "probe_tests.rs"]
mod tests;
