//! Reversible acquisition boundary. The native handle closes before draining begins.

use super::*;

impl AudioSource {
    pub(crate) fn park(&mut self) -> Result<(), AudioError> {
        if self.parked {
            return Ok(());
        }
        if self.eof {
            return Err(AudioError::Backend("input has already ended".into()));
        }
        match &mut self.source {
            // Preserve the reader and exact native cursor. Only accepted resampler
            // input is drained; unread file bytes remain for the next epoch.
            Source::File(file) => file.set_paused(true, Instant::now()),
            #[cfg(target_os = "macos")]
            Source::Microphone(capture) => capture.stop()?,
            #[cfg(target_os = "linux")]
            Source::LinuxPipe(capture) => capture.stop()?,
        }
        self.fence_floor = self.fence_floor.max(self.training_fence_16k());
        self.parked = true;
        Ok(())
    }

    /// Reopen only the same stable identity. Failure leaves the drained source parked.
    pub(crate) fn resume(&mut self) -> Result<AudioFormat, AudioError> {
        if !self.parked || !self.eof || !self.flushed || !self.pending.is_empty() {
            return Err(AudioError::Backend(
                "source park is not fully drained".into(),
            ));
        }
        // Validate/allocate before changing any source. Reopened formats must
        // match, so the same filter configuration applies on every backend.
        let resampler = Resampler16k::new(self.format.sample_rate)
            .map_err(|e| AudioError::Format(e.to_string()))?;
        let mut native_frame_base = self.native_frame_base;
        match &mut self.source {
            Source::File(file) => file.set_paused(false, Instant::now()),
            #[cfg(target_os = "macos")]
            Source::Microphone(capture) => {
                let id = self.format.device_id.as_deref().ok_or_else(|| {
                    AudioError::Backend("original microphone has no stable identity".into())
                })?;
                let reopened = macos::Capture::open_checked(Some(id), Some(&self.format))?;
                if !same_input_format(&self.format, &reopened.format) {
                    return Err(AudioError::Backend(
                        "microphone identity or native format changed; source remains parked"
                            .into(),
                    ));
                }
                self.format = reopened.format.clone();
                *capture = reopened;
                native_frame_base = self.input_frames;
            }
            #[cfg(target_os = "linux")]
            Source::LinuxPipe(capture) => {
                let id = self.format.device_id.as_deref().ok_or_else(|| {
                    AudioError::Backend("original pipe has no stable identity".into())
                })?;
                if id.ends_with(":default") {
                    return Err(AudioError::Backend(
                        "cannot pin a Linux default route; restart with an explicit device".into(),
                    ));
                }
                let reopened = linux_pipe::PipeCapture::open(Some(id))?;
                if !same_input_format(&self.format, &reopened.format) {
                    return Err(AudioError::Backend(
                        "microphone identity or native format changed; source remains parked"
                            .into(),
                    ));
                }
                self.format = reopened.format.clone();
                *capture = reopened;
                native_frame_base = self.input_frames;
            }
        }
        // Each epoch has its own filter tail. Absolute 16k coordinates account
        // for the prior flushed tail, rather than recomputing from native totals.
        self.resampler = resampler;
        self.native_frame_base = native_frame_base;
        self.epoch_output_start = self.output_samples;
        self.epoch_native_start = self.input_frames;
        self.eof = false;
        self.flushed = false;
        self.parked = false;
        Ok(self.format.clone())
    }
}

#[cfg(any(target_os = "macos", target_os = "linux", test))]
fn same_input_format(original: &AudioFormat, reopened: &AudioFormat) -> bool {
    original.device_id == reopened.device_id
        && original.sample_rate == reopened.sample_rate
        && original.channels == reopened.channels
        && original.sample_format == reopened.sample_format
        && original.is_microphone == reopened.is_microphone
}

#[cfg(test)]
#[path = "park_tests.rs"]
mod tests;
