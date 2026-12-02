//! Reversible acquisition boundary. The native handle closes before draining begins.

use super::*;

impl AudioSource {
    pub(crate) fn park(&mut self) -> Result<(), AudioError> {
        if self.parked {
            return Ok(());
        }
        if self.disconnected {
            self.fence_floor = self.fence_floor.max(self.training_fence_16k());
            self.pending.clear();
            self.eof = true;
            self.flushed = true;
            self.disconnected = false;
            self.parked = true;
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

    /// Close the disconnected stream boundary without losing monotonic coordinates.
    pub(crate) fn mark_disconnected(&mut self) {
        self.fence_floor = self.fence_floor.max(self.training_fence_16k());
        self.pending.clear();
        self.levels = NativeLevels::default();
        self.eof = true;
        self.flushed = true;
        self.disconnected = true;
    }

    /// Reopen capture after a hardware disconnect or audio route change.
    /// Tries each preferred stable device ID in order; if `allow_default_fallback`
    /// is set and none are available, falls back to the current system default input.
    pub(crate) fn reconnect(
        &mut self,
        preferred_ids: &[&str],
        allow_default_fallback: bool,
    ) -> Result<AudioFormat, AudioError> {
        if !self.disconnected {
            return Err(AudioError::Backend("source is not disconnected".into()));
        }
        match &mut self.source {
            Source::File(_) => {
                let _ = (preferred_ids, allow_default_fallback);
                Err(AudioError::Backend("file input cannot reconnect".into()))
            }
            #[cfg(target_os = "macos")]
            Source::Microphone(capture) => {
                let reopened = open_macos_reconnect(preferred_ids, allow_default_fallback)?;
                let resampler = Resampler16k::new(reopened.format.sample_rate)
                    .map_err(|e| AudioError::Format(e.to_string()))?;
                self.format = reopened.format.clone();
                *capture = reopened;
                self.resampler = resampler;
                self.pending.clear();
                self.levels = NativeLevels::default();
                self.native_frame_base = self.input_frames;
                self.epoch_output_start = self.output_samples;
                self.epoch_native_start = self.input_frames;
                self.eof = false;
                self.flushed = false;
                self.parked = false;
                self.disconnected = false;
                Ok(self.format.clone())
            }
            #[cfg(target_os = "linux")]
            Source::LinuxPipe(capture) => {
                let reopened = open_linux_reconnect(preferred_ids, allow_default_fallback)?;
                let resampler = Resampler16k::new(reopened.format.sample_rate)
                    .map_err(|e| AudioError::Format(e.to_string()))?;
                self.format = reopened.format.clone();
                *capture = reopened;
                self.resampler = resampler;
                self.pending.clear();
                self.levels = NativeLevels::default();
                self.native_frame_base = self.input_frames;
                self.epoch_output_start = self.output_samples;
                self.epoch_native_start = self.input_frames;
                self.eof = false;
                self.flushed = false;
                self.parked = false;
                self.disconnected = false;
                Ok(self.format.clone())
            }
        }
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
        self.disconnected = false;
        Ok(self.format.clone())
    }
}

#[cfg(target_os = "macos")]
fn open_macos_reconnect(
    preferred_ids: &[&str],
    allow_default_fallback: bool,
) -> Result<macos::Capture, AudioError> {
    let mut last_error = None;
    let mut tried = Vec::with_capacity(preferred_ids.len());
    for &id in preferred_ids {
        if id.is_empty() || tried.contains(&id) {
            continue;
        }
        tried.push(id);
        match macos::Capture::open_checked(Some(id), None) {
            Ok(capture) => return Ok(capture),
            Err(error) if error.is_permission_denied() => return Err(error),
            Err(error) => last_error = Some(error),
        }
    }
    if allow_default_fallback || tried.is_empty() {
        return macos::Capture::open_checked(None, None);
    }
    Err(last_error
        .unwrap_or_else(|| AudioError::Backend("preferred microphone is unavailable".into())))
}

#[cfg(target_os = "linux")]
fn open_linux_reconnect(
    preferred_ids: &[&str],
    allow_default_fallback: bool,
) -> Result<linux_pipe::PipeCapture, AudioError> {
    let mut last_error = None;
    let mut tried = Vec::with_capacity(preferred_ids.len());
    for &id in preferred_ids {
        if id.is_empty() || id.ends_with(":default") || tried.contains(&id) {
            continue;
        }
        tried.push(id);
        match linux_pipe::PipeCapture::open(Some(id)) {
            Ok(capture) => return Ok(capture),
            Err(error) => last_error = Some(error),
        }
    }
    if allow_default_fallback || tried.is_empty() {
        return linux_pipe::PipeCapture::open(None);
    }
    Err(last_error
        .unwrap_or_else(|| AudioError::Backend("preferred microphone is unavailable".into())))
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
