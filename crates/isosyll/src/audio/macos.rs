//! CoreAudio capture; all device control and queue consumption occur off callback.

use std::sync::atomic::Ordering;
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample};

use super::queue::{self, FAULT_DISCONNECT, FAULT_PERMISSION, FAULT_XRUN};
use super::{AudioError, AudioFormat, DeviceInfo, NativePoll};

fn device_error(e: cpal::Error) -> AudioError {
    if e.kind() == cpal::ErrorKind::PermissionDenied {
        AudioError::PermissionDenied
    } else {
        AudioError::Backend(e.to_string())
    }
}

pub(super) fn list_devices() -> Result<Vec<DeviceInfo>, AudioError> {
    let host = cpal::default_host();
    let default = host.default_input_device();
    host.input_devices()
        .map_err(device_error)?
        .map(|device| {
            Ok(DeviceInfo {
                id: device.id().map_err(device_error)?.to_string(),
                name: device
                    .description()
                    .map_err(device_error)?
                    .name()
                    .to_owned(),
                is_default: default.as_ref().is_some_and(|d| d == &device),
            })
        })
        .collect()
}

fn input_config(
    id: Option<&str>,
) -> Result<(cpal::Device, cpal::SupportedStreamConfig, AudioFormat), AudioError> {
    let host = cpal::default_host();
    let device = if let Some(id) = id {
        let parsed = id.parse::<cpal::DeviceId>().map_err(|e| {
            AudioError::Backend(format!(
                "invalid device ID {id:?}: {e}; run `isosyll tui --list-devices`"
            ))
        })?;
        host.device_by_id(&parsed).ok_or_else(|| {
            AudioError::Backend(format!(
                "input device {id:?} is unavailable; run `isosyll tui --list-devices`"
            ))
        })?
    } else {
        host.default_input_device().ok_or_else(|| {
            AudioError::Backend("no default microphone; connect one or pass a WAV file".into())
        })?
    };
    let valid = |c: &cpal::SupportedStreamConfig| {
        (1..=2).contains(&c.channels())
            && (4_000..=192_000).contains(&c.sample_rate())
            && !c.sample_format().is_dsd()
    };
    let default = device.default_input_config().map_err(device_error)?;
    let config = if valid(&default) {
        default
    } else {
        device
            .supported_input_configs()
            .map_err(device_error)?
            .filter_map(|range| range.try_with_standard_sample_rate())
            .find(valid)
            .ok_or_else(|| {
                AudioError::Backend("device has no supported mono/stereo PCM configuration".into())
            })?
    };
    let device_id = Some(device.id().map_err(device_error)?.to_string());
    let format = AudioFormat {
        label: device
            .description()
            .map_err(device_error)?
            .name()
            .to_owned(),
        sample_rate: config.sample_rate(),
        channels: config.channels(),
        sample_format: config.sample_format().to_string(),
        is_microphone: true,
        device_id,
    };
    Ok((device, config, format))
}

pub(super) fn probe(id: Option<&str>) -> Result<AudioFormat, AudioError> {
    input_config(id).map(|(_, _, format)| format)
}

pub(super) struct Capture {
    stream: Option<cpal::Stream>,
    reader: queue::Reader,
    pub(super) format: AudioFormat,
    paused: bool,
    stopped: bool,
    fault_halted: bool,
}

impl Capture {
    pub(super) fn open_checked(
        id: Option<&str>,
        expected: Option<&AudioFormat>,
    ) -> Result<Self, AudioError> {
        let (device, config, format) = input_config(id)?;
        if let Some(expected) = expected {
            super::probe::verify_input(expected, &format)?;
        }
        let sample_format = config.sample_format();
        let (writer, reader) = queue::capture_queue(format.sample_rate, format.channels);
        let shared = reader.shared.clone();
        // Each monomorphisation captures only preallocated queue state and Arcs.
        let stream_config = config.config();
        macro_rules! build {
            ($ty:ty) => {
                build::<$ty>(&device, stream_config, writer, shared)
            };
        }
        let stream = match sample_format {
            SampleFormat::I8 => build!(i8),
            SampleFormat::I16 => build!(i16),
            SampleFormat::I24 => build!(cpal::I24),
            SampleFormat::I32 => build!(i32),
            SampleFormat::I64 => build!(i64),
            SampleFormat::U8 => build!(u8),
            SampleFormat::U16 => build!(u16),
            SampleFormat::U24 => build!(cpal::U24),
            SampleFormat::U32 => build!(u32),
            SampleFormat::U64 => build!(u64),
            SampleFormat::F32 => build!(f32),
            SampleFormat::F64 => build!(f64),
            _ => {
                return Err(AudioError::Backend(format!(
                    "unsupported capture format {sample_format}"
                )))
            }
        }?;
        stream.play().map_err(device_error)?;
        Ok(Self {
            stream: Some(stream),
            reader,
            format,
            paused: false,
            stopped: false,
            fault_halted: false,
        })
    }

    pub(super) fn set_paused(&mut self, paused: bool) -> Result<(), AudioError> {
        if self.stopped || self.fault_halted || self.paused == paused {
            return Ok(());
        }
        if paused {
            if let Some(stream) = &self.stream {
                stream.pause().map_err(device_error)?;
            }
        } else {
            if let Some(stream) = &self.stream {
                stream.play().map_err(device_error)?;
            }
        }
        self.paused = paused;
        Ok(())
    }

    pub(super) fn stop(&mut self) -> Result<(), AudioError> {
        if !self.stopped {
            self.stopped = true;
            if let Some(stream) = self.stream.take() {
                let result = stream.pause().map_err(device_error);
                drop(stream);
                result?;
            }
        }
        Ok(())
    }

    pub(super) fn backlog_frames(&self) -> usize {
        self.reader.backlog()
    }

    pub(super) fn poll(&mut self) -> Result<NativePoll, AudioError> {
        if self.reader.shared.fault.load(Ordering::Acquire) != 0 && !self.fault_halted {
            // The first fault is retained. Stop hardware before draining its accepted prefix.
            if let Some(stream) = self.stream.take() {
                let _ = stream.pause();
                drop(stream);
            }
            self.fault_halted = true;
        }
        let max_frames = self.format.sample_rate.div_ceil(50) as usize;
        if let Some(batch) = self.reader.read(max_frames)? {
            return Ok(NativePoll::Batch(batch));
        }
        if let Some(error) = self.reader.failure() {
            return Err(error);
        }
        if self.stopped {
            Ok(NativePoll::Eof)
        } else if self.paused {
            Ok(NativePoll::Paused)
        } else {
            // Capture inherently arrives periodically. The caller waits on its control
            // event, and can stop or pause promptly; there is no callback lock/wakeup.
            Ok(NativePoll::Wait(Duration::from_millis(20)))
        }
    }
}

fn build<T>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    mut writer: queue::Writer,
    shared: std::sync::Arc<queue::Shared>,
) -> Result<cpal::Stream, AudioError>
where
    T: SizedSample + Copy,
    f64: FromSample<T>,
{
    device
        .build_input_stream(
            config,
            move |data: &[T], _: &cpal::InputCallbackInfo| {
                writer.push(data, |s| queue::normalized_pcm(s.to_sample::<f64>()));
            },
            move |error| {
                let code = match error.kind() {
                    cpal::ErrorKind::PermissionDenied => FAULT_PERMISSION,
                    cpal::ErrorKind::Xrun => FAULT_XRUN,
                    // Even automatic route changes are explicit discontinuities.
                    _ => FAULT_DISCONNECT,
                };
                shared.fail(code);
            },
            Some(Duration::from_secs(3)),
        )
        .map_err(device_error)
}
