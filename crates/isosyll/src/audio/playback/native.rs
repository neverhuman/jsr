//! CoreAudio output. Conversion, device selection and stream ownership stay off the UI thread.
use super::worker::Backend;
use super::*;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

#[derive(Default)]
struct State {
    halt: AtomicBool,
    done: AtomicBool,
    fault: AtomicBool,
    tail_ns: AtomicU64,
    playback_end_ns: AtomicU64,
}
impl State {
    fn queued(&self, times: cpal::OutputStreamTimestamp, buffer: Duration, last: bool) {
        let delay = times.playback.saturating_duration_since(times.callback);
        self.tail_ns.store(
            (delay + buffer).as_nanos().min(u128::from(u64::MAX)) as u64,
            Ordering::Release,
        );
        if let Some(end) = times
            .playback
            .checked_add(buffer)
            .and_then(|end| u64::try_from(end.as_nanos()).ok())
        {
            self.playback_end_ns.store(end, Ordering::Release);
            if last {
                self.done.store(true, Ordering::Release);
            }
        } else {
            self.fault.store(true, Ordering::Release);
        }
    }
    fn drained(&self, now: cpal::StreamInstant) -> bool {
        self.done.load(Ordering::Acquire)
            && now.as_nanos() >= u128::from(self.playback_end_ns.load(Ordering::Acquire))
    }
}
#[derive(Default)]
pub(super) struct Native {
    selected: Option<OutputDevice>,
    stream: Option<cpal::Stream>,
    state: Option<Arc<State>>,
}
impl Backend for Native {
    fn select(&mut self, next: bool) -> Result<OutputDevice, String> {
        let host = cpal::default_host();
        let mut devices: Vec<_> = host
            .output_devices()
            .map_err(|e| e.to_string())?
            .map(|device| {
                Ok(OutputDevice {
                    id: device.id().map_err(|e| e.to_string())?.to_string(),
                    label: device
                        .description()
                        .map_err(|e| e.to_string())?
                        .name()
                        .to_owned(),
                })
            })
            .collect::<Result<_, String>>()?;
        devices.sort_by(|a, b| a.id.cmp(&b.id));
        if devices.is_empty() {
            return Err("No audio output device is available".into());
        }
        let selected = if next {
            let index = self
                .selected
                .as_ref()
                .and_then(|old| devices.iter().position(|d| d.id == old.id))
                .map_or(0, |index| (index + 1) % devices.len());
            devices[index].clone()
        } else {
            let default = host
                .default_output_device()
                .ok_or("No default output device is available")?;
            let id = default.id().map_err(|e| e.to_string())?.to_string();
            devices
                .into_iter()
                .find(|device| device.id == id)
                .ok_or("Default output identity disappeared")?
        };
        self.selected = Some(selected.clone());
        Ok(selected)
    }
    fn start(&mut self, pcm: Arc<[i16]>) -> Result<(), String> {
        let selected = self
            .selected
            .as_ref()
            .ok_or("Choose an output device before playback")?;
        let id = selected
            .id
            .parse::<cpal::DeviceId>()
            .map_err(|e| e.to_string())?;
        let device = cpal::default_host()
            .device_by_id(&id)
            .ok_or("Selected output disconnected; choose an output explicitly with o")?;
        let config = device.default_output_config().map_err(|e| e.to_string())?;
        if config.channels() == 0 || config.sample_rate() == 0 || pcm.is_empty() {
            return Err("Output format or clip is empty".into());
        }
        let state = Arc::new(State::default());
        macro_rules! build {
            ($ty:ty) => {
                build::<$ty>(&device, &config, &pcm, Arc::clone(&state))
            };
        }
        let stream = match config.sample_format() {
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
            _ => return Err("Selected output has an unsupported native sample format".into()),
        }?;
        stream.play().map_err(|e| e.to_string())?;
        self.state = Some(state);
        self.stream = Some(stream);
        Ok(())
    }
    fn finished(&self) -> Result<bool, String> {
        if let Some(state) = &self.state {
            if state.fault.load(Ordering::Acquire) {
                return Err("Selected output disconnected or changed; playback stopped".into());
            }
            // Queuing the final callback is not DAC completion. Keep emitting
            // silence on this stream until its predicted final buffer has played.
            return Ok(self
                .stream
                .as_ref()
                .is_some_and(|stream| state.drained(stream.now())));
        }
        Ok(false)
    }
    fn stop(&mut self) -> Duration {
        if let Some(state) = &self.state {
            state.halt.store(true, Ordering::Release);
        }
        // Dropping the stream quiesces callbacks; no UI wait or subprocess is involved.
        drop(self.stream.take());
        self.state.take().map_or(Duration::ZERO, |state| {
            Duration::from_nanos(state.tail_ns.load(Ordering::Acquire))
        })
    }
}
fn converted<T: SizedSample + FromSample<f64>>(
    pcm: &[i16],
    rate: u32,
    channels: u16,
) -> Result<Vec<T>, String> {
    let frames = (pcm.len() as u64)
        .checked_mul(u64::from(rate))
        .ok_or("clip length overflow")?
        .div_ceil(16000);
    let count = usize::try_from(frames)
        .map_err(|_| "clip length overflow")?
        .checked_mul(usize::from(channels))
        .ok_or("output length overflow")?;
    let mut samples = Vec::with_capacity(count);
    for frame in 0..frames {
        let source = frame as f64 * 16000.0 / f64::from(rate);
        let left = source.floor() as usize;
        let a = f64::from(pcm[left.min(pcm.len() - 1)]);
        let b = f64::from(pcm[(left + 1).min(pcm.len() - 1)]);
        let value = (a + (b - a) * source.fract()) / 32768.0;
        let sample = T::from_sample(value);
        for _ in 0..channels {
            samples.push(sample);
        }
    }
    Ok(samples)
}
fn build<T: SizedSample + Copy + FromSample<f64> + Send + 'static>(
    device: &cpal::Device,
    config: &cpal::SupportedStreamConfig,
    pcm: &[i16],
    shared: Arc<State>,
) -> Result<cpal::Stream, String> {
    let samples = converted::<T>(pcm, config.sample_rate(), config.channels())?;
    let channels = config.channels();
    let rate = config.sample_rate();
    let errors = Arc::clone(&shared);
    let mut position = 0;
    device
        .build_output_stream(
            config.config(),
            move |output: &mut [T], info: &cpal::OutputCallbackInfo| {
                output.fill(T::EQUILIBRIUM);
                if shared.halt.load(Ordering::Acquire) {
                    return;
                }
                let count = output.len().min(samples.len().saturating_sub(position));
                output[..count].copy_from_slice(&samples[position..position + count]);
                position += count;
                if count > 0 {
                    let times = info.timestamp();
                    let buffer = Duration::from_secs_f64(
                        output.len() as f64 / f64::from(channels) / f64::from(rate),
                    );
                    shared.queued(times, buffer, position == samples.len());
                }
            },
            move |_| {
                errors.fault.store(true, Ordering::Release);
            },
            Some(Duration::from_secs(3)),
        )
        .map_err(|e| e.to_string())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn final_callback_keeps_stream_alive_through_predicted_dac_end() {
        let state = State::default();
        let times = cpal::OutputStreamTimestamp {
            callback: cpal::StreamInstant::from_millis(1000),
            playback: cpal::StreamInstant::from_millis(1250),
        };
        state.queued(times, Duration::from_millis(20), true);
        assert!(!state.drained(times.callback));
        assert!(!state.drained(cpal::StreamInstant::from_millis(1269)));
        assert!(state.drained(cpal::StreamInstant::from_millis(1270)));
        assert_eq!(state.tail_ns.load(Ordering::Acquire), 270_000_000);
        let incomplete = State::default();
        incomplete.queued(times, Duration::from_millis(20), false);
        assert!(!incomplete.drained(cpal::StreamInstant::from_millis(2000)));
    }
    #[test]
    fn native_conversion_preserves_duration_channels_gain_and_pcm_extremes() {
        for rate in [16000, 44100, 48000] {
            let samples = converted::<f32>(&[i16::MIN, 0, i16::MAX, 0], rate, 2).unwrap();
            assert_eq!(
                samples.len(),
                (4u64 * u64::from(rate)).div_ceil(16000) as usize * 2
            );
            assert_eq!(samples[0], -1.0);
            assert!(samples.chunks_exact(2).all(|frame| frame[0] == frame[1]));
            assert!(samples
                .iter()
                .all(|sample| *sample >= -1.0 && *sample < 1.0));
        }
        assert_eq!(
            converted::<i16>(&[i16::MIN, i16::MAX], 16000, 1).unwrap(),
            [i16::MIN, i16::MAX]
        );
    }
}
