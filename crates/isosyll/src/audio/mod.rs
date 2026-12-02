//! Bounded native-rate input and packetisation for the interactive stream.
//!
//! Capture callbacks only convert/downmix and write the fixed SPSC queue. The owner
//! of `AudioSource` performs resampling, pacing and metering outside the callback.

mod file;
#[cfg(target_os = "linux")]
mod linux_pipe;
#[cfg(target_os = "macos")]
mod macos;
mod park;
pub mod playback;
pub(crate) mod probe;
#[cfg(any(target_os = "macos", test))]
mod queue;

use std::collections::VecDeque;
use std::fmt;
use std::path::Path;
use std::time::{Duration, Instant};

use ultra_frontend::Resampler16k;

pub const PACKET_SAMPLES: usize = 320;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioFormat {
    pub label: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub sample_format: String,
    pub is_microphone: bool,
    pub device_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    /// Stable CPAL device identifier; pass this verbatim to `--device`.
    pub id: String,
    pub name: String,
    pub is_default: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioError {
    #[cfg(any(target_os = "macos", test))]
    Gap {
        expected_frame: u64,
        actual_frame: u64,
        reason: &'static str,
    },
    #[cfg(any(target_os = "macos", test))]
    Disconnected,
    #[cfg(any(target_os = "macos", test))]
    PermissionDenied,
    Format(String),
    Io(String),
    Backend(String),
}

impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            #[cfg(any(target_os = "macos", test))]
            Self::Gap { expected_frame, actual_frame, reason } => write!(
                f,
                "audio gap at input frame {expected_frame} (next {actual_frame}): {reason}; capture stopped, open segment incomplete"
            ),
            #[cfg(any(target_os = "macos", test))]
            Self::Disconnected => f.write_str("microphone disconnected or its audio route changed; capture stopped, open segment incomplete"),
            #[cfg(any(target_os = "macos", test))]
            Self::PermissionDenied => f.write_str("microphone permission denied; allow the terminal app in System Settings > Privacy & Security > Microphone, then retry"),
            Self::Format(s) => write!(f, "unsupported or malformed audio: {s}"),
            Self::Io(s) => write!(f, "audio I/O: {s}"),
            Self::Backend(s) => write!(f, "audio device: {s}"),
        }
    }
}

impl AudioError {
    pub(crate) fn is_recoverable_disconnect(&self) -> bool {
        #[cfg(any(target_os = "macos", test))]
        {
            matches!(self, Self::Disconnected)
        }
        #[cfg(not(any(target_os = "macos", test)))]
        {
            false
        }
    }

    pub(crate) fn is_permission_denied(&self) -> bool {
        #[cfg(any(target_os = "macos", test))]
        {
            matches!(self, Self::PermissionDenied)
        }
        #[cfg(not(any(target_os = "macos", test)))]
        {
            false
        }
    }
}

impl std::error::Error for AudioError {}

impl From<std::io::Error> for AudioError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value.to_string())
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NativeLevels {
    /// Linear full-scale peak and RMS of downmixed input, before resampling.
    pub peak: f32,
    pub rms: f32,
    /// At least one original channel reached full scale, even if stereo cancels.
    pub clipped: bool,
}

impl NativeLevels {
    fn measure(pcm: &[i16], clipped: bool) -> Self {
        if pcm.is_empty() {
            return Self::default();
        }
        let mut peak = 0.0_f64;
        let mut square = 0.0_f64;
        for &s in pcm {
            let x = f64::from(s) / 32768.0;
            peak = peak.max(x.abs());
            square += x * x;
        }
        Self {
            peak: peak as f32,
            rms: (square / pcm.len() as f64).sqrt() as f32,
            clipped,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AudioPacket {
    /// Exactly 320 samples except for the final clean EOF/stop tail.
    pub pcm: Vec<i16>,
    pub native: NativeLevels,
    /// Absolute number of native mono input frames consumed so far.
    pub input_frames: u64,
}

#[derive(Debug)]
pub enum AudioPoll {
    Packet(AudioPacket),
    /// Wait on the caller's control event for this duration. Never busy-spin.
    Wait(Duration),
    /// No timer is needed until the caller receives resume/stop/cancel.
    Paused,
    Eof,
}

struct NativeBatch {
    pcm: Vec<i16>,
    frames: u64,
    clipped: bool,
}

enum NativePoll {
    Batch(NativeBatch),
    Wait(Duration),
    Paused,
    Eof,
}

enum Source {
    File(file::Replay),
    #[cfg(target_os = "macos")]
    Microphone(macos::Capture),
    #[cfg(target_os = "linux")]
    LinuxPipe(linux_pipe::PipeCapture),
}

pub struct AudioSource {
    source: Source,
    format: AudioFormat,
    resampler: Resampler16k,
    pending: VecDeque<i16>,
    levels: NativeLevels,
    input_frames: u64,
    eof: bool,
    flushed: bool,
    parked: bool,
    disconnected: bool,
    output_samples: u64,
    epoch_output_start: u64,
    epoch_native_start: u64,
    native_frame_base: u64,
    fence_floor: u64,
}

impl AudioSource {
    pub fn open(file: Option<&Path>, device: Option<&str>) -> Result<Self, String> {
        Self::open_expected(file, device, None)
    }

    pub(crate) fn open_expected(
        file: Option<&Path>,
        device: Option<&str>,
        expected: Option<&AudioFormat>,
    ) -> Result<Self, String> {
        Self::open_typed(file, device, expected).map_err(|e| e.to_string())
    }

    fn open_typed(
        file: Option<&Path>,
        device: Option<&str>,
        expected: Option<&AudioFormat>,
    ) -> Result<Self, AudioError> {
        if file.is_some() && device.is_some() {
            return Err(AudioError::Format(
                "file input conflicts with --device".into(),
            ));
        }
        let (source, format) = if let Some(path) = file {
            let replay = file::Replay::open(path)?;
            let format = replay.format.clone();
            (Source::File(replay), format)
        } else {
            #[cfg(target_os = "macos")]
            {
                let pinned = expected
                    .and_then(|format| format.device_id.as_deref())
                    .or(device);
                let capture = macos::Capture::open_checked(pinned, expected)?;
                let format = capture.format.clone();
                (Source::Microphone(capture), format)
            }
            #[cfg(target_os = "linux")]
            {
                let capture = linux_pipe::PipeCapture::open(device)?;
                let format = capture.format.clone();
                (Source::LinuxPipe(capture), format)
            }
            #[cfg(not(any(target_os = "macos", target_os = "linux")))]
            {
                let _ = device;
                return Err(AudioError::Backend(
                    "microphone capture is available on macOS and Linux; pass a WAV/.pcm/.s16le file for portable replay".into(),
                ));
            }
        };
        if let Some(expected) = expected {
            probe::verify_input(expected, &format)?;
        }
        let resampler =
            Resampler16k::new(format.sample_rate).map_err(|e| AudioError::Format(e.to_string()))?;
        Ok(Self {
            source,
            format,
            resampler,
            pending: VecDeque::with_capacity(PACKET_SAMPLES * 3),
            levels: NativeLevels::default(),
            input_frames: 0,
            eof: false,
            flushed: false,
            parked: false,
            disconnected: false,
            output_samples: 0,
            epoch_output_start: 0,
            epoch_native_start: 0,
            native_frame_base: 0,
            fence_floor: 0,
        })
    }

    pub fn format(&self) -> &AudioFormat {
        &self.format
    }

    pub fn is_microphone(&self) -> bool {
        self.format.is_microphone
    }

    pub fn input_frames(&self) -> u64 {
        self.input_frames
    }

    /// Pause the source, retaining all audio already accepted into its bounded queue.
    pub fn set_paused(&mut self, paused: bool) -> Result<(), AudioError> {
        if self.disconnected {
            return Ok(());
        }
        match &mut self.source {
            Source::File(f) => {
                f.set_paused(paused, Instant::now());
                Ok(())
            }
            #[cfg(target_os = "macos")]
            Source::Microphone(c) => c.set_paused(paused),
            #[cfg(target_os = "linux")]
            Source::LinuxPipe(c) => c.set_paused(paused),
        }
    }

    /// Stop acquisition. Subsequent polls drain accepted audio and flush once.
    pub fn stop(&mut self) -> Result<(), AudioError> {
        if self.disconnected {
            self.eof = true;
            self.flushed = true;
            return Ok(());
        }
        match &mut self.source {
            Source::File(f) => {
                f.stop();
                Ok(())
            }
            #[cfg(target_os = "macos")]
            Source::Microphone(c) => c.stop(),
            #[cfg(target_os = "linux")]
            Source::LinuxPipe(c) => c.stop(),
        }
    }

    /// Number of native frames awaiting consumption, excluding the resampler's short tail.
    pub fn backlog_frames(&self) -> usize {
        match &self.source {
            Source::File(_) => 0,
            #[cfg(target_os = "macos")]
            Source::Microphone(c) => c.backlog_frames(),
            #[cfg(target_os = "linux")]
            Source::LinuxPipe(c) => c.backlog_frames(),
        }
    }

    /// First 16 kHz sample safely beyond native audio already accepted by the device.
    /// Includes samples waiting in packetisation and the resampler's lookahead because
    /// the watermark is calculated from native input, rather than emitted packets.
    pub(crate) fn training_fence_16k(&self) -> u64 {
        self.epoch_output_start
            .saturating_add(native_fence_16k(
                self.input_frames.saturating_sub(self.epoch_native_start),
                self.backlog_frames(),
                self.resampler.delay_input_samples(),
                self.format.sample_rate,
            ))
            .max(self.fence_floor)
    }

    pub fn poll(&mut self) -> Result<AudioPoll, AudioError> {
        self.poll_at(Instant::now())
    }

    fn packet(&mut self, count: usize) -> AudioPoll {
        self.output_samples = self.output_samples.saturating_add(count as u64);
        AudioPoll::Packet(AudioPacket {
            pcm: self.pending.drain(..count).collect(),
            native: self.levels,
            input_frames: self.input_frames,
        })
    }

    fn poll_at(&mut self, now: Instant) -> Result<AudioPoll, AudioError> {
        loop {
            if self.pending.len() >= PACKET_SAMPLES {
                return Ok(self.packet(PACKET_SAMPLES));
            }
            if self.eof {
                if !self.flushed {
                    self.pending.extend(self.resampler.flush());
                    self.flushed = true;
                    continue;
                }
                return Ok(if self.pending.is_empty() {
                    AudioPoll::Eof
                } else {
                    self.packet(self.pending.len())
                });
            }
            let native = match &mut self.source {
                Source::File(_) if self.parked => Ok(NativePoll::Eof),
                Source::File(f) => f.poll(now),
                #[cfg(target_os = "macos")]
                Source::Microphone(c) => c.poll(),
                #[cfg(target_os = "linux")]
                Source::LinuxPipe(c) => c.poll(),
            }?;
            match native {
                NativePoll::Batch(b) => {
                    self.levels = NativeLevels::measure(&b.pcm, b.clipped);
                    self.input_frames = self.native_frame_base.saturating_add(b.frames);
                    self.pending.extend(self.resampler.push(&b.pcm));
                }
                NativePoll::Wait(wait) => return Ok(AudioPoll::Wait(wait)),
                NativePoll::Paused => return Ok(AudioPoll::Paused),
                NativePoll::Eof => self.eof = true,
            }
        }
    }
}

fn native_fence_16k(consumed: u64, backlog: usize, delay: usize, rate: u32) -> u64 {
    let native = consumed
        .saturating_add(backlog as u64)
        .saturating_add(delay as u64);
    native.saturating_mul(16_000).div_ceil(u64::from(rate))
}

pub fn list_devices() -> Result<Vec<DeviceInfo>, String> {
    #[cfg(target_os = "macos")]
    {
        macos::list_devices().map_err(|e| e.to_string())
    }
    #[cfg(target_os = "linux")]
    {
        linux_pipe::list_devices().map_err(|e| e.to_string())
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        Err(
            "microphone device enumeration is available on macOS and Linux; use file replay on this platform"
                .into(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn training_fence_covers_native_backlog_and_resampler_at_capture_rates() {
        for rate in [16_000, 44_100, 48_000] {
            let delay = if rate == 16_000 { 0 } else { 16 };
            let fence = native_fence_16k(rate as u64, rate as usize / 2, delay, rate);
            assert!(fence >= 24_000);
            assert!(fence <= 24_016);
            assert_eq!(native_fence_16k(0, 0, 0, rate), 0);
        }
    }

    #[test]
    fn source_conflict_precedes_device_access() {
        let error = AudioSource::open(Some(Path::new("missing.wav")), Some("missing"))
            .err()
            .expect("source conflict");
        assert!(error.contains("conflicts"));
    }

    #[test]
    fn native_levels_are_before_resampling() {
        let levels = NativeLevels::measure(&[i16::MIN, 0, i16::MAX], true);
        assert_eq!(levels.peak, 1.0);
        assert!((levels.rms - (2.0_f32 / 3.0).sqrt()).abs() < 0.0001);
        assert!(levels.clipped);
    }

    #[test]
    fn replay_matches_existing_frontend_including_resampler_flush() {
        for rate in [16_000, 44_100, 48_000] {
            let dir = tempfile::tempdir().expect("test fixture");
            let path = dir.path().join("voice.wav");
            let pcm: Vec<i16> = (0..rate / 5 + 53)
                .map(|i| ((f64::from(i) * 0.019).sin() * 9000.0) as i16)
                .collect();
            ultra_frontend::write_wav_pcm16(&path, rate, &pcm).expect("test fixture");
            let expected = ultra_frontend::read_audio_16k_mono(&path).expect("test fixture");
            let mut source = AudioSource::open(Some(&path), None).expect("test fixture");
            let now = Instant::now() + Duration::from_secs(10);
            let mut actual = Vec::new();
            loop {
                match source.poll_at(now).expect("test fixture") {
                    AudioPoll::Packet(p) => {
                        assert!(p.pcm.len() <= PACKET_SAMPLES);
                        actual.extend(p.pcm);
                    }
                    AudioPoll::Eof => break,
                    other => panic!("unexpected {other:?}"),
                }
            }
            assert_eq!(actual, expected, "rate {rate}");
            assert!(matches!(
                source.poll_at(now).expect("test fixture"),
                AudioPoll::Eof
            ));
        }
    }

    #[test]
    fn raw_replay_retains_short_final_packet_and_clean_stop() {
        let mut f = tempfile::Builder::new()
            .suffix(".pcm")
            .tempfile()
            .expect("test fixture");
        let pcm: Vec<i16> = (0..777).map(|n| n as i16).collect();
        for s in &pcm {
            f.write_all(&s.to_le_bytes()).expect("test fixture");
        }
        let mut source = AudioSource::open(Some(f.path()), None).expect("test fixture");
        let now = Instant::now() + Duration::from_secs(2);
        let mut all = Vec::new();
        let mut lengths = Vec::new();
        loop {
            match source.poll_at(now).expect("test fixture") {
                AudioPoll::Packet(p) => {
                    lengths.push(p.pcm.len());
                    all.extend(p.pcm);
                }
                AudioPoll::Eof => break,
                other => panic!("unexpected {other:?}"),
            }
        }
        assert_eq!(all, pcm);
        assert_eq!(lengths, [320, 320, 137]);
        let mut stopped = AudioSource::open(Some(f.path()), None).expect("test fixture");
        stopped.stop().expect("test fixture");
        assert!(matches!(
            stopped.poll_at(now).expect("test fixture"),
            AudioPoll::Eof
        ));
    }
}
