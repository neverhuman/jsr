//! Incremental PCM16 WAV/raw replay. No recording-length allocation is made.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::time::{Duration, Instant};

use super::{AudioError, AudioFormat, NativeBatch, NativePoll};

pub(super) struct Replay {
    reader: BufReader<File>,
    pub(super) format: AudioFormat,
    remaining_bytes: u64,
    frames: u64,
    origin: Instant,
    paused_at: Option<Instant>,
    stopped: bool,
    // Maximum 20 ms at the largest supported native rate, stereo PCM16.
    bytes: Vec<u8>,
}

fn format_error(message: &str) -> AudioError {
    AudioError::Format(message.into())
}

impl Replay {
    pub(super) fn open(path: &Path) -> Result<Self, AudioError> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        let mut reader = BufReader::with_capacity(16 * 1024, file);
        let raw = path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.eq_ignore_ascii_case("pcm") || s.eq_ignore_ascii_case("s16le"));
        let (sample_rate, channels, remaining_bytes) = if raw {
            if len % 2 != 0 {
                return Err(format_error("raw s16le file has odd byte length"));
            }
            (16_000, 1, len)
        } else {
            scan_wav(&mut reader, len)?
        };
        let max_frames = usize::try_from(sample_rate.div_ceil(50))
            .map_err(|_| format_error("sample rate is too large"))?;
        Ok(Self {
            reader,
            format: AudioFormat {
                label: path.display().to_string(),
                sample_rate,
                channels,
                sample_format: "PCM16".into(),
                is_microphone: false,
                device_id: None,
            },
            remaining_bytes,
            frames: 0,
            origin: Instant::now(),
            paused_at: None,
            stopped: false,
            bytes: vec![0; max_frames * usize::from(channels) * 2],
        })
    }

    pub(super) fn set_paused(&mut self, paused: bool, now: Instant) {
        match (paused, self.paused_at) {
            (true, None) => self.paused_at = Some(now),
            (false, Some(since)) => {
                self.origin += now.saturating_duration_since(since);
                self.paused_at = None;
            }
            _ => {}
        }
    }

    pub(super) fn stop(&mut self) {
        self.stopped = true;
    }

    pub(super) fn poll(&mut self, now: Instant) -> Result<NativePoll, AudioError> {
        if self.stopped || self.remaining_bytes == 0 {
            return Ok(NativePoll::Eof);
        }
        if self.paused_at.is_some() {
            return Ok(NativePoll::Paused);
        }
        let count = usize::try_from(self.remaining_bytes.min(self.bytes.len() as u64))
            .map_err(|_| format_error("invalid audio block length"))?;
        let frame_bytes = usize::from(self.format.channels) * 2;
        let frame_count = count / frame_bytes;
        let due = Duration::from_secs_f64(
            (self.frames + frame_count as u64) as f64 / f64::from(self.format.sample_rate),
        );
        let elapsed = now.saturating_duration_since(self.origin);
        if elapsed < due {
            return Ok(NativePoll::Wait(
                (due - elapsed).min(Duration::from_millis(20)),
            ));
        }
        // A truncated file is an explicit I/O error, never silently shortened audio.
        self.reader.read_exact(&mut self.bytes[..count])?;
        self.remaining_bytes -= count as u64;
        self.frames += frame_count as u64;
        let mut pcm = Vec::with_capacity(frame_count);
        let mut clipped = false;
        for frame in self.bytes[..count].chunks_exact(frame_bytes) {
            let left = i16::from_le_bytes([frame[0], frame[1]]);
            clipped |= left == i16::MIN || left == i16::MAX;
            let mono = if self.format.channels == 2 {
                let right = i16::from_le_bytes([frame[2], frame[3]]);
                clipped |= right == i16::MIN || right == i16::MAX;
                // Match ultra_frontend::wav::to_mono exactly, including odd sums.
                ((i32::from(left) + i32::from(right)) / 2) as i16
            } else {
                left
            };
            pcm.push(mono);
        }
        Ok(NativePoll::Batch(NativeBatch {
            pcm,
            frames: self.frames,
            clipped,
        }))
    }
}

fn scan_wav(reader: &mut (impl Read + Seek), file_len: u64) -> Result<(u32, u16, u64), AudioError> {
    let mut header = [0_u8; 12];
    reader.read_exact(&mut header)?;
    if &header[..4] != b"RIFF" || &header[8..] != b"WAVE" {
        return Err(format_error("expected PCM16 RIFF/WAVE or .pcm/.s16le"));
    }
    let riff_end = u64::from(u32::from_le_bytes(
        header[4..8]
            .try_into()
            .map_err(|_| format_error("RIFF length"))?,
    )) + 8;
    if riff_end > file_len || riff_end < 12 {
        return Err(format_error("truncated or invalid RIFF length"));
    }
    let mut format = None;
    let mut pos = 12_u64;
    // This also bounds processing time for a malicious file full of zero-size chunks.
    for _ in 0..4096 {
        if pos + 8 > riff_end {
            break;
        }
        let mut chunk = [0_u8; 8];
        reader.read_exact(&mut chunk)?;
        pos += 8;
        let len = u64::from(u32::from_le_bytes(
            chunk[4..8]
                .try_into()
                .map_err(|_| format_error("chunk length"))?,
        ));
        let end = pos
            .checked_add(len)
            .ok_or_else(|| format_error("WAV length overflow"))?;
        if end > riff_end {
            return Err(format_error("truncated WAV chunk"));
        }
        match &chunk[..4] {
            b"fmt " => {
                if len < 16 {
                    return Err(format_error("truncated fmt chunk"));
                }
                let mut fmt = [0_u8; 16];
                reader.read_exact(&mut fmt)?;
                let tag = u16::from_le_bytes([fmt[0], fmt[1]]);
                let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
                let rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
                let byte_rate = u32::from_le_bytes([fmt[8], fmt[9], fmt[10], fmt[11]]);
                let align = u16::from_le_bytes([fmt[12], fmt[13]]);
                let bits = u16::from_le_bytes([fmt[14], fmt[15]]);
                if tag != 1 || bits != 16 || !(1..=2).contains(&channels) {
                    return Err(format_error("WAV must be PCM16 mono or stereo"));
                }
                if !(4_000..=192_000).contains(&rate) {
                    return Err(format_error("WAV sample rate must be 4000..192000 Hz"));
                }
                if align != channels * 2 || byte_rate != rate * u32::from(align) {
                    return Err(format_error(
                        "inconsistent WAV block alignment or byte rate",
                    ));
                }
                format = Some((rate, channels));
            }
            b"data" => {
                let (rate, channels) =
                    format.ok_or_else(|| format_error("fmt chunk must precede data"))?;
                if len % (u64::from(channels) * 2) != 0 {
                    return Err(format_error("partial sample frame in WAV data"));
                }
                return Ok((rate, channels, len));
            }
            _ => {}
        }
        pos = end + (len & 1);
        if pos > riff_end {
            return Err(format_error("missing RIFF chunk padding"));
        }
        reader.seek(SeekFrom::Start(pos))?;
    }
    Err(format_error(
        "missing data chunk or excessive WAV header chunks",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Cursor, Write};

    fn wav(channels: u16, rate: u32, data: &[u8]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"RIFF");
        b.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        b.extend_from_slice(b"WAVEfmt ");
        b.extend_from_slice(&16_u32.to_le_bytes());
        b.extend_from_slice(&1_u16.to_le_bytes());
        b.extend_from_slice(&channels.to_le_bytes());
        b.extend_from_slice(&rate.to_le_bytes());
        b.extend_from_slice(&(rate * u32::from(channels) * 2).to_le_bytes());
        b.extend_from_slice(&(channels * 2).to_le_bytes());
        b.extend_from_slice(&16_u16.to_le_bytes());
        b.extend_from_slice(b"data");
        b.extend_from_slice(&(data.len() as u32).to_le_bytes());
        b.extend_from_slice(data);
        b
    }

    #[test]
    fn strict_headers_reject_truncation_and_partial_frames() {
        for b in [wav(2, 48_000, &[0; 2]), wav(1, 0, &[0; 2])] {
            assert!(scan_wav(&mut Cursor::new(&b), b.len() as u64).is_err());
        }
        let mut b = wav(1, 48_000, &[0; 2]);
        b.pop();
        assert!(scan_wav(&mut Cursor::new(&b), b.len() as u64).is_err());
    }

    #[test]
    fn stereo_downmix_matches_frontend_for_odd_sums_and_clipping() {
        let samples = [i16::MIN, i16::MAX, 5, -2, -5, 2, 123, 456];
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let mut file = tempfile::Builder::new()
            .suffix(".wav")
            .tempfile()
            .expect("test fixture");
        file.write_all(&wav(2, 44_100, &bytes))
            .expect("test fixture");
        let mut replay = Replay::open(file.path()).expect("test fixture");
        match replay
            .poll(replay.origin + Duration::from_secs(1))
            .expect("test fixture")
        {
            NativePoll::Batch(batch) => {
                assert_eq!(
                    batch.pcm,
                    ultra_frontend::wav::to_mono(2, &samples).expect("test fixture")
                );
                assert!(batch.clipped);
            }
            _ => panic!("expected native block"),
        }
    }

    #[test]
    fn replay_pacing_and_pause_use_native_frame_time() {
        let mut f = tempfile::Builder::new()
            .suffix(".pcm")
            .tempfile()
            .expect("test fixture");
        f.write_all(&[0_u8; 1280]).expect("test fixture");
        let mut replay = Replay::open(f.path()).expect("test fixture");
        let origin = replay.origin;
        assert!(matches!(
            replay.poll(origin).expect("test fixture"),
            NativePoll::Wait(_)
        ));
        assert!(matches!(
            replay
                .poll(origin + Duration::from_millis(20))
                .expect("test fixture"),
            NativePoll::Batch(_)
        ));
        replay.set_paused(true, origin + Duration::from_millis(20));
        assert!(matches!(
            replay
                .poll(origin + Duration::from_secs(20))
                .expect("test fixture"),
            NativePoll::Paused
        ));
        replay.set_paused(false, origin + Duration::from_secs(10));
        assert!(matches!(
            replay
                .poll(origin + Duration::from_secs(10))
                .expect("test fixture"),
            NativePoll::Wait(_)
        ));
        assert!(matches!(
            replay
                .poll(origin + Duration::from_millis(10_020))
                .expect("test fixture"),
            NativePoll::Batch(_)
        ));
        assert!(matches!(
            replay
                .poll(origin + Duration::from_secs(11))
                .expect("test fixture"),
            NativePoll::Eof
        ));
    }

    #[test]
    fn large_data_is_read_in_fixed_size_blocks() {
        let mut f = tempfile::Builder::new()
            .suffix(".pcm")
            .tempfile()
            .expect("test fixture");
        // A sparse long recording tests the header/read boundary without large allocation.
        f.as_file_mut()
            .set_len(2 * 16_000 * 60 * 60)
            .expect("test fixture");
        let mut replay = Replay::open(f.path()).expect("test fixture");
        assert_eq!(replay.bytes.len(), 640);
        match replay
            .poll(replay.origin + Duration::from_secs(1))
            .expect("test fixture")
        {
            NativePoll::Batch(b) => assert_eq!(b.pcm.len(), 320),
            _ => panic!("expected fixed block"),
        }
    }
}
