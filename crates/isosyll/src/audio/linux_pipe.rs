//! Zero-C-dep Linux microphone bridge (`pw-cat` / `parec` / `arecord`) for static `musl` & glibc.
#![forbid(unsafe_code)]

use std::io::Read;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crossbeam_channel::{bounded, Receiver, TryRecvError};

use super::{AudioError, AudioFormat, DeviceInfo, NativeBatch, NativePoll, PACKET_SAMPLES};

const PIPE_RATE: u32 = 16_000;
const PIPE_BYTES_PER_PACKET: usize = PACKET_SAMPLES * 2;

pub(super) struct PipeCapture {
    pub(super) format: AudioFormat,
    child: Option<Child>,
    rx: Receiver<Result<NativeBatch, AudioError>>,
    stop: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    reader: Option<JoinHandle<()>>,
    overrun: Arc<AtomicBool>,
}

impl PipeCapture {
    pub(super) fn open(device: Option<&str>) -> Result<Self, AudioError> {
        let (tool, mut cmd, device_id) = build_command(device)?;
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = cmd.spawn().map_err(|e| {
            AudioError::Backend(format!(
                "failed to launch Linux mic bridge '{tool}': {e} (install pipewire-utils, pulseaudio-utils, or alsa-utils, or pass an audio file)"
            ))
        })?;
        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| AudioError::Backend("mic bridge stdout unavailable".into()))?;

        let (tx, rx) = bounded::<Result<NativeBatch, AudioError>>(64);
        let stop = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));
        let stop_r = Arc::clone(&stop);
        let paused_r = Arc::clone(&paused);
        let overrun = Arc::new(AtomicBool::new(false));
        let overrun_r = Arc::clone(&overrun);

        let reader = thread::spawn(move || {
            let mut raw = [0u8; PIPE_BYTES_PER_PACKET];
            let mut frames = 0_u64;
            while !stop_r.load(Ordering::Acquire) {
                match read_exact_or_eof(&mut stdout, &mut raw) {
                    Ok(0) => break,
                    Ok(n) => {
                        let samples = n / 2;
                        if samples == 0 {
                            continue;
                        }
                        if paused_r.load(Ordering::Acquire) {
                            continue;
                        }
                        let mut pcm = Vec::with_capacity(samples);
                        let mut clipped = false;
                        for pair in raw[..samples * 2].chunks_exact(2) {
                            let s = i16::from_le_bytes([pair[0], pair[1]]);
                            clipped |= s == i16::MIN || s == i16::MAX;
                            pcm.push(s);
                        }
                        frames += samples as u64;
                        if tx
                            .try_send(Ok(NativeBatch {
                                pcm,
                                frames,
                                clipped,
                            }))
                            .is_err()
                        {
                            // Never block shutdown behind a full queue. Retain the
                            // fault separately, then drain the accepted prefix.
                            overrun_r.store(true, Ordering::Release);
                            break;
                        }
                    }
                    Err(e) => {
                        if !stop_r.load(Ordering::Acquire)
                            && tx.try_send(Err(AudioError::Io(e.to_string()))).is_err()
                        {
                            overrun_r.store(true, Ordering::Release);
                        }
                        break;
                    }
                }
            }
        });

        let label = match device {
            Some(d) => format!("Linux mic ({tool}: {d})"),
            None => format!("Linux default mic ({tool})"),
        };
        Ok(Self {
            format: AudioFormat {
                label,
                sample_rate: PIPE_RATE,
                channels: 1,
                sample_format: "PCM16".into(),
                is_microphone: true,
                device_id: Some(device_id),
            },
            child: Some(child),
            rx,
            stop,
            paused,
            reader: Some(reader),
            overrun,
        })
    }

    pub(super) fn set_paused(&mut self, paused: bool) -> Result<(), AudioError> {
        self.paused.store(paused, Ordering::Release);
        Ok(())
    }

    pub(super) fn stop(&mut self) -> Result<(), AudioError> {
        self.stop.store(true, Ordering::Release);
        self.paused.store(false, Ordering::Release);
        self.kill_child();
        if let Some(reader) = self.reader.take() {
            reader
                .join()
                .map_err(|_| AudioError::Backend("Linux capture reader panicked".into()))?;
        }
        Ok(())
    }

    pub(super) fn backlog_frames(&self) -> usize {
        self.rx.len() * PACKET_SAMPLES
    }

    pub(super) fn poll(&mut self) -> Result<NativePoll, AudioError> {
        if self.paused.load(Ordering::Acquire) {
            return Ok(NativePoll::Paused);
        }
        match self.rx.try_recv() {
            Ok(Ok(batch)) => Ok(NativePoll::Batch(batch)),
            Ok(Err(e)) => Err(e),
            Err(TryRecvError::Empty) => Ok(NativePoll::Wait(Duration::from_millis(10))),
            Err(TryRecvError::Disconnected) if self.overrun.load(Ordering::Acquire) => {
                Err(AudioError::Backend("Linux microphone pipe overrun".into()))
            }
            Err(TryRecvError::Disconnected) => Ok(NativePoll::Eof),
        }
    }

    fn kill_child(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for PipeCapture {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.kill_child();
        if let Some(handle) = self.reader.take() {
            let _ = handle.join();
        }
    }
}

fn read_exact_or_eof(reader: &mut impl Read, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..])? {
            0 => break,
            n => filled += n,
        }
    }
    Ok(filled)
}

fn which_exists(bin: &str) -> bool {
    let Some(path) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&path).any(|dir| dir.join(bin).is_file())
}

fn build_command(device: Option<&str>) -> Result<(&'static str, Command, String), AudioError> {
    if let Some((backend, target)) = device
        .and_then(|id| id.split_once(':'))
        .filter(|(backend, _)| matches!(*backend, "pipewire" | "pulse" | "alsa"))
    {
        let (tool, args, flag) = match backend {
            "pipewire" => (
                "pw-cat",
                vec![
                    "--record",
                    "--raw",
                    "--rate",
                    "16000",
                    "--channels",
                    "1",
                    "--format",
                    "s16",
                ],
                "--target",
            ),
            "pulse" => (
                "parec",
                vec!["--format=s16le", "--rate=16000", "--channels=1", "--raw"],
                "--device",
            ),
            "alsa" => (
                "arecord",
                vec!["-q", "-t", "raw", "-f", "S16_LE", "-r", "16000", "-c", "1"],
                "-D",
            ),
            _ => return Err(AudioError::Backend("unknown Linux device backend".into())),
        };
        if target.is_empty() || !which_exists(tool) {
            return Err(AudioError::Backend(
                "original Linux capture backend/device unavailable".into(),
            ));
        }
        let mut command = Command::new(tool);
        command.args(args);
        if target != "default" {
            command.args([flag, target]);
        }
        if backend == "pipewire" {
            command.arg("-");
        }
        return Ok((tool, command, device.unwrap_or_default().to_owned()));
    }
    if which_exists("pw-cat") {
        let mut cmd = Command::new("pw-cat");
        cmd.args([
            "--record",
            "--raw",
            "--rate",
            "16000",
            "--channels",
            "1",
            "--format",
            "s16",
        ]);
        if let Some(d) = device {
            cmd.args(["--target", d]);
        }
        cmd.arg("-");
        let id = format!("pipewire:{}", device.unwrap_or("default"));
        return Ok(("pw-cat", cmd, id));
    }
    if which_exists("parec") {
        let mut cmd = Command::new("parec");
        cmd.args(["--format=s16le", "--rate=16000", "--channels=1", "--raw"]);
        if let Some(d) = device {
            cmd.arg(format!("--device={d}"));
        }
        let id = format!("pulse:{}", device.unwrap_or("default"));
        return Ok(("parec", cmd, id));
    }
    if which_exists("arecord") {
        let mut cmd = Command::new("arecord");
        cmd.args(["-q", "-t", "raw", "-f", "S16_LE", "-r", "16000", "-c", "1"]);
        if let Some(d) = device {
            cmd.args(["-D", d]);
        }
        let id = format!("alsa:{}", device.unwrap_or("default"));
        return Ok(("arecord", cmd, id));
    }
    Err(AudioError::Backend(
        "no Linux microphone capture tool found (tried pw-cat, parec, arecord); pass a WAV/.pcm file for replay".into(),
    ))
}

pub(super) fn list_devices() -> Result<Vec<DeviceInfo>, AudioError> {
    let mut out = Vec::new();
    for (bin, id, name) in [
        (
            "pw-cat",
            "pipewire:default",
            "PipeWire default microphone (pw-cat)",
        ),
        (
            "parec",
            "pulse:default",
            "PulseAudio default microphone (parec)",
        ),
        (
            "arecord",
            "alsa:default",
            "ALSA default microphone (arecord)",
        ),
    ] {
        if which_exists(bin) {
            out.push(DeviceInfo {
                id: id.into(),
                name: name.into(),
                is_default: out.is_empty(),
            });
        }
    }
    if out.is_empty() {
        return Err(AudioError::Backend(
            "no Linux capture tools found (pw-cat, parec, arecord)".into(),
        ));
    }
    Ok(out)
}
