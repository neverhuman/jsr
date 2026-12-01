//! Zero-dependency non-blocking WAV clip playback for `F7 Train` `[s]` Recordings Review.
//! Uses native OS tools (`afplay` on macOS; `pw-play` / `paplay` / `aplay` on Linux) and
//! guarantees the child process is killed cleanly on stop or `Drop`.
#![forbid(unsafe_code)]

use std::path::Path;
use std::process::{Child, Command, Stdio};

/// Non-blocking single-clip audio player.
#[derive(Default)]
pub struct ClipPlayer {
    child: Option<Child>,
    playing_utt_id: Option<String>,
}

impl ClipPlayer {
    pub fn is_playing(&self) -> bool {
        self.child.is_some()
    }

    pub fn playing_utt_id(&self) -> Option<&str> {
        self.playing_utt_id.as_deref()
    }

    /// Start playing `wav_path` for `utt_id`, replacing any currently playing clip.
    pub fn play(&mut self, utt_id: &str, wav_path: &Path) -> Result<(), String> {
        self.stop();
        if !wav_path.is_file() {
            return Err(format!("clip audio missing: {}", wav_path.display()));
        }
        #[cfg(target_os = "macos")]
        let candidates: &[(&str, &[&str])] = &[("afplay", &[])];
        #[cfg(not(target_os = "macos"))]
        let candidates: &[(&str, &[&str])] =
            &[("pw-play", &[]), ("paplay", &[]), ("aplay", &["-q"])];

        for &(bin, args) in candidates {
            let spawn = Command::new(bin)
                .args(args)
                .arg(wav_path)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn();
            if let Ok(child) = spawn {
                self.child = Some(child);
                self.playing_utt_id = Some(utt_id.to_owned());
                return Ok(());
            }
        }
        Err("no native audio player found (tried pw-play/paplay/aplay/afplay)".into())
    }

    /// Stop active playback immediately.
    pub fn stop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        self.playing_utt_id = None;
    }

    /// Non-blocking poll; returns `true` on the tick playback finishes naturally.
    pub fn poll_finished(&mut self) -> bool {
        let done = match self.child.as_mut() {
            Some(child) => matches!(child.try_wait(), Ok(Some(_)) | Err(_)),
            None => false,
        };
        if done {
            self.child = None;
            self.playing_utt_id = None;
            true
        } else {
            false
        }
    }
}

impl Drop for ClipPlayer {
    fn drop(&mut self) {
        self.stop();
    }
}
