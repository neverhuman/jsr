//! Terminal lifecycle with DEC Synchronized Output (`?2026h`), focus events, and byte counting.

use std::io::{self, Stdout, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crossterm::cursor::{Hide, Show};
use crossterm::event::{
    DisableFocusChange, DisableMouseCapture, EnableFocusChange, EnableMouseCapture,
};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, BeginSynchronizedUpdate, EndSynchronizedUpdate,
    EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;

type PanicHook = Arc<dyn Fn(&std::panic::PanicHookInfo<'_>) + Send + Sync + 'static>;

/// Counting writer around `Stdout` so the Adaptive Compute Governor measures real TTY bytes/sec.
pub struct CountingStdout {
    inner: Stdout,
    bytes: Arc<AtomicU64>,
}

impl CountingStdout {
    fn new(inner: Stdout, bytes: Arc<AtomicU64>) -> Self {
        Self { inner, bytes }
    }
}

impl Write for CountingStdout {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let written = self.inner.write(buf)?;
        self.bytes.fetch_add(written as u64, Ordering::Relaxed);
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

fn restore(restored: &AtomicBool) {
    if restored.swap(true, Ordering::AcqRel) {
        return;
    }
    let _ = disable_raw_mode();
    let _ = execute!(
        io::stdout(),
        EndSynchronizedUpdate,
        DisableMouseCapture,
        DisableFocusChange,
        Show,
        LeaveAlternateScreen
    );
}

pub struct TerminalGuard {
    terminal: Terminal<CrosstermBackend<CountingStdout>>,
    previous_hook: Option<PanicHook>,
    restored: Arc<AtomicBool>,
    bytes_written: Arc<AtomicU64>,
    mouse_captured: bool,
}

impl TerminalGuard {
    pub fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        let restored = Arc::new(AtomicBool::new(false));
        let bytes_written = Arc::new(AtomicU64::new(0));
        let result = (|| {
            let mut stdout = io::stdout();
            execute!(stdout, EnterAlternateScreen, Hide, EnableFocusChange)?;
            let writer = CountingStdout::new(stdout, Arc::clone(&bytes_written));
            Terminal::new(CrosstermBackend::new(writer))
        })();
        let terminal = match result {
            Ok(terminal) => terminal,
            Err(error) => {
                restore(&restored);
                return Err(error);
            }
        };
        let previous_hook: PanicHook = Arc::from(std::panic::take_hook());
        let panic_previous = Arc::clone(&previous_hook);
        let panic_restored = Arc::clone(&restored);
        std::panic::set_hook(Box::new(move |info| {
            // A replaceable detector has its own narrow catch boundary and switches
            // to continuous ASR. Every other thread/panic still restores immediately.
            if crate::sleep::detector_panic_is_recoverable() {
                return;
            }
            restore(&panic_restored);
            panic_previous(info);
        }));
        Ok(Self {
            terminal,
            previous_hook: Some(previous_hook),
            restored,
            bytes_written,
            mouse_captured: false,
        })
    }

    /// Scoped mouse capture toggle (enabled ONLY inside `F7 Train` `[s]` Recordings Review).
    pub fn set_mouse_capture(&mut self, enable: bool) {
        if self.mouse_captured == enable {
            return;
        }
        self.mouse_captured = enable;
        if enable {
            let _ = execute!(self.terminal.backend_mut(), EnableMouseCapture);
        } else {
            let _ = execute!(self.terminal.backend_mut(), DisableMouseCapture);
        }
    }

    pub fn terminal_mut(&mut self) -> &mut Terminal<CrosstermBackend<CountingStdout>> {
        &mut self.terminal
    }

    /// Draw one frame atomically inside DEC Synchronized Output (`?2026h` .. `?2026l`),
    /// returning `(bytes_written, draw_ms)`.
    pub fn draw_synchronized(
        &mut self,
        f: impl FnOnce(&mut ratatui::Frame<'_>),
    ) -> io::Result<(u64, f64)> {
        let before = self.bytes_written.load(Ordering::Relaxed);
        let t0 = Instant::now();
        let _ = execute!(self.terminal.backend_mut(), BeginSynchronizedUpdate);
        let res = self.terminal.draw(f).map(|_| ());
        let _ = execute!(self.terminal.backend_mut(), EndSynchronizedUpdate);
        res?;
        let after = self.bytes_written.load(Ordering::Relaxed);
        Ok((
            after.saturating_sub(before),
            t0.elapsed().as_secs_f64() * 1_000.0,
        ))
    }

    /// Emit an OSC-52 clipboard sequence cleanly without corrupting the Ratatui buffer.
    pub fn write_osc52(&mut self, seq: &str) -> io::Result<()> {
        let out = self.terminal.backend_mut();
        out.write_all(seq.as_bytes())?;
        out.flush()
    }

    pub fn is_restored(&self) -> bool {
        self.restored.load(Ordering::Acquire)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        restore(&self.restored);
        // set_hook itself panics during unwinding; the installed hook already restored the TTY.
        if !std::thread::panicking() {
            if let Some(previous) = self.previous_hook.take() {
                std::panic::set_hook(Box::new(move |info| previous(info)));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires an actual PTY; run with script and --test-threads=1"]
    fn restores_terminal_after_unwind_in_a_real_pty() {
        let result = std::panic::catch_unwind(|| {
            let _guard = TerminalGuard::enter().expect("PTY terminal");
            panic!("expected terminal restoration witness");
        });
        assert!(result.is_err());
        assert!(!crossterm::terminal::is_raw_mode_enabled().expect("raw-mode state"));
    }

    #[test]
    #[ignore = "requires an actual PTY; run with script and --test-threads=1"]
    fn recoverable_detector_panic_keeps_pty_until_drop_and_other_panics_restore() {
        let guard = TerminalGuard::enter().expect("PTY terminal");
        let mut route = crate::sleep::panicking_route_for_test();
        route.ingest(&[0; 320]).expect("detector panic falls back");
        assert!(route.stats().detector_failed);
        assert!(
            !guard.is_restored(),
            "caught detector panic restored the active TUI"
        );
        assert!(crossterm::terminal::is_raw_mode_enabled().expect("raw-mode state"));
        assert!(!crate::sleep::detector_panic_is_recoverable());
        drop(guard);
        assert!(!crossterm::terminal::is_raw_mode_enabled().expect("drop restoration"));

        let guard = TerminalGuard::enter().expect("second PTY terminal");
        assert!(std::panic::catch_unwind(|| panic!("ordinary worker panic witness")).is_err());
        assert!(
            guard.is_restored(),
            "ordinary panic did not restore immediately"
        );
        assert!(!crossterm::terminal::is_raw_mode_enabled().expect("panic restoration"));
        drop(guard);
    }
}
