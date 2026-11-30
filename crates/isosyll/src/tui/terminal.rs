//! Terminal lifecycle with restoration on normal exit, errors, and unwinding.

use std::io::{self, Stdout};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crossterm::cursor::{Hide, Show};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;

type PanicHook = Arc<dyn Fn(&std::panic::PanicHookInfo<'_>) + Send + Sync + 'static>;

fn restore(restored: &AtomicBool) {
    if restored.swap(true, Ordering::AcqRel) {
        return;
    }
    let _ = disable_raw_mode();
    let _ = execute!(io::stdout(), Show, LeaveAlternateScreen);
}

pub struct TerminalGuard {
    terminal: Terminal<CrosstermBackend<Stdout>>,
    previous_hook: Option<PanicHook>,
    restored: Arc<AtomicBool>,
}

impl TerminalGuard {
    pub fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        let restored = Arc::new(AtomicBool::new(false));
        let result = (|| {
            let mut stdout = io::stdout();
            execute!(stdout, EnterAlternateScreen, Hide)?;
            Terminal::new(CrosstermBackend::new(stdout))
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
        })
    }

    pub fn terminal_mut(&mut self) -> &mut Terminal<CrosstermBackend<Stdout>> {
        &mut self.terminal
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
