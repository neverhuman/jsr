use super::*;
use std::time::{Duration, Instant};
const TAIL_GUARD: Duration = Duration::from_millis(350);
pub(super) trait Backend {
    fn select(&mut self, next: bool) -> Result<OutputDevice, String>;
    fn start(&mut self, pcm: Arc<[i16]>) -> Result<(), String>;
    /// True only after queued clip samples have reached their predicted DAC end.
    fn finished(&self) -> Result<bool, String>;
    fn stop(&mut self) -> Duration;
}
#[cfg(not(target_os = "macos"))]
struct Unsupported;
#[cfg(not(target_os = "macos"))]
impl Backend for Unsupported {
    fn select(&mut self, _: bool) -> Result<OutputDevice, String> {
        Err("Native review playback is available on macOS; Linux review and statistics remain available".into())
    }
    fn start(&mut self, _: Arc<[i16]>) -> Result<(), String> {
        Err("Native playback unavailable".into())
    }
    fn finished(&self) -> Result<bool, String> {
        Ok(false)
    }
    fn stop(&mut self) -> Duration {
        Duration::ZERO
    }
}
pub(super) fn run(
    commands: Receiver<Command>,
    priority: Receiver<Command>,
    events: Sender<PlaybackEvent>,
    shutdown: Arc<AtomicBool>,
) {
    #[cfg(target_os = "macos")]
    let mut backend = super::native::Native::default();
    #[cfg(not(target_os = "macos"))]
    let mut backend = Unsupported;
    run_backend(commands, priority, events, shutdown, &mut backend);
}
fn run_backend(
    commands: Receiver<Command>,
    priority: Receiver<Command>,
    events: Sender<PlaybackEvent>,
    shutdown: Arc<AtomicBool>,
    backend: &mut dyn Backend,
) {
    macro_rules! emit {
        ($event:expr) => {
            if !send_event(&events, &shutdown, $event) {
                backend.stop();
                return;
            }
        };
    }
    let mut token = None;
    let mut latest = 0;
    let mut active: Option<(u64, String)> = None;
    let mut pending = None;
    let mut drain: Option<(Instant, u64, u64)> = None;
    loop {
        if shutdown.load(Ordering::Acquire) {
            backend.stop();
            break;
        }
        let command = crossbeam_channel::select_biased! {
            recv(priority) -> message => message.map_err(|_| crossbeam_channel::RecvTimeoutError::Disconnected),
            recv(commands) -> message => message.map_err(|_| crossbeam_channel::RecvTimeoutError::Disconnected),
            default(Duration::from_millis(15)) => Err(crossbeam_channel::RecvTimeoutError::Timeout),
        };
        match command {
            Ok(Command::Shutdown) | Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                backend.stop();
                break;
            }
            Ok(Command::Arm(current)) => {
                backend.stop();
                active = None;
                pending = None;
                drain = None;
                token = Some(current);
                latest = 0;
                match backend.select(false) {
                    Ok(device) => {
                        emit!(PlaybackEvent::Ready {
                            token: current,
                            device,
                        });
                    }
                    Err(message) => {
                        emit!(PlaybackEvent::Failed {
                            token: current,
                            message,
                        });
                    }
                }
            }
            Ok(Command::NextDevice(current)) if token == Some(current) => {
                backend.stop();
                active = None;
                pending = None;
                match backend.select(true) {
                    Ok(device) => {
                        emit!(PlaybackEvent::Ready {
                            token: current,
                            device,
                        });
                    }
                    Err(message) => {
                        emit!(PlaybackEvent::Failed {
                            token: current,
                            message,
                        });
                    }
                }
            }
            Ok(Command::Play {
                token: current,
                generation,
                utt_id,
                pcm,
            }) if token == Some(current) && generation >= latest => {
                latest = generation;
                let tail = backend.stop();
                active = None;
                pending = Some((generation, utt_id, pcm));
                let until = Instant::now() + tail + TAIL_GUARD;
                drain = Some((
                    drain.map_or(until, |(old, _, _)| old.max(until)),
                    current,
                    generation,
                ));
            }
            Ok(Command::Stop {
                token: current,
                generation,
            }) if token == Some(current) && generation >= latest => {
                latest = generation;
                let tail = backend.stop();
                active = None;
                pending = None;
                let until = Instant::now() + tail + TAIL_GUARD;
                drain = Some((
                    drain.map_or(until, |(old, _, _)| old.max(until)),
                    current,
                    generation,
                ));
            }
            Ok(_) | Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
        }
        if let Some((generation, _)) = active.as_ref() {
            let result = backend.finished();
            if !matches!(result, Ok(false)) {
                let generation = *generation;
                let tail = backend.stop();
                active = None;
                if let Err(message) = result {
                    emit!(PlaybackEvent::Failed {
                        token: token.unwrap_or(0),
                        message,
                    });
                }
                drain = Some((
                    Instant::now() + tail + TAIL_GUARD,
                    token.unwrap_or(0),
                    generation,
                ));
            }
        }
        if let Some((_, current, generation)) =
            drain.filter(|(until, _, _)| Instant::now() >= *until)
        {
            drain = None;
            emit!(PlaybackEvent::Drained {
                token: current,
                generation,
            });
            if let Some((generation, utt_id, pcm)) = pending.take() {
                match backend.start(pcm) {
                    Ok(()) => {
                        active = Some((generation, utt_id.clone()));
                        emit!(PlaybackEvent::Started {
                            token: current,
                            generation,
                            utt_id,
                        });
                    }
                    Err(message) => {
                        emit!(PlaybackEvent::Failed {
                            token: current,
                            message,
                        });
                    }
                }
            }
        }
    }
}
fn send_event(
    events: &Sender<PlaybackEvent>,
    shutdown: &AtomicBool,
    mut event: PlaybackEvent,
) -> bool {
    loop {
        if shutdown.load(Ordering::Acquire) {
            return false;
        }
        match events.send_timeout(event, Duration::from_millis(25)) {
            Ok(()) => return true,
            Err(crossbeam_channel::SendTimeoutError::Timeout(pending)) => event = pending,
            Err(crossbeam_channel::SendTimeoutError::Disconnected(_)) => return false,
        }
    }
}
#[cfg(test)]
#[path = "worker_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "backpressure_tests.rs"]
mod backpressure_tests;
