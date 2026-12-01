//! Bounded fake-output witnesses; no device, microphone or personal PCM access.
use super::*;
use std::sync::atomic::AtomicUsize;
use std::thread::JoinHandle;

#[derive(Default)]
struct Counts {
    selects: AtomicUsize,
    starts: AtomicUsize,
    stops: AtomicUsize,
    active_stops: AtomicUsize,
}

struct RecordedBackend {
    counts: Arc<Counts>,
    active: bool,
    selected: Option<Sender<()>>,
    release: Option<Receiver<()>>,
}

impl Backend for RecordedBackend {
    fn select(&mut self, _: bool) -> Result<OutputDevice, String> {
        self.counts.selects.fetch_add(1, Ordering::AcqRel);
        if let Some(selected) = self.selected.take() {
            selected.try_send(()).expect("select witness available");
        }
        if let Some(release) = self.release.take() {
            release
                .recv_timeout(Duration::from_secs(2))
                .map_err(|_| "synthetic selection gate timed out".to_owned())?;
        }
        Ok(OutputDevice {
            id: "bounded-fixture".into(),
            label: "Synthetic output".into(),
        })
    }

    fn start(&mut self, _: Arc<[i16]>) -> Result<(), String> {
        self.counts.starts.fetch_add(1, Ordering::AcqRel);
        self.active = true;
        Ok(())
    }

    fn finished(&self) -> Result<bool, String> {
        Ok(false)
    }

    fn stop(&mut self) -> Duration {
        self.counts.stops.fetch_add(1, Ordering::AcqRel);
        if self.active {
            self.counts.active_stops.fetch_add(1, Ordering::AcqRel);
            self.active = false;
        }
        Duration::ZERO
    }
}

fn spawn_worker(
    commands: Receiver<Command>,
    priority: Receiver<Command>,
    events: Sender<PlaybackEvent>,
    shutdown: Arc<AtomicBool>,
    mut backend: RecordedBackend,
) -> (Receiver<()>, JoinHandle<()>) {
    let (done, completed) = bounded(1);
    let thread = std::thread::spawn(move || {
        run_backend(commands, priority, events, shutdown, &mut backend);
        done.try_send(()).expect("completion witness available");
    });
    (completed, thread)
}

fn assert_exited(completed: Receiver<()>, thread: JoinHandle<()>) {
    completed
        .recv_timeout(Duration::from_secs(2))
        .expect("bounded worker must exit without waiting for UI acknowledgment");
    thread.join().expect("fake output worker did not panic");
}

fn play(token: u64, generation: u64) -> Command {
    Command::Play {
        token,
        generation,
        utt_id: "synthetic-clip".into(),
        pcm: vec![0; 320].into(),
    }
}

#[test]
fn dropping_player_cancels_full_event_and_command_queues_without_ui_wait() {
    let (commands, receive) = bounded(1);
    let (controls, priority) = bounded(1);
    let (events, replies) = bounded(1);
    // Keep this receiver alive across Drop: only cancellation can release the
    // worker's blocked Ready send, rather than receiver disconnection.
    let retained_replies = replies.clone();
    events
        .try_send(PlaybackEvent::Drained {
            token: 99,
            generation: 0,
        })
        .unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let mut player = ClipPlayer {
        handle: PlaybackHandle {
            commands: commands.clone(),
            controls: controls.clone(),
            shutdown: Arc::clone(&shutdown),
        },
        events: replies,
        token: 0,
        generation: 0,
        playing: None,
        device: None,
    };
    let counts = Arc::new(Counts::default());
    let (selected, observed) = bounded(1);
    let (completed, thread) = spawn_worker(
        receive,
        priority,
        events,
        Arc::clone(&shutdown),
        RecordedBackend {
            counts: Arc::clone(&counts),
            active: false,
            selected: Some(selected),
            release: None,
        },
    );
    player.arm(7).unwrap();
    observed.recv_timeout(Duration::from_secs(1)).unwrap();
    commands.try_send(play(7, 1)).unwrap();
    controls
        .try_send(Command::Stop {
            token: 7,
            generation: 2,
        })
        .unwrap();
    assert!(commands.is_full() && controls.is_full());
    assert_eq!(retained_replies.len(), 1);
    assert!(completed.recv_timeout(Duration::from_millis(60)).is_err());
    let (dropped, drop_finished) = bounded(1);
    let ui = std::thread::spawn(move || {
        drop(player);
        dropped.try_send(()).unwrap();
    });
    drop_finished
        .recv_timeout(Duration::from_secs(1))
        .expect("UI Drop must not wait for capacity in any queue");
    ui.join().unwrap();
    assert!(shutdown.load(Ordering::Acquire));
    assert_exited(completed, thread);
    assert_eq!(counts.starts.load(Ordering::Acquire), 0);
    assert!(counts.stops.load(Ordering::Acquire) >= 2);
    assert_eq!(retained_replies.len(), 1, "no acknowledgment was consumed");
}

#[test]
fn disconnected_event_receiver_stops_backend_and_exits_before_playback() {
    let (commands, receive) = bounded(1);
    let (controls, priority) = bounded(1);
    let (events, replies) = bounded(1);
    drop(replies);
    commands.try_send(play(8, 1)).unwrap();
    controls.try_send(Command::Arm(8)).unwrap();
    let counts = Arc::new(Counts::default());
    let (completed, thread) = spawn_worker(
        receive,
        priority,
        events,
        Arc::new(AtomicBool::new(false)),
        RecordedBackend {
            counts: Arc::clone(&counts),
            active: false,
            selected: None,
            release: None,
        },
    );
    assert_exited(completed, thread);
    assert_eq!(counts.selects.load(Ordering::Acquire), 1);
    assert_eq!(counts.starts.load(Ordering::Acquire), 0);
    assert!(counts.stops.load(Ordering::Acquire) >= 2);
}

#[test]
fn either_disconnected_command_queue_stops_active_output() {
    for disconnect_priority in [false, true] {
        let (commands, receive) = bounded(1);
        let (controls, priority) = bounded(1);
        let (events, replies) = bounded(4);
        let counts = Arc::new(Counts::default());
        let (completed, thread) = spawn_worker(
            receive,
            priority,
            events,
            Arc::new(AtomicBool::new(false)),
            RecordedBackend {
                counts: Arc::clone(&counts),
                active: false,
                selected: None,
                release: None,
            },
        );
        controls.try_send(Command::Arm(9)).unwrap();
        assert!(matches!(
            replies.recv_timeout(Duration::from_secs(1)).unwrap(),
            PlaybackEvent::Ready { token: 9, .. }
        ));
        commands.try_send(play(9, 1)).unwrap();
        loop {
            if matches!(
                replies.recv_timeout(Duration::from_secs(2)).unwrap(),
                PlaybackEvent::Started { token: 9, .. }
            ) {
                break;
            }
        }
        if disconnect_priority {
            drop(controls);
        } else {
            drop(commands);
        }
        assert_exited(completed, thread);
        assert_eq!(counts.starts.load(Ordering::Acquire), 1);
        assert_eq!(counts.active_stops.load(Ordering::Acquire), 1);
    }
}

#[test]
fn priority_stop_invalidates_a_full_queue_of_older_plays_before_any_start() {
    let (commands, receive) = bounded(2);
    let (controls, priority) = bounded(1);
    let (events, replies) = bounded(4);
    let (selected, observed) = bounded(1);
    let (release, gated) = bounded(1);
    let counts = Arc::new(Counts::default());
    commands.try_send(play(10, 1)).unwrap();
    commands.try_send(play(10, 1)).unwrap();
    assert!(commands.is_full());
    controls.try_send(Command::Arm(10)).unwrap();
    let (completed, thread) = spawn_worker(
        receive,
        priority,
        events,
        Arc::new(AtomicBool::new(false)),
        RecordedBackend {
            counts: Arc::clone(&counts),
            active: false,
            selected: Some(selected),
            release: Some(gated),
        },
    );
    observed.recv_timeout(Duration::from_secs(1)).unwrap();
    controls
        .try_send(Command::Stop {
            token: 10,
            generation: 2,
        })
        .unwrap();
    release.try_send(()).unwrap();
    assert!(matches!(
        replies.recv_timeout(Duration::from_secs(1)).unwrap(),
        PlaybackEvent::Ready { token: 10, .. }
    ));
    assert!(matches!(
        replies.recv_timeout(Duration::from_secs(2)).unwrap(),
        PlaybackEvent::Drained {
            token: 10,
            generation: 2
        }
    ));
    assert_eq!(counts.starts.load(Ordering::Acquire), 0);
    controls.try_send(Command::Shutdown).unwrap();
    assert_exited(completed, thread);
}
