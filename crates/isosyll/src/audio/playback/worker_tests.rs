use super::*;
struct Fake(Arc<std::sync::atomic::AtomicUsize>);
struct DelayedDac {
    active: bool,
    reached: Arc<std::sync::atomic::AtomicBool>,
    stopped: Arc<std::sync::atomic::AtomicUsize>,
    early: Arc<std::sync::atomic::AtomicBool>,
}
impl Backend for DelayedDac {
    fn select(&mut self, _: bool) -> Result<OutputDevice, String> {
        Ok(OutputDevice {
            id: "delayed".into(),
            label: "Delayed DAC fixture".into(),
        })
    }
    fn start(&mut self, _: Arc<[i16]>) -> Result<(), String> {
        self.active = true;
        Ok(())
    }
    fn finished(&self) -> Result<bool, String> {
        Ok(self.reached.load(std::sync::atomic::Ordering::Acquire))
    }
    fn stop(&mut self) -> Duration {
        if self.active {
            self.stopped
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            self.early.store(
                !self.reached.load(std::sync::atomic::Ordering::Acquire),
                std::sync::atomic::Ordering::Release,
            );
            self.active = false;
        }
        Duration::ZERO
    }
}
#[test]
fn natural_completion_keeps_output_alive_until_dac_then_waits_tail_guard() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let (send, receive) = bounded(32);
    let (events, replies) = bounded(32);
    let reached = Arc::new(AtomicBool::new(false));
    let stopped = Arc::new(AtomicUsize::new(0));
    let early = Arc::new(AtomicBool::new(false));
    let mut backend = DelayedDac {
        active: false,
        reached: Arc::clone(&reached),
        stopped: Arc::clone(&stopped),
        early: Arc::clone(&early),
    };
    let thread = std::thread::spawn(move || {
        run_backend(
            receive.clone(),
            receive,
            events,
            Arc::new(AtomicBool::new(false)),
            &mut backend,
        )
    });
    send.send(Command::Arm(5)).unwrap();
    assert!(matches!(
        replies.recv().unwrap(),
        PlaybackEvent::Ready { .. }
    ));
    send.send(Command::Play {
        token: 5,
        generation: 1,
        utt_id: "queued".into(),
        pcm: vec![1; 320].into(),
    })
    .unwrap();
    while !matches!(
        replies.recv_timeout(Duration::from_secs(2)).unwrap(),
        PlaybackEvent::Started { .. }
    ) {}
    assert!(replies.recv_timeout(Duration::from_millis(60)).is_err());
    assert_eq!(
        stopped.load(Ordering::Acquire),
        0,
        "queued output is still playing"
    );
    let dac = Instant::now();
    reached.store(true, Ordering::Release);
    assert!(replies.recv_timeout(Duration::from_millis(100)).is_err());
    assert!(matches!(
        replies.recv_timeout(Duration::from_secs(2)).unwrap(),
        PlaybackEvent::Drained {
            token: 5,
            generation: 1
        }
    ));
    assert!(dac.elapsed() >= TAIL_GUARD);
    assert_eq!(stopped.load(Ordering::Acquire), 1);
    assert!(!early.load(Ordering::Acquire));
    send.send(Command::Shutdown).unwrap();
    thread.join().unwrap();
}
#[test]
fn explicit_stop_cuts_delayed_output_then_acknowledges_its_tail() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let (send, receive) = bounded(32);
    let (events, replies) = bounded(32);
    let stopped = Arc::new(AtomicUsize::new(0));
    let early = Arc::new(AtomicBool::new(false));
    let mut backend = DelayedDac {
        active: false,
        reached: Arc::new(AtomicBool::new(false)),
        stopped: Arc::clone(&stopped),
        early: Arc::clone(&early),
    };
    let thread = std::thread::spawn(move || {
        run_backend(
            receive.clone(),
            receive,
            events,
            Arc::new(AtomicBool::new(false)),
            &mut backend,
        )
    });
    send.send(Command::Arm(7)).unwrap();
    replies.recv().unwrap();
    send.send(Command::Play {
        token: 7,
        generation: 1,
        utt_id: "cut".into(),
        pcm: vec![1; 320].into(),
    })
    .unwrap();
    while !matches!(
        replies.recv_timeout(Duration::from_secs(2)).unwrap(),
        PlaybackEvent::Started { .. }
    ) {}
    let stop = Instant::now();
    send.send(Command::Stop {
        token: 7,
        generation: 2,
    })
    .unwrap();
    assert!(replies.recv_timeout(Duration::from_millis(100)).is_err());
    assert_eq!(stopped.load(Ordering::Acquire), 1);
    assert!(
        early.load(Ordering::Acquire),
        "explicit stop does not wait for natural completion"
    );
    assert!(matches!(
        replies.recv_timeout(Duration::from_secs(2)).unwrap(),
        PlaybackEvent::Drained {
            token: 7,
            generation: 2
        }
    ));
    assert!(stop.elapsed() >= TAIL_GUARD);
    send.send(Command::Shutdown).unwrap();
    thread.join().unwrap();
}
impl Backend for Fake {
    fn select(&mut self, _: bool) -> Result<OutputDevice, String> {
        Ok(OutputDevice {
            id: "fixture".into(),
            label: "fixture".into(),
        })
    }
    fn start(&mut self, _: Arc<[i16]>) -> Result<(), String> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
    fn finished(&self) -> Result<bool, String> {
        Ok(false)
    }
    fn stop(&mut self) -> Duration {
        Duration::ZERO
    }
}
#[test]
fn no_sound_without_park_authorization_and_stop_ack_follows_tail_guard() {
    let (send, receive) = bounded(32);
    let (events, replies) = bounded(32);
    let starts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let count = Arc::clone(&starts);
    let thread = std::thread::spawn(move || {
        run_backend(
            receive.clone(),
            receive,
            events,
            Arc::new(AtomicBool::new(false)),
            &mut Fake(count),
        )
    });
    send.send(Command::Play {
        token: 1,
        generation: 1,
        utt_id: "first".into(),
        pcm: vec![1; 320].into(),
    })
    .unwrap();
    assert!(replies.recv_timeout(Duration::from_millis(30)).is_err());
    assert_eq!(starts.load(std::sync::atomic::Ordering::SeqCst), 0);
    send.send(Command::Arm(1)).unwrap();
    replies.recv().unwrap();
    let now = Instant::now();
    send.send(Command::Stop {
        token: 1,
        generation: 2,
    })
    .unwrap();
    send.send(Command::Play {
        token: 1,
        generation: 1,
        utt_id: "stale".into(),
        pcm: vec![1; 320].into(),
    })
    .unwrap();
    assert!(replies.recv_timeout(Duration::from_millis(100)).is_err());
    assert!(matches!(
        replies.recv_timeout(Duration::from_secs(1)).unwrap(),
        PlaybackEvent::Drained { generation: 2, .. }
    ));
    assert!(now.elapsed() >= TAIL_GUARD);
    assert_eq!(starts.load(std::sync::atomic::Ordering::SeqCst), 0);
    send.send(Command::Shutdown).unwrap();
    thread.join().unwrap();
}
