use super::*;
use crate::audio::playback::{Command, OutputDevice};

struct Fixture {
    state: Playback,
    player: ClipPlayer,
    output: Receiver<Command>,
    events: Sender<PlaybackEvent>,
    controls: Sender<Control>,
    source: Receiver<Control>,
}
impl Fixture {
    fn new(capacity: usize) -> Self {
        let (player, output, events) = ClipPlayer::fake_with_capacity(capacity);
        let (controls, source) = bounded(1);
        let mut state = Playback::default();
        state.request("synthetic-profile".into(), "synthetic-clip".into());
        state.pcm = Some(vec![71; 4800]); // The off-UI verifier's owned result.
        Self {
            state,
            player,
            output,
            events,
            controls,
            source,
        }
    }
    fn tick(&mut self, ready: bool) {
        self.state
            .tick(&mut self.player, &self.controls, ready, false)
            .unwrap();
    }
    fn park(&mut self) -> u64 {
        self.tick(true);
        let Control::Park(token) = self.source.try_recv().unwrap() else {
            panic!("park")
        };
        assert!(
            self.output.try_recv().is_err(),
            "no output before physical source/refinement ack"
        );
        assert!(self.state.parked(token));
        token
    }
    fn play(&mut self, token: u64) -> u64 {
        self.tick(false);
        assert!(
            self.output.try_recv().is_err(),
            "capture grace/input receipts must finish before arming output"
        );
        self.tick(true);
        assert!(matches!(self.output.try_recv(), Ok(Command::Arm(t)) if t == token));
        self.events
            .send(PlaybackEvent::Ready {
                token,
                device: OutputDevice {
                    id: "fake".into(),
                    label: "fake output".into(),
                },
            })
            .unwrap();
        self.tick(true);
        let Command::Play {
            token: t,
            generation,
            pcm,
            ..
        } = self.output.try_recv().unwrap()
        else {
            panic!("verified play")
        };
        assert_eq!(t, token);
        assert_eq!(&*pcm, &[71; 4800]);
        generation
    }
}

#[test]
fn playback_requires_park_grace_and_output_drain_before_explicit_fresh_resume() {
    let mut fixture = Fixture::new(4);
    let token = fixture.park();
    let play = fixture.play(token);
    fixture
        .events
        .send(PlaybackEvent::Drained {
            token,
            generation: play,
        })
        .unwrap();
    fixture.tick(true);
    assert!(
        fixture.source.try_recv().is_err(),
        "natural completion never resumes microphone"
    );
    fixture.state.resume();
    fixture.tick(true);
    assert!(matches!(fixture.source.try_recv(), Ok(Control::Resume(t)) if t == token));
    assert!(
        fixture.state.holding(),
        "input remains held until fresh source acknowledgment"
    );
    assert!(!fixture.state.resumed(token + 1));
    assert!(fixture.state.resumed(token));
    assert!(!fixture.state.holding());
}

#[test]
fn full_control_queues_retry_same_park_and_stop_without_losing_drain() {
    let mut fixture = Fixture::new(1);
    assert!(fixture.controls.try_send(Control::Pause(true)).is_ok());
    fixture.tick(true);
    assert!(fixture.output.try_recv().is_err());
    assert!(matches!(
        fixture.source.try_recv(),
        Ok(Control::Pause(true))
    ));
    let token = fixture.park();
    fixture.play(token);
    let sender = fixture.player.handle();
    assert!(sender.stop(999, 1).is_ok()); // Saturate the fake priority queue.
    fixture.state.resume();
    fixture.tick(true);
    assert!(
        fixture.state.stop_generation.is_none(),
        "failed Stop submission cannot advance the expected generation"
    );
    assert!(fixture.source.try_recv().is_err());
    assert!(matches!(
        fixture.output.try_recv(),
        Ok(Command::Stop { token: 999, .. })
    ));
    fixture.tick(true);
    let Command::Stop {
        token: t,
        generation,
    } = fixture.output.try_recv().unwrap()
    else {
        panic!("accepted stop")
    };
    assert_eq!(t, token);
    fixture.state.resume();
    fixture.tick(true);
    assert!(
        fixture.output.try_recv().is_err(),
        "repeated resume must not issue a newer stop generation"
    );
    fixture
        .events
        .send(PlaybackEvent::Drained {
            token,
            generation: generation + 1,
        })
        .unwrap();
    fixture.tick(true);
    assert!(
        fixture.source.try_recv().is_err(),
        "wrong drain generation cannot resume capture"
    );
    fixture
        .events
        .send(PlaybackEvent::Drained { token, generation })
        .unwrap();
    fixture.tick(true);
    fixture.tick(true);
    assert!(matches!(fixture.source.try_recv(), Ok(Control::Resume(t)) if t == token));
}

#[test]
fn closing_drawer_stops_output_and_leaves_input_parked() {
    let mut fixture = Fixture::new(4);
    let token = fixture.park();
    fixture.play(token);
    fixture.state.stop();
    fixture.tick(true);
    let Command::Stop { generation, .. } = fixture.output.try_recv().unwrap() else {
        panic!("stop")
    };
    fixture
        .events
        .send(PlaybackEvent::Drained { token, generation })
        .unwrap();
    fixture.tick(true);
    fixture.tick(true);
    assert!(fixture.state.holding());
    assert!(fixture.source.try_recv().is_err());
}
