use std::path::PathBuf;

use ultra_engine::model::{Arch, Linear};
use ultra_frontend::{GlobalCmvn, TrainerMelConfig};
use ultra_gp::TokenTable;

use super::*;
use crate::api::{OutputPolicy, PollResult, TerminalOutcome};

fn tiny_commit_stream() -> NativeEngineAsrStream {
    let (vocab, pred_emb, joiner) = (4, 4, 8);
    let arch = Arch {
        n_mels: 80,
        d: 4,
        n_blocks: 0,
        lower: 0,
        mid: 0,
        fin: 0,
        heads: 1,
        dh: 4,
        ffn: 16,
        kernel: 3,
        stem_ch: 4,
        f1: 39,
        f2: 19,
        chunk: 4,
        left: 16,
        post_block_norm: false,
        vocab,
        pred_emb,
        joiner,
        blank: 0,
        max_symbols: 1,
        ctx_init: vec![0, 0],
        log_floor: 1e-6,
        checkpoint_sha256: String::new(),
        weights_sha256: String::new(),
        qat_stem_int8: false,
    };
    let tokens = Arc::new(
        TokenTable::from_str_checked(
            "<blk> 0\n\u{2581}hello 1\n\u{2581}world 2\n\u{2581}halo 3\n",
            vocab,
        )
        .expect("tokens"),
    );
    let cmvn = GlobalCmvn::new(&[0.0; 80], &[1.0; 80]).expect("cmvn");
    let mel_cfg = Arc::new(
        TrainerMelConfig::from_fbank_le_bytes(&vec![0u8; 257 * 80 * 4], 1e-6, cmvn)
            .expect("mel_cfg"),
    );
    let dummy = Linear::from_fp32(&[0.0], 1, 1, None);
    let model = Arc::new(Model {
        arch,
        root: PathBuf::new(),
        c1_w: Vec::new(),
        c1_b: Vec::new(),
        c2: dummy.clone(),
        stem_out: dummy.clone(),
        blocks: Vec::new(),
        final_norm: None,
        pair: None,
        restore: None,
        enc_proj: dummy,
        emb: vec![0.0f32; vocab * pred_emb],
        pred_proj: Linear::from_fp32(
            &vec![0.0f32; joiner * 2 * pred_emb],
            joiner,
            2 * pred_emb,
            Some(&vec![0.0f32; joiner]),
        ),
        pred_cache: None,
        joiner_out: Linear::from_fp32(
            &vec![0.0f32; vocab * joiner],
            vocab,
            joiner,
            Some(&vec![0.0f32; vocab]),
        ),
        blank_cert_f32: None,
        blank_cert_i8: None,
        rope_inv: Vec::new(),
        mel_cfg,
        tokens,
        ctc_head: None,
        phone_head: None,
        assets: Default::default(),
        int8_prepared: None,
    });
    let engine = Engine::new(model, Isa::Scalar, Precision::F32).expect("tiny engine");
    let backend = Arc::new(NativeEngineBackend {
        engine,
        arch_sha256: String::new(),
        int8_source: "n/a",
    });
    let cfg = StreamConfig {
        stream_id: "prefix-divergence".into(),
        policy: OutputPolicy::Commit,
        ..StreamConfig::default()
    };
    let raw = backend.engine.create_stream();
    NativeEngineAsrStream {
        backend,
        raw,
        ws: Workspace::default(),
        clock: StreamClock::custom(|| 1),
        emitter: Emitter::new(&cfg.stream_id, "tiny"),
        cfg,
        accepted_samples: 0,
        processed_samples: 0,
        wakeups: 0,
        events_emitted: 0,
        last_tokens: Vec::new(),
        last_hyp: String::new(),
        finished: false,
        cancelled: false,
        failed: None,
        events: VecDeque::new(),
    }
}

#[test]
fn commit_policy_fails_loudly_on_prefix_divergence_and_finish() {
    let mut s = tiny_commit_stream();
    let _ev = s.emitter.commit(1, "hello world", 6, 320).expect("commit");
    assert_eq!(s.emitter.immutable(), "hello ");
    assert_eq!(s.hypothesis_suffix("hello world").expect("suffix"), "world");

    let err = s
        .hypothesis_suffix("halo world")
        .expect_err("committed prefix revision must error");
    assert!(matches!(err, StreamError::Runtime(_)));
    assert!(s.failed.is_some());
    assert!(matches!(
        s.poll_event().expect("poll terminal"),
        PollResult::Ended(TerminalOutcome::Failed(_))
    ));

    // Finalize path must also return a terminal error rather than an empty final suffix.
    let mut s2 = tiny_commit_stream();
    let _ev = s2.emitter.commit(1, "hello world", 6, 320).expect("commit");
    s2.raw.dec.tokens = vec![3, 2]; // decodes to "halo world"
    let err = s2
        .finish_input()
        .expect_err("finish_input must error on committed prefix divergence");
    assert!(matches!(err, StreamError::Runtime(_)));
    assert!(s2.failed.is_some());
    assert!(matches!(
        s2.poll_event().expect("poll terminal"),
        PollResult::Ended(TerminalOutcome::Failed(_))
    ));
}

#[test]
fn beam_commit_emits_when_shared_prefix_grows_with_unchanged_best_tokens() {
    let mut s = tiny_commit_stream();
    let mut beam = ultra_engine::beam::BeamState::new(&s.backend.engine.model);
    let mut alt = beam.hyps[0].clone();
    beam.hyps[0].tokens = vec![1, 2]; // "hello world"
    alt.tokens = vec![3, 2]; // "halo world"
    beam.hyps.push(alt);
    s.raw.dec.beam = Some(beam);
    s.raw.dec.tokens = vec![1, 2];
    s.accepted_samples = 2_560;
    s.processed_samples = 2_560;

    // Chunk 1: beams disagree -> Preview("hello world"), nothing committed yet.
    s.publish_decoded_step().expect("preview step");
    match s.poll_event().expect("poll preview") {
        PollResult::Event(ev) => {
            assert!(matches!(ev.body, ultra_core::events::Body::Preview(_)))
        }
        other => panic!("expected Preview, got {other:?}"),
    }
    assert_eq!(s.emitter.immutable(), "");

    // Chunk 2: competing beam pruned; best tokens are UNCHANGED ([1, 2]),
    // but shared beam prefix grew to "hello world" -> must emit Commit("hello ")!
    s.raw.dec.beam.as_mut().expect("beam").hyps.truncate(1);
    s.accepted_samples = 5_120;
    s.processed_samples = 5_120;
    s.publish_decoded_step().expect("commit step");
    match s.poll_event().expect("poll commit") {
        PollResult::Event(ev) => match ev.body {
            ultra_core::events::Body::Commit(u) => {
                assert_eq!(u.snapshot_utf8, "hello world");
                assert_eq!(&u.snapshot_utf8[..u.immutable_after_utf8_bytes], "hello");
            }
            other => panic!("expected Commit, got {other:?}"),
        },
        other => panic!("expected Commit event, got {other:?}"),
    }
    assert_eq!(s.emitter.immutable(), "hello");
}

#[test]
fn live_commit_rejects_ctc_weight_when_ctc_head_missing() {
    let s = tiny_commit_stream();
    assert!(s.backend.engine.model.ctc_head.is_none());
    let mut live_cfg = crate::native_commit::LiveCommitConfig::default();
    live_cfg.commit.ctc_weight = 0.2;
    let err = s
        .backend
        .create_live_commit_stream_with_clock(
            &StreamConfig::default(),
            &live_cfg,
            StreamClock::custom(|| 1),
        )
        .err()
        .expect("ctc_weight > 0 without ctc_head must fail loudly");
    assert!(matches!(err, StreamError::Protocol(_)));
}
