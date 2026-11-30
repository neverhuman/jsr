use super::score::logaddexp;
use super::*;
use std::sync::Arc;

#[test]
fn predictor_uses_the_configured_initial_context_until_displaced() {
    let initial = [5, 6, 7];
    assert!(context(&[], &initial).eq([5, 6, 7]));
    assert!(context(&[8], &initial).eq([6, 7, 8]));
    assert!(context(&[8, 9, 10, 11], &initial).eq([9, 10, 11]));
}

#[test]
fn logaddexp_and_log_softmax_basics() {
    assert!((logaddexp(0.0, 0.0) - std::f32::consts::LN_2).abs() < 1e-7);
    assert_eq!(logaddexp(-1e30, 3.0), 3.0);
    let r = [1.0f32, 2.0, 3.0];
    let (lse, max_nb) = logsumexp_and_max_nb(Isa::Scalar, &r, 0).expect("finite");
    assert_eq!(max_nb, 3.0);
    let s: f32 = r.iter().map(|v| (v - lse).exp()).sum();
    assert!((s - 1.0).abs() < 1e-6);
    assert!(logsumexp_and_max_nb(Isa::Scalar, &[f32::NAN], 0).is_err());
    assert!(context(&[], &[0, 0]).eq([0, 0]));
    assert!(context(&[7], &[0, 0]).eq([0, 7]));
    assert!(context(&[5, 7, 9], &[0, 0]).eq([7, 9]));
}

#[test]
fn context_respects_ctx_start_after_reset() {
    let tokens = vec![12u32, 34, 56];
    assert!(context(&tokens[0..], &[0, 0]).eq([34, 56]));
    assert!(context(&tokens[3..], &[0, 0]).eq([0, 0]));
    let mut extended = tokens.clone();
    extended.push(78);
    assert!(context(&extended[3..], &[0, 0]).eq([0, 78]));
    extended.push(90);
    assert!(context(&extended[3..], &[0, 0]).eq([78, 90]));
}

#[test]
fn shared_prefix_stops_at_first_divergence_across_beam_hyps() {
    let mk = |tokens: Vec<u32>| Hyp {
        tokens,
        token_p_q16: Vec::new(),
        ctx_start: 0,
        score: 0.0,
        dec: Arc::new(Vec::new()),
        dec_ok: false,
        lm_ctx: None,
    };
    let single = BeamState {
        hyps: vec![mk(vec![1, 2, 3])],
        last_non_blank_step: false,
    };
    assert_eq!(single.shared_prefix(), &[1, 2, 3]);

    let partial = BeamState {
        hyps: vec![mk(vec![1, 2, 3]), mk(vec![1, 2, 4, 5])],
        last_non_blank_step: false,
    };
    assert_eq!(partial.shared_prefix(), &[1, 2]);

    let empty = BeamState {
        hyps: vec![mk(vec![1, 2, 3]), mk(vec![1, 2, 4]), mk(vec![9, 2, 3])],
        last_non_blank_step: false,
    };
    assert_eq!(empty.shared_prefix(), &[] as &[u32]);
}
