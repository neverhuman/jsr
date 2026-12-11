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
        bias_node: 0,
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

#[test]
fn score_nonblank_lm_with_context_bias_matches_brute_force() {
    use crate::lm::{ContextBiasTrie, LmConfig, NgramLm};

    let arpa = "\
\\data\\
ngram 1=8
ngram 2=4

\\1-grams:
-1.5\t<unk>
-0.2\t<s>\t-0.1
-0.7\t1\t-0.2
-0.9\t2\t-0.2
-1.1\t3\t-0.2
-0.8\t4\t-0.2
-1.2\t5\t-0.2
-1.4\t6\t-0.2

\\2-grams:
-0.4\t<s> 1
-0.5\t1 2
-0.3\t2 3
-0.6\t4 5

\\end\\
";
    let lm = NgramLm::from_arpa_str(arpa, Some(arpa), 8, false).expect("lm");
    let cfg = LmConfig {
        lm_weight: 0.7,
        lodr_weight: 0.5,
        blank_penalty: 0.2,
    };
    let bias = ContextBiasTrie::from_token_sequences(8, &[(vec![2, 3, 4], 2.4), (vec![5, 6], 1.8)])
        .expect("bias");
    let ctx = lm.ctx_state(&[1]);
    let row = [0.5f32, -0.3, -0.9, -1.8, -0.4, -1.5, -2.1, -0.7];
    let (lse, max_nb) = logsumexp_and_max_nb(Isa::Scalar, &row, 0).expect("lse");
    let base = -1.25f32;
    let beam = 3usize;

    // Test both root node (0) and active prefix node ([2] -> node after tok 2).
    let active_node = bias.step(0, 2).0;
    for &bnode in &[0u32, active_node] {
        for seed_full in [false, true] {
            let mut fast_cands = Vec::new();
            let mut ref_cands = Vec::new();
            if seed_full {
                for i in 0..beam {
                    let c = Cand {
                        score: base - 2.0 - 0.1 * i as f32,
                        h: i,
                        k: 0,
                    };
                    push_cand(&mut fast_cands, beam, c);
                    push_cand(&mut ref_cands, beam, c);
                }
            }
            let mut shortlist = Vec::new();
            let mut ub_buf = Vec::new();
            score_nonblank_lm(
                0,
                &row,
                lse,
                max_nb,
                base,
                0,
                beam,
                &lm,
                cfg,
                &ctx,
                Some(&bias),
                bnode,
                &mut fast_cands,
                &mut shortlist,
                &mut ub_buf,
            );
            for (k, &x) in row.iter().enumerate() {
                if k == 0 {
                    continue;
                }
                let ub = base + (x - lse) - cfg.lodr_weight * lm.lodr_logp(&ctx, k);
                let score = ub + cfg.lm_weight * lm.lm_logp(&ctx, k) + bias.step(bnode, k).1;
                push_cand(&mut ref_cands, beam, Cand { score, h: 0, k });
            }
            assert_eq!(fast_cands.len(), ref_cands.len());
            for (a, b) in fast_cands.iter().zip(&ref_cands) {
                assert_eq!((a.h, a.k), (b.h, b.k));
                assert!(
                    (a.score - b.score).abs() < 1e-6,
                    "bnode={bnode} seed={seed_full}: {} != {}",
                    a.score,
                    b.score
                );
            }
        }
    }

    // Blank margin gate must account for positive bias_ub and refuse to collapse when margin shrinks.
    let margin_row = [4.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let (_, nb_m) = logsumexp_and_max_nb(Isa::Scalar, &margin_row, 0).expect("lse");
    assert!(is_confident_blank_margin(
        &margin_row,
        nb_m,
        0,
        0.0,
        3.5,
        None,
        None,
        None,
        0
    ));
    // With bias max_delta >= 0.8 at root, effective gap <= 4.0 - 0.8 = 3.2 <= 3.5 -> cannot collapse!
    assert!(!is_confident_blank_margin(
        &margin_row,
        nb_m,
        0,
        0.0,
        3.5,
        None,
        None,
        Some(&bias),
        0
    ));
}
