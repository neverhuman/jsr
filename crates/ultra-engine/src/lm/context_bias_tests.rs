use super::*;

fn eval_seq(trie: &ContextBiasTrie, seq: &[usize]) -> f32 {
    let mut node = 0u32;
    let mut total = 0.0f32;
    for &tok in seq {
        let (next, delta) = trie.step(node, tok);
        node = next;
        total += delta;
    }
    total
}

#[test]
fn potential_difference_telescopes_and_rolls_back_exactly() {
    let trie =
        ContextBiasTrie::from_token_sequences(32, &[(vec![5, 6, 7], 1.5), (vec![10, 11], 2.0)])
            .expect("build trie");

    // Exact phrase completions.
    assert!((eval_seq(&trie, &[5, 6, 7]) - 1.5).abs() < 1e-6);
    assert!((eval_seq(&trie, &[10, 11]) - 2.0).abs() < 1e-6);
    // Multiple phrases in one utterance.
    assert!((eval_seq(&trie, &[1, 5, 6, 7, 2, 10, 11, 3]) - 3.5).abs() < 1e-6);
    // Partial prefix followed by mismatch rolls back to exact 0.0.
    assert!(eval_seq(&trie, &[5, 6, 9]).abs() < 1e-6);
    assert!(eval_seq(&trie, &[5, 9]).abs() < 1e-6);
    assert!(eval_seq(&trie, &[10, 4]).abs() < 1e-6);
    // Immediate transition from failed prefix into another valid phrase.
    assert!((eval_seq(&trie, &[5, 6, 10, 11]) - 2.0).abs() < 1e-6);
}

#[test]
fn nested_prefix_phrases_preserve_committed_credit_on_suffix_rollback() {
    let trie =
        ContextBiasTrie::from_token_sequences(32, &[(vec![4, 5], 1.0), (vec![4, 5, 6, 7], 2.2)])
            .expect("nested trie");

    // Short phrase completes and commits 1.0; unmatched continuation keeps 1.0.
    assert!((eval_seq(&trie, &[4, 5, 9]) - 1.0).abs() < 1e-6);
    // Advancing to [4, 5, 6] adds partial credit, failing at 9 rolls back cleanly to 1.0.
    assert!((eval_seq(&trie, &[4, 5, 6, 9]) - 1.0).abs() < 1e-6);
    // Completing full phrase [4, 5, 6, 7] reaches exact 2.2.
    assert!((eval_seq(&trie, &[4, 5, 6, 7]) - 2.2).abs() < 1e-6);
}

#[test]
fn aho_corasick_overlapping_suffix_phrases_emit_both() {
    let trie =
        ContextBiasTrie::from_token_sequences(32, &[(vec![4, 5, 6], 1.2), (vec![5, 6, 7], 0.8)])
            .expect("overlap trie");

    assert!((eval_seq(&trie, &[4, 5, 6, 7]) - 2.0).abs() < 1e-6);
    assert!(eval_seq(&trie, &[4, 5, 9]).abs() < 1e-6);
}

#[test]
fn max_delta_is_exact_upper_bound_for_every_node_and_token() {
    let trie = ContextBiasTrie::from_token_sequences(
        24,
        &[
            (vec![3, 4, 5], 1.5),
            (vec![3, 4], 0.9),
            (vec![4, 5, 6, 7], 2.4),
            (vec![5, 6], 0.7),
            (vec![8], 1.1),
        ],
    )
    .expect("upper bound trie");

    for u in 0..trie.num_nodes() as u32 {
        let ub = trie.max_delta(u);
        for tok in 0..trie.vocab() {
            let (_, delta) = trie.step(u, tok);
            assert!(
                delta <= ub + 1e-6,
                "node {u} tok {tok}: delta {delta} > max_delta {ub}"
            );
        }
    }
}

#[test]
fn spm_and_greedy_phrase_encoding_map_token_table_ids_with_blk_offset() {
    // Simulates shipped tokens.txt where <blk> occupies 0 and 1, shifting real pieces.
    let tok_txt = "<blk> 0\n<blk> 1\n<sos/eos> 2\n<unk> 3\n\u{2581}RE 4\nY 5\nK 6\nJA 7\nVIK 8\n";
    let tt = TokenTable::from_str_checked(tok_txt, 9).expect("tokens");
    let spm = SpmTokenizer::from_bpe_pieces(vec![
        ("<unk>".into(), 0.0),
        ("\u{2581}R".into(), -1.0),
        ("\u{2581}RE".into(), -2.0),
        ("JA".into(), -3.0),
        ("VI".into(), -4.0),
        ("VIK".into(), -5.0),
        ("\u{2581}".into(), -10.0),
        ("R".into(), -11.0),
        ("E".into(), -12.0),
        ("Y".into(), -13.0),
        ("K".into(), -14.0),
        ("J".into(), -15.0),
        ("A".into(), -16.0),
        ("V".into(), -17.0),
        ("I".into(), -18.0),
    ])
    .expect("spm");

    let trie = ContextBiasTrie::from_phrases_with_spm(&tt, &spm, &[("Reykjavik".into(), 1.8)])
        .expect("from spm");
    assert_eq!(trie.num_phrases(), 1);
    assert!((eval_seq(&trie, &[4, 5, 6, 7, 8]) - 1.8).abs() < 1e-6);
    assert!(eval_seq(&trie, &[4, 5, 6, 2]).abs() < 1e-6);

    let pmap = build_piece_to_id(&tt);
    let greedy_ids = encode_phrase_greedy("Reykjavik", &pmap).expect("greedy");
    assert_eq!(greedy_ids, vec![4, 5, 6, 7, 8]);
}

#[test]
fn without_prefix_credit_pays_only_on_completion_and_keeps_totals() {
    let entries = [
        (vec![3, 4, 5], 1.5),
        (vec![3, 4], 0.9),
        (vec![4, 5, 6, 7], 2.4),
        (vec![5, 6], 0.7),
        (vec![8], 1.1),
    ];
    let linear = ContextBiasTrie::from_token_sequences(24, &entries).expect("linear trie");
    let flat = ContextBiasTrie::from_token_sequences(24, &entries)
        .expect("flat trie")
        .without_prefix_credit();

    // No step ever pays before a phrase completes: a proper prefix that is not itself a phrase is 0.
    let (n3, d3) = flat.step(0, 3);
    assert_eq!(d3, 0.0, "first piece of [3, 4, 5] must earn nothing");
    let (_, d4) = flat.step(n3, 4);
    assert!(
        (d4 - 0.9).abs() < 1e-6,
        "completing [3, 4] pays its own bonus only"
    );
    assert!(
        linear.step(0, 3).1 > 0.0,
        "the shipped trie does pay partial credit"
    );

    // Whole-sequence totals are identical (completed credit unchanged, failures roll back to 0).
    for seq in [
        &[3, 4, 5][..],
        &[3, 4, 9],
        &[3, 9],
        &[4, 5, 6, 7],
        &[4, 5, 6, 9],
        &[1, 8, 2, 5, 6, 9],
        &[3, 4, 5, 6, 7],
    ] {
        let (a, b) = (eval_seq(&linear, seq), eval_seq(&flat, seq));
        assert!((a - b).abs() < 1e-5, "{seq:?}: linear {a} vs flat {b}");
    }

    // A sequence that *ends* inside a phrase prefix: the shipped trie keeps the unrefunded
    // partial credit (nothing subtracts it at end of utterance); the flat trie earns nothing.
    let ends_in_prefix = [1, 8, 2, 5, 6, 3];
    assert!((eval_seq(&linear, &ends_in_prefix) - (1.1 + 0.7 + 0.5)).abs() < 1e-5);
    assert!((eval_seq(&flat, &ends_in_prefix) - (1.1 + 0.7)).abs() < 1e-5);

    // max_delta stays an exact upper bound after recomputation.
    for u in 0..flat.num_nodes() as u32 {
        let ub = flat.max_delta(u);
        for tok in 0..flat.vocab() {
            let (_, delta) = flat.step(u, tok);
            assert!(delta <= ub + 1e-6, "node {u} tok {tok}: {delta} > {ub}");
        }
    }
}
