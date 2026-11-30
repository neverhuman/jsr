use ultra_gp::TokenTable;

use super::{
    acoustic_word_scores, align_beam_word_posteriors, compute_word_confidences,
    dequantize_prob_u16, quantize_prob_u16,
};

fn sample_table() -> TokenTable {
    TokenTable::from_str_checked(
        "<blk> 0\n\u{2581}hello 1\n\u{2581}wor 2\nld 3\n\u{2581}there 4\n\u{2581}their 5\n",
        6,
    )
    .expect("sample token table")
}

#[test]
fn u16_probability_quantization_roundtrips_and_clamps() {
    assert_eq!(quantize_prob_u16(0.0), 0);
    assert_eq!(quantize_prob_u16(1.0), 65_535);
    assert_eq!(quantize_prob_u16(f32::NAN), 0);
    assert_eq!(quantize_prob_u16(1.5), 65_535);
    assert!((dequantize_prob_u16(quantize_prob_u16(0.73)) - 0.73).abs() < 1e-4);
}

#[test]
fn acoustic_word_scores_aggregate_multi_bpe_pieces_honestly() {
    let table = sample_table();
    let tokens = [1u32, 2, 3]; // "hello" + "wor"+"ld"
    let probs = [
        quantize_prob_u16(0.96),
        quantize_prob_u16(0.90),
        quantize_prob_u16(0.30),
    ];
    let scores = acoustic_word_scores(&tokens, &probs, &table);
    assert_eq!(scores.len(), 2);
    assert_eq!(scores[0].0, "hello");
    assert_eq!(scores[1].0, "world");
    assert!(scores[0].1 > 0.94);
    assert!(
        scores[1].1 < 0.50,
        "weak syllable must pull down word heat: {:?}",
        scores[1]
    );
}

#[test]
fn beam_posterior_penalizes_contested_words_and_preserves_unanimous_words() {
    let table = sample_table();
    let winner = [1u32, 4]; // "hello there"
    let winner_probs = [quantize_prob_u16(0.95), quantize_prob_u16(0.95)];
    let hyps = vec![
        (vec![1u32, 4], -1.0_f32), // "hello there" (p = 0.5)
        (vec![1u32, 5], -1.0_f32), // "hello their" (p = 0.5)
    ];
    let confs = compute_word_confidences(&table, &winner, &winner_probs, Some(&hyps));
    assert_eq!(confs.len(), 2);
    assert_eq!(confs[0].word, "hello");
    assert!((confs[0].beam_posterior - 1.0).abs() < 1e-5);
    assert!(confs[0].confidence > 0.90);

    assert_eq!(confs[1].word, "there");
    assert!((confs[1].beam_posterior - 0.5).abs() < 1e-5);
    assert!(confs[1].confidence < 0.50);
}

#[test]
fn levenshtein_alignment_handles_insertions_and_deletions() {
    let winner = vec!["the".into(), "quick".into(), "fox".into()];
    let hyps = vec![
        (vec!["the".into(), "quick".into(), "fox".into()], 0.0_f32),
        (vec!["the".into(), "fox".into()], 0.0_f32),
    ];
    let post = align_beam_word_posteriors(&winner, &hyps);
    assert!((post[0] - 1.0).abs() < 1e-5);
    assert!((post[1] - 0.5).abs() < 1e-5);
    assert!((post[2] - 1.0).abs() < 1e-5);
}
