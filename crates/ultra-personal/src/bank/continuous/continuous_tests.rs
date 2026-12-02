use super::*;
use std::collections::{BTreeMap, BTreeSet};

#[test]
fn batches_are_deterministic_and_restart_after_the_last_emitted_ordinal() {
    let mut first = ContinuousPrompts::new(0);
    let prefix = first.next_batch(37);
    assert_eq!(prefix, ContinuousPrompts::new(0).next_batch(37));
    let last = ordinal_from_id(&prefix.last().expect("nonempty").id).expect("ordinal");
    let mut restarted = ContinuousPrompts::new(last + 1);
    assert_eq!(first.next_batch(113), restarted.next_batch(113));
    let all = ContinuousPrompts::new(0).next_batch(150);
    assert_eq!(prefix, all[..37]);
}

#[test]
fn first_ten_thousand_are_unique_read_verbatim_training_sentences() {
    let mut generator = ContinuousPrompts::new(0);
    let mut ids = BTreeSet::new();
    let mut texts = BTreeSet::new();
    let mut families = BTreeMap::new();
    for item in generator.next_batch(10_000) {
        assert_eq!(item.display_text, item.spoken_text);
        assert!(
            (5..=14).contains(&item.word_count()),
            "{}",
            item.spoken_text
        );
        assert!(!item.spoken_text.chars().any(|c| c.is_ascii_digit()));
        assert!(
            item.spoken_text
                .chars()
                .all(|c| c.is_ascii_alphabetic() || " ',.?".contains(c)),
            "{}",
            item.spoken_text
        );
        assert!(item.spoken_text.ends_with(['.', '?']));
        assert_eq!(item.split, DataSplit::Train);
        assert_eq!(assign_split(&item.family_id), DataSplit::Train);
        let ordinal = ordinal_from_id(&item.id).expect("canonical content-bound ID");
        assert_eq!(item.source, format!("generated_reading_v1:{ordinal}"));
        let frame = (ordinal % 16) as usize;
        if let Some(known) = families.insert(frame, item.family_id.clone()) {
            assert_eq!(known, item.family_id);
        }
        assert!(ids.insert(item.id));
        assert!(texts.insert(normalise_text(&item.spoken_text)));
    }
    assert_eq!(ids.len(), 10_000);
    assert_eq!(texts.len(), 10_000);
    assert_eq!(families.len(), 10);
    assert!(!generator.is_exhausted());
}

#[test]
fn family_assignment_is_structural_and_held_out_frames_are_not_rerolled() {
    let generator = ContinuousPrompts::new(0);
    assert_eq!(generator.admitted.iter().filter(|&&yes| yes).count(), 10);
    let first_cycle = ContinuousPrompts::new(0).next_batch(10);
    assert_eq!(
        first_cycle
            .iter()
            .map(|p| ordinal_from_id(&p.id).unwrap())
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 5, 7, 8, 9, 13, 15]
    );
    for frame in 0..16 {
        let family = frames::FAMILIES[frame];
        for round in [0, 1, 41] {
            let ordinal = round * 16 + frame as u64;
            assert_eq!(
                frames::sentence_at(ordinal).expect("raw sentence").1,
                family
            );
            assert_eq!(prompt_at(ordinal).is_some(), training_family(family));
        }
    }
}

#[test]
fn batches_are_bounded_zero_is_a_noop_and_padded_tail_jumps_to_exhaustion() {
    let mut generator = ContinuousPrompts::new(0);
    assert!(generator.next_batch(0).is_empty());
    assert_eq!(generator.next_ordinal, 0);
    for limit in [1, 3, 17, 64] {
        assert_eq!(generator.next_batch(limit).len(), limit);
    }
    let last = (frames::COUNTS[3] - 1) * 16 + 3;
    let mut tail = ContinuousPrompts::new(last);
    assert_eq!(tail.next_live_ordinal(), Some(last));
    assert_eq!(tail.next_batch(64).len(), 1);
    assert!(tail.is_exhausted());
    assert!(tail.next_batch(1).is_empty());
    assert!(ContinuousPrompts::new(last + 1).is_exhausted());
    assert!(ContinuousPrompts::new(GENERATOR_CAPACITY).is_exhausted());
    assert!(ContinuousPrompts::new(u64::MAX).is_exhausted());
    let mut no_admitted_frames = ContinuousPrompts::new(0);
    no_admitted_frames.admitted.fill(false);
    assert!(no_admitted_frames.is_exhausted());
    assert!(no_admitted_frames.next_batch(64).is_empty());
}

#[test]
fn id_parser_rejects_unrelated_truncated_tampered_and_out_of_range_ids() {
    let item = ContinuousPrompts::new(0).next_batch(1).pop().unwrap();
    assert_eq!(ordinal_from_id(&item.id), Some(0));
    for invalid in [
        "p_example",
        "p_c2_0000000000000000_000000000000",
        "p_c1_0000000000000000_000000000000",
        "p_c1_ffffffffffffffff_000000000000",
        "p_c1_0000000000000000_abc",
        "p_c1_0000000000000000_000000000000_extra",
    ] {
        assert_eq!(ordinal_from_id(invalid), None);
    }
    assert_eq!(ordinal_from_id(&item.id.to_ascii_uppercase()), None);
    // Frame four belongs to a held-out family even though it has a raw sentence.
    let (text, _) = frames::sentence_at(4).unwrap();
    let hash = sha256_hex(normalise_text(&text).as_bytes());
    assert_eq!(
        ordinal_from_id(&format!("p_c1_{:016x}_{}", 4, &hash[..12])),
        None
    );
}

#[test]
fn mixed_radix_permutations_cover_each_frozen_frame_without_replacement() {
    fn gcd(mut a: u64, mut b: u64) -> u64 {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    }
    assert!(frames::COUNTS.iter().sum::<u64>() > 1_000_000);
    assert_eq!(
        GENERATOR_CAPACITY,
        16 * frames::COUNTS.iter().max().unwrap()
    );
    for count in frames::COUNTS {
        assert_eq!(gcd(104_729, count), 1);
        let values: BTreeSet<_> = (0..count)
            .map(|i| (i * 104_729 + 123_457) % count)
            .collect();
        assert_eq!(values.len() as u64, count);
    }
}

#[test]
fn punctuation_and_after_event_pronouns_follow_the_sentence_structure() {
    assert!(!frames::sentence_at(0).unwrap().0.contains("  "));
    for round in 0..256 {
        let (request, _) = frames::sentence_at(round * 16).unwrap();
        if request.starts_with("Don't forget") {
            assert!(request.ends_with('.'));
        }
        let (after, _) = frames::sentence_at(round * 16 + 15).unwrap();
        assert!(!after.contains(", We"));
        assert!(!after.contains(", Our"));
    }
}
