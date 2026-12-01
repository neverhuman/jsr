use std::collections::{BTreeMap, BTreeSet};

use super::numbers::{expand_inline_numbers, number_to_words, ordinal_to_words, time_to_words};
use super::{PromptCategory, PromptGenerator};
use crate::bank::{DataSplit, PromptItem, PromptScheduler, PromptTier, SamplingKind};
use crate::rate::RateBucket;
use crate::text::{normalise_words, word_six_grams};

#[test]
fn spoken_number_helpers_match_expected_english() {
    assert_eq!(number_to_words(0), "zero");
    assert_eq!(number_to_words(15), "fifteen");
    assert_eq!(number_to_words(50), "fifty");
    assert_eq!(number_to_words(265), "two hundred sixty five");
    assert_eq!(number_to_words(4_250), "four thousand two hundred fifty");
    assert_eq!(ordinal_to_words(1), "first");
    assert_eq!(ordinal_to_words(14), "fourteenth");
    assert_eq!(ordinal_to_words(23), "twenty third");
    assert_eq!(time_to_words(3, 5, "PM"), "three oh five P M");
    assert_eq!(time_to_words(9, 0, "AM"), "nine o clock A M");
    assert_eq!(
        expand_inline_numbers("Target 98.5% recall under 40 ms"),
        "Target ninety eight point five percent recall under forty ms"
    );
}

#[test]
fn generator_produces_two_thousand_unique_leak_proof_prompts() {
    let mut gen = PromptGenerator::new(0x1234_5678);
    let mut seen_ids = BTreeSet::new();
    let mut seen_grams = BTreeSet::new();
    let heat = BTreeMap::new();

    let batch = gen.generate_batch(
        2_000,
        PromptCategory::AutoMix,
        RateBucket::Normal,
        &heat,
        &mut seen_ids,
        &mut seen_grams,
    );
    assert!(
        batch.len() >= 1_500,
        "expected >= 1500 unique novel prompts, got {}",
        batch.len()
    );

    let mut local_ids = BTreeSet::new();
    let mut local_grams = BTreeSet::new();
    for item in &batch {
        assert!(local_ids.insert(item.id.clone()), "duplicate prompt id");
        let wc = normalise_words(&item.spoken_text).len();
        assert!((5..=18).contains(&wc), "word count {wc} out of bounds");
        for g in word_six_grams(&item.spoken_text) {
            assert!(local_grams.insert(g), "duplicate 6-gram generated");
        }
    }
}

#[test]
fn error_drills_target_missed_words_and_stay_in_train_split() {
    let mut gen = PromptGenerator::new(77);
    let mut seen_ids = BTreeSet::new();
    let mut seen_grams = BTreeSet::new();
    let mut heat = BTreeMap::new();
    heat.insert("fifteen".to_owned(), 4.0);
    heat.insert("staging".to_owned(), 2.0);

    let batch = gen.generate_batch(
        20,
        PromptCategory::ErrorDrills,
        RateBucket::Normal,
        &heat,
        &mut seen_ids,
        &mut seen_grams,
    );
    assert!(!batch.is_empty());
    for item in &batch {
        assert_eq!(item.tier, PromptTier::ErrorDrill);
        assert_eq!(item.split, DataSplit::Train);
        let lower = item.spoken_text.to_ascii_lowercase();
        assert!(
            lower.contains("fifteen") || lower.contains("staging"),
            "drill missing heated word: {}",
            item.spoken_text
        );
    }
}

#[test]
fn turbo_rate_calibrates_longer_sentences() {
    let mut gen = PromptGenerator::new(99);
    let mut seen_ids = BTreeSet::new();
    let mut seen_grams = BTreeSet::new();
    let heat = BTreeMap::new();
    let batch = gen.generate_batch(
        60,
        PromptCategory::Questions,
        RateBucket::Turbo,
        &heat,
        &mut seen_ids,
        &mut seen_grams,
    );
    assert_eq!(batch.len(), 60);
    let avg_words = batch
        .iter()
        .map(|p| normalise_words(&p.spoken_text).len() as f64)
        .sum::<f64>()
        / batch.len() as f64;
    assert!(
        avg_words >= 9.0,
        "expected Turbo average >= 9 words, got {avg_words:.1}"
    );
}

#[test]
fn scheduler_endless_refill_completes_500_unique_prompts_without_exhaustion() {
    let mut sched = PromptScheduler::new(crate::bank::builtin_starter_prompts(), 2026);
    let in_q = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut probes = 0usize;

    for i in 0..500 {
        let p = sched
            .next_prompt(&in_q)
            .unwrap_or_else(|| panic!("scheduler unexpectedly ran dry at prompt #{i}"));
        assert!(seen.insert(p.id.clone()), "repeated prompt at #{i}");
        if p.sampling == Some(SamplingKind::RandomProbe) {
            probes += 1;
        }
        sched.mark_completed(&p);
    }
    assert!(probes >= 80, "expected ~20% random probes, got {probes}");
    assert!(sched.is_endless());
}

#[test]
fn personal_only_category_disables_auto_generation() {
    let single = vec![PromptItem::new(
        PromptTier::PersonalDomain,
        "notes",
        "Keep every voice prompt short and natural.",
        "Keep every voice prompt short and natural.",
        None,
    )];
    let mut sched = PromptScheduler::new(single, 7);
    sched.set_category_focus(PromptCategory::PersonalOnly);
    assert!(!sched.is_endless());
    let in_q = BTreeSet::new();
    let p = sched.next_prompt(&in_q).unwrap();
    sched.mark_completed(&p);
    assert!(sched.next_prompt(&in_q).is_none());
}

#[test]
fn prompt_category_parse_and_cycle_roundtrip() {
    let mut cur = PromptCategory::AutoMix;
    let mut visited = BTreeSet::new();
    for _ in 0..PromptCategory::ALL.len() {
        assert!(visited.insert(cur));
        let parsed: PromptCategory = cur.as_str().parse().unwrap();
        assert_eq!(parsed, cur);
        cur = cur.cycle();
    }
    assert_eq!(cur, PromptCategory::AutoMix);
}

#[test]
fn train_session_auto_loads_personal_bank_jsonl_and_supports_endless_refill() {
    use crate::bank::load_personal_bank_jsonl_verified;
    use crate::profile::{DeviceIdentity, ProfileStore};
    use crate::session::TrainSession;

    let tmp = tempfile::tempdir().unwrap();
    let store = ProfileStore::new(tmp.path());
    let dev = DeviceIdentity {
        os: "linux".into(),
        backend: "mic".into(),
        device_id: Some("mic-42".into()),
        device_name: "Studio Mic".into(),
        sample_rate_hz: 16_000,
        channels: 1,
        sample_format: "i16".into(),
        channel_policy: "mono".into(),
    };
    let prof = store
        .open_or_create_for_device("ben", dev.clone(), 1_000)
        .unwrap();
    let prof_dir = store.profile_dir(&prof.profile_id).unwrap();
    let bank_path = prof_dir.join("personal_bank.jsonl");
    let custom_line =
        r#"{"display_text":"Custom personal phrase about 42 benchmarks.","source":"notes"}"#;
    std::fs::write(&bank_path, format!("{custom_line}\n")).unwrap();

    let loaded = load_personal_bank_jsonl_verified(&bank_path).unwrap();
    assert_eq!(loaded.len(), 1);
    assert_eq!(
        loaded[0].spoken_text,
        "Custom personal phrase about forty two benchmarks."
    );

    let mut sess = TrainSession::open(
        store,
        "ben",
        dev,
        Some(&prof.profile_id),
        RateBucket::Normal,
        None,
        2_000,
    )
    .unwrap();
    assert!(sess.is_endless_prompts());
    assert_eq!(sess.prompt_category(), PromptCategory::AutoMix);
    let next_cat = sess.cycle_prompt_category();
    assert_eq!(next_cat, PromptCategory::Questions);
    assert!(sess.top_prompt().is_some());
}
