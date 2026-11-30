use super::*;

#[test]
fn starter_prompts_cover_tiers_and_deterministic_splits() {
    let bank = builtin_starter_prompts();
    assert!(bank.len() >= 70);
    let train = bank.iter().filter(|p| p.split == DataSplit::Train).count();
    let dev = bank.iter().filter(|p| p.split == DataSplit::Dev).count();
    let seal = bank.iter().filter(|p| p.split == DataSplit::Seal).count();
    assert!(train > dev && dev > 0 && seal > 0);
    // Same family always gets identical split.
    for p in &bank {
        assert_eq!(assign_split(&p.family_id), p.split);
    }
}

#[test]
fn personal_importer_redacts_secrets_and_deduplicates_six_grams() {
    let raw = r#"
# Heading skipped
Visit https://example.com for details.
Never commit sk-secret1234567890 tokens to git.
This clean sentence is great for voice training.
This clean sentence is great for voice training.
```rust
let code = 1;
```
Short.
"#;
    let mut seen = BTreeSet::new();
    let items = extract_personal_prompts(raw, "notes_doc", &mut seen, 100);
    assert_eq!(items.len(), 1);
    assert_eq!(
        items[0].display_text,
        "This clean sentence is great for voice training."
    );
}

#[test]
fn scheduler_boosts_error_words_and_emits_random_probes() {
    let bank = builtin_starter_prompts();
    let mut sched = PromptScheduler::new(bank, 42);
    sched.record_missed_words(&["staging".into(), "friday".into(), "deploy".into()]);
    let in_q = BTreeSet::new();
    let first = sched.next_prompt(&in_q).unwrap();
    assert_eq!(first.sampling, Some(SamplingKind::Active));
    assert!(first.spoken_text.to_ascii_lowercase().contains("staging"));

    let mut saw_probe = false;
    for _ in 0..5 {
        if let Some(p) = sched.next_prompt(&in_q) {
            if p.sampling == Some(SamplingKind::RandomProbe) {
                saw_probe = true;
            }
            sched.mark_completed(&p);
        }
    }
    assert!(saw_probe);
}
