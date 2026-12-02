use super::*;
use std::collections::BTreeSet;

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
fn verified_jsonl_retains_lightweight_defaults_and_full_rows() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("personal_bank.jsonl");
    let full = PromptItem::new(
        PromptTier::PersonalDomain,
        "full_row",
        "Keep this authored prompt exactly.",
        "Keep this authored prompt exactly.",
        Some("existing-family"),
    );
    let rows = [
        serde_json::json!({"display_text": "Read 42 benchmarks before lunch."}),
        serde_json::json!({"display_text": "Keep this explicit spoken label.",
                           "spoken_text": "An authored spoken label remains unchanged.",
                           "source": "local_notes"}),
        serde_json::to_value(&full).unwrap(),
    ];
    let raw = rows
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&path, &raw).unwrap();
    let loaded = load_personal_bank_jsonl_verified(&path).unwrap();
    assert_eq!(loaded.len(), 3);
    assert_eq!(loaded[0].source, "personal_jsonl");
    assert_eq!(
        loaded[0].spoken_text,
        "Read forty two benchmarks before lunch."
    );
    assert_eq!(loaded[1].source, "local_notes");
    assert_eq!(
        loaded[1].spoken_text,
        "An authored spoken label remains unchanged."
    );
    assert_eq!(loaded[2], full);
    assert_eq!(std::fs::read_to_string(path).unwrap(), raw);
}

#[test]
fn verified_jsonl_distinguishes_absent_optional_bank_from_corrupt_existing_bank() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("personal_bank.jsonl");
    assert!(load_personal_bank_jsonl_verified(&path).unwrap().is_empty());
    assert!(
        !path.exists(),
        "reading an absent optional bank cannot create it"
    );

    let raw = "\n{malformed authored row}\n";
    std::fs::write(&path, raw).unwrap();
    let error = load_personal_bank_jsonl_verified(&path).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
    assert!(error.to_string().contains("personal bank line 2"));
    assert_eq!(std::fs::read_to_string(&path).unwrap(), raw);
}

#[test]
fn verified_jsonl_refuses_present_invalid_source_without_rewriting_rows() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("personal_bank.jsonl");
    let full = PromptItem::new(
        PromptTier::PersonalDomain,
        "valid_source",
        "Preserve this original authored sentence.",
        "Preserve this original authored sentence.",
        None,
    );
    let lightweight =
        serde_json::json!({"display_text": "Read this lightweight sentence exactly."});
    for row in [lightweight, serde_json::to_value(full).unwrap()] {
        for source in [
            serde_json::Value::Null,
            serde_json::json!(42),
            serde_json::json!(false),
            serde_json::json!([]),
            serde_json::json!({}),
            serde_json::json!(""),
            serde_json::json!(" \t\n "),
        ] {
            let mut invalid = row.clone();
            invalid["source"] = source;
            let raw = format!("\n{invalid}\n");
            std::fs::write(&path, &raw).unwrap();
            let error = load_personal_bank_jsonl_verified(&path).unwrap_err();
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
            assert!(error.to_string().contains("personal bank line 2"));
            assert!(error
                .to_string()
                .contains("source must be a nonempty string"));
            assert_eq!(std::fs::read_to_string(&path).unwrap(), raw);
        }
    }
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

#[test]
fn completed_generated_candidates_retire_without_clearing_history_or_starter_bank() {
    let starter = builtin_starter_prompts();
    let mut scheduler = PromptScheduler::new(starter.clone(), 42);
    let mut stream = ContinuousPrompts::new(0);
    let mut retired = Vec::new();
    for _ in 0..20 {
        let batch = stream.next_batch(64);
        scheduler.add_prompts(batch.clone());
        for prompt in batch {
            scheduler.mark_completed(&prompt);
            retired.push(prompt.id);
        }
        scheduler.discard_finished_generated();
        assert_eq!(scheduler.pool, starter);
    }
    assert!(retired.iter().all(|id| scheduler.knows_prompt(id)));
    scheduler.add_prompts(stream.next_batch(64));
    assert_eq!(scheduler.remaining_count(), starter.len() + 64);
}
