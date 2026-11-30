use super::{VoiceMacroBank, STARTER_TEMPLATE};

#[test]
fn starter_template_parses_cleanly_with_aliases_paths_and_tours() {
    let bank = VoiceMacroBank::parse_toml(STARTER_TEMPLATE).expect("starter template valid");
    assert_eq!(
        bank.aliases.get("warp").map(String::as_str),
        Some("overdrive")
    );
    assert_eq!(
        bank.aliases.get("xray vision").map(String::as_str),
        Some("cyber")
    );
    assert_eq!(bank.paths.len(), 3);
    assert_eq!(bank.paths[0].trigger, "pitch");
    assert_eq!(
        bank.paths[0].steps,
        vec!["overdrive", "spotlight", "bookmark"]
    );
    assert_eq!(bank.tours.len(), 1);
    assert_eq!(bank.tours[0].trigger, "keynote");
    assert_eq!(bank.tours[0].beat_ms, 3400);
    assert_eq!(bank.tours[0].beats.len(), 5);
    assert_eq!(bank.tours[0].beats[0], vec!["overdrive", "cockpit"]);
}

#[test]
fn self_recursive_path_is_rejected() {
    let bad = r#"
[[path]]
trigger = "loop"
steps = ["overdrive", "loop"]
"#;
    let err = VoiceMacroBank::parse_toml(bad).expect_err("self-recursion must fail");
    assert!(err.contains("cannot invoke itself"));
}

#[test]
fn write_starter_template_creates_once_and_never_overwrites() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("voice_macros.toml");
    assert!(VoiceMacroBank::write_starter_template(&path).expect("first write"));
    std::fs::write(&path, "[aliases]\n\"custom\" = \"cyber\"\n").expect("user edit");
    assert!(!VoiceMacroBank::write_starter_template(&path).expect("no overwrite"));
    let loaded = VoiceMacroBank::load_optional(Some(&path)).expect("load");
    assert_eq!(
        loaded.aliases.get("custom").map(String::as_str),
        Some("cyber")
    );
}

#[test]
fn voice_lexical_boost_recovers_domain_commands_from_runner_up_beam() {
    let bank = VoiceMacroBank::parse_toml(STARTER_TEMPLATE).expect("starter");
    let mem = bank.build_voice_lexical_memory();
    let cands = vec![
        ("very dis".to_owned(), -4.10_f32),
        ("viridis".to_owned(), -4.35_f32),
    ];
    let picked = super::rerank_beam_for_voice(&mem, &cands, "very dis");
    assert_eq!(picked, "viridis");

    let custom_cands = vec![
        ("key not".to_owned(), -3.00_f32),
        ("keynote".to_owned(), -3.30_f32),
    ];
    let picked_custom = super::rerank_beam_for_voice(&mem, &custom_cands, "key not");
    assert_eq!(picked_custom, "keynote");
}

#[test]
fn same_count_macro_reload_changes_lexical_fingerprint() {
    let bank_a = VoiceMacroBank::parse_toml("[aliases]\n\"alpha\" = \"cyber\"\n").expect("a");
    let bank_b = VoiceMacroBank::parse_toml("[aliases]\n\"omega\" = \"cyber\"\n").expect("b");
    assert_eq!(bank_a.trigger_names().len(), bank_b.trigger_names().len());
    assert_ne!(bank_a.lexical_fingerprint(), bank_b.lexical_fingerprint());
}
