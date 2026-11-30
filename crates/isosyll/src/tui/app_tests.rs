use super::*;

pub fn example() -> App {
    let mut app = App::new(
        "Built-in microphone".into(),
        "48,000 Hz · stereo · f32".into(),
        "v4.2.0 · live c4 / commit c16 B16".into(),
        "aarch64 · NEON · test-build".into(),
        PowerMode::Auto,
        false,
    );
    app.true_color = true;
    app
}

#[test]
fn resource_selection_is_bounded_and_survives_saved_list_refresh() {
    let mut app = example();
    let saved = |name: &str| SavedSession {
        id: name.into(),
        path: format!("{name}.jsonl").into(),
        ..Default::default()
    };
    app.set_saved_sessions(vec![saved("one"), saved("two")]);
    assert_eq!(
        app.select_resource_session(i32::MAX),
        Some("two.jsonl".into())
    );
    assert!(app.history_loading);
    app.set_saved_sessions(vec![saved("two"), saved("one")]);
    assert_eq!(app.saved_selected, 1);
    assert_eq!(app.selected_resource_path(), Some("two.jsonl".into()));
    app.set_saved_sessions(vec![saved("one")]);
    assert_eq!(app.saved_selected, 0);
    assert!(!app.history_loading);
    assert_eq!(app.select_resource_session(i32::MIN), None);
    app.toggle_resources();
    assert!(app.resource_history);
    app.toggle_resources();
    assert!(!app.resource_history);
}

#[test]
fn revisions_are_grapheme_safe_and_finals_are_immutable() {
    assert_eq!(
        common_prefix_bytes("cafe\u{301} 猫", "cafe\u{301} 犬"),
        "cafe\u{301} ".len()
    );
    let mut app = example();
    app.apply(UiEvent::Partial {
        id: 0,
        text: "HELLO CAT".into(),
    });
    app.apply(UiEvent::Partial {
        id: 0,
        text: "HELLO WORLD".into(),
    });
    assert_eq!(app.history[0].stable_prefix_bytes, 6);
    assert_eq!(app.history[0].revisions, 1);
    app.apply(UiEvent::Final {
        id: 0,
        text: "HELLO WORLD".into(),
        wall_ms: 12.0,
    });
    assert!(!app.apply(UiEvent::Final {
        id: 0,
        text: "WRONG".into(),
        wall_ms: 99.0
    }));
    assert_eq!(app.history[0].text, "HELLO WORLD");
}

#[test]
fn truncation_remains_explicitly_incomplete() {
    let mut app = example();
    app.apply(UiEvent::Endpoint {
        id: 0,
        start_sample: 0,
        end_sample: 640_001,
        provisional: "PROVISIONAL".into(),
        truncated: true,
    });
    assert_eq!(app.history[0].phase, TuiPhase::Incomplete);
    assert!(!app.apply(UiEvent::Final {
        id: 0,
        text: "CLAIMED FINAL".into(),
        wall_ms: 0.0
    }));
}

#[test]
fn display_clipping_keeps_the_stability_split_on_a_character_boundary() {
    let mut row = Segment::new(0);
    let prefix = "a".repeat(MAX_HISTORY_BYTES / 2);
    row.update_text(format!("{prefix}猫"), 0);
    row.update_text(format!("{prefix}犬"), 10);
    assert!(row.text.is_char_boundary(row.stable_prefix_bytes));
    assert_eq!(row.revisions, 0); // Both inputs have the same clipped display text.
}

#[test]
fn display_limits_and_scrolling_do_not_need_complete_output_in_memory() {
    let mut app = example();
    for id in 0..2_010 {
        app.apply(UiEvent::Final {
            id,
            text: format!("segment {id}"),
            wall_ms: 0.0,
        });
    }
    assert_eq!(app.history.len(), MAX_SEGMENTS);
    assert_eq!(app.evicted, 10);
    assert!(!app.apply(UiEvent::Partial {
        id: 0,
        text: "RESURRECTED".into()
    }));
    assert_eq!(app.history.len(), MAX_SEGMENTS);
    for id in 2_010..2_014 {
        app.apply(UiEvent::Final {
            id,
            text: "猫".repeat(MAX_HISTORY_BYTES / 3),
            wall_ms: 0.0,
        });
    }
    assert!(app.history_bytes() <= MAX_HISTORY_BYTES);
    app.scroll_page(-1, 20);
    assert!(!app.follow);
    app.follow();
    assert_eq!(app.scroll, 0);
    for _ in 0..300 {
        app.push_spectrum(&[0.5; 64]);
    }
    assert_eq!(app.spectrum_rows.len(), MAX_SPECTRUM_ROWS);
}
