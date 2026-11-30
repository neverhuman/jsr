use super::*;
use crate::tui::app::UiEvent;
use crate::tui::scheduler::PowerMode;

fn app() -> App {
    App::new(
        "fixture".into(),
        String::new(),
        String::new(),
        String::new(),
        PowerMode::Auto,
        true,
    )
}

fn plain(lines: &[Line<'_>]) -> String {
    lines
        .iter()
        .flat_map(|line| &line.spans)
        .map(|span| span.content.as_ref())
        .collect()
}

#[test]
fn signal_ticks_reuse_only_the_visible_viewport_even_with_a_long_open_row() {
    let mut app = app();
    app.apply(UiEvent::Partial {
        id: 0,
        text: "long visible text ".repeat(5_000),
    });
    let palette = Palette::for_app(&app);
    let mut cache = TranscriptViewportCache::default();
    cache.lines(&app, 60, 8, palette);
    assert_eq!(cache.visible.len(), 8);
    assert!(!cache.headers.is_empty());
    for position in 1..100 {
        app.metrics.audio_samples = position * 320;
        app.history[0].end_sample = position * 320;
        cache.lines(&app, 60, 8, palette);
    }
    assert_eq!(cache.builds, 1);
    assert!(cache
        .visible
        .iter()
        .enumerate()
        .filter(|(index, _)| !cache
            .headers
            .iter()
            .any(|header| header.screen_line == *index))
        .all(|(_, line)| line.spans.len() <= 2));
}

#[test]
fn visible_headers_refresh_without_rewrapping_and_overscroll_clamps_to_oldest() {
    let mut app = app();
    for id in 0..40 {
        app.apply(UiEvent::Final {
            id,
            text: format!("SEGMENT {id}"),
            wall_ms: 1.0,
        });
    }
    let palette = Palette::for_app(&app);
    let mut cache = TranscriptViewportCache::default();
    assert!(plain(cache.lines(&app, 60, 8, palette)).contains("SEGMENT 39"));
    app.follow = false;
    app.scroll = usize::MAX;
    assert!(plain(cache.lines(&app, 60, 8, palette)).contains("SEGMENT 0"));
    app.follow();
    app.apply(UiEvent::Partial {
        id: 40,
        text: "NEW WORDS".into(),
    });
    cache.lines(&app, 60, 8, palette);
    let builds = cache.builds;
    app.history.back_mut().expect("row").end_sample = 16_000;
    assert!(plain(cache.lines(&app, 60, 8, palette)).contains("00:01.0"));
    assert_eq!(cache.builds, builds);
}

#[test]
fn adjacent_equal_styles_use_one_span_per_visual_line() {
    let lines = wrap_spans(vec![Span::raw("abc def ghi")], 80);
    assert_eq!(lines[0].spans.len(), 1);
    assert_eq!(lines[0].spans[0].content, "abc def ghi");
}

#[test]
fn newest_segments_reverse_but_wrapped_text_keeps_reading_order() {
    let mut app = app();
    app.apply(UiEvent::Final {
        id: 1,
        text: "OLDER WORDS".into(),
        wall_ms: 1.0,
    });
    app.apply(UiEvent::Partial {
        id: 3,
        text: "FIRST SECOND THIRD FOURTH FIFTH SIXTH".into(),
    });
    app.apply(UiEvent::Final {
        id: 2,
        text: "LATE MIDDLE".into(),
        wall_ms: 1.0,
    });
    let palette = Palette::for_app(&app);
    let mut cache = TranscriptViewportCache::default();
    let text = plain(cache.lines(&app, 18, 40, palette));
    let positions: Vec<_> = [
        "FIRST",
        "SECOND",
        "THIRD",
        "FOURTH",
        "FIFTH",
        "SIXTH",
        "LATE MIDDLE",
        "OLDER WORDS",
    ]
    .into_iter()
    .map(|word| text.find(word).expect(word))
    .collect();
    assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));
    assert_eq!(
        app.history.iter().map(|row| row.id).collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
}

#[test]
fn empty_finals_do_not_cover_text_but_pending_and_fault_rows_remain_visible() {
    let mut app = app();
    app.apply(UiEvent::Final {
        id: 0,
        text: "SPOKEN WORDS".into(),
        wall_ms: 1.0,
    });
    app.apply(UiEvent::Final {
        id: 1,
        text: String::new(),
        wall_ms: 1.0,
    });
    let palette = Palette::for_app(&app);
    let mut cache = TranscriptViewportCache::default();
    let text = plain(cache.lines(&app, 70, 10, palette));
    assert!(text.contains("SPOKEN WORDS"));
    assert_eq!(text.matches("FINAL").count(), 1);
    app.apply(UiEvent::Endpoint {
        id: 2,
        start_sample: 16_000,
        end_sample: 32_000,
        provisional: String::new(),
        truncated: false,
    });
    app.apply(UiEvent::Incomplete {
        id: 3,
        reason: "required source gap".into(),
    });
    let text = plain(cache.lines(&app, 70, 20, palette));
    assert!(text.contains("REFINING"));
    assert!(text.contains("INCOMPLETE"));
    assert!(text.contains("required source gap"));
    assert_eq!(app.history.len(), 4);
}

#[test]
fn paging_a_long_newest_entry_reaches_older_text_and_returns_without_overscroll_trap() {
    let mut app = app();
    app.apply(UiEvent::Final {
        id: 0,
        text: "OLDEST ENTRY".into(),
        wall_ms: 0.0,
    });
    app.apply(UiEvent::Partial {
        id: 1,
        text: format!("BEGIN {} END", "continuing words ".repeat(100)),
    });
    let palette = Palette::for_app(&app);
    let mut cache = TranscriptViewportCache::default();
    assert!(plain(cache.lines(&app, 40, 8, palette)).contains("BEGIN"));
    assert!(!plain(cache.lines(&app, 40, 8, palette)).contains("END"));
    app.scroll_page(-1, usize::MAX);
    assert!(plain(cache.lines(&app, 40, 8, palette)).contains("OLDEST ENTRY"));
    let bottom = app.transcript_scroll_limit().expect("observed list end");
    app.scroll_page(1, 8);
    assert_eq!(app.scroll, bottom.saturating_sub(8));
    assert!(!plain(cache.lines(&app, 40, 8, palette)).contains("OLDEST ENTRY"));
    app.follow();
    assert!(plain(cache.lines(&app, 40, 8, palette)).contains("BEGIN"));
    assert!(cache.visible.len() <= 8 && cache.headers.len() <= 8);
}

#[test]
fn new_partial_between_oldest_draw_and_page_up_keeps_navigation_bounded() {
    let mut app = app();
    for id in 0..40 {
        app.apply(UiEvent::Final {
            id,
            text: format!("ENTRY {id:02}"),
            wall_ms: 1.0,
        });
    }
    let palette = Palette::for_app(&app);
    let mut cache = TranscriptViewportCache::default();
    app.scroll_page(-1, usize::MAX);
    assert!(plain(cache.lines(&app, 60, 8, palette)).contains("ENTRY 00"));
    let previous_end = app.transcript_scroll_limit().expect("known visible end");
    app.apply(UiEvent::Partial {
        id: 40,
        text: "INCOMING WORDS".into(),
    });
    assert!(
        !app.follow,
        "history mutation must preserve manual browsing intent"
    );
    assert_eq!(app.scroll, previous_end);
    app.scroll_page(1, 8); // Key arrives before the next render learns new layout bounds.
    assert_eq!(app.scroll, previous_end.saturating_sub(8));
    assert!(!plain(cache.lines(&app, 60, 8, palette)).contains("ENTRY 00"));
    app.follow();
    assert!(plain(cache.lines(&app, 60, 8, palette)).contains("INCOMING WORDS"));
}
