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
    assert!(cache.headers.is_empty());
    for position in 1..100 {
        app.metrics.audio_samples = position * 320;
        app.history[0].end_sample = position * 320;
        cache.lines(&app, 60, 8, palette);
    }
    assert_eq!(cache.builds, 1);
    assert!(cache.visible.iter().all(|line| line.spans.len() <= 2));
}

#[test]
fn visible_headers_refresh_and_overscroll_clamps_to_the_top() {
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
    assert_eq!(cache.builds, builds + 1);
}

#[test]
fn adjacent_equal_styles_use_one_span_per_visual_line() {
    let lines = wrap_spans(vec![Span::raw("abc def ghi")], 80);
    assert_eq!(lines[0].spans.len(), 1);
    assert_eq!(lines[0].spans[0].content, "abc def ghi");
}
