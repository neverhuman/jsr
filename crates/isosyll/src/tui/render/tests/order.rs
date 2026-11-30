//! Newest-first transcript ordering and keyboard navigation at supported sizes.

use super::*;

#[test]
fn newest_live_text_stays_above_late_older_finals_at_all_sizes() {
    for (width, height) in [(160, 48), (120, 34), (80, 24)] {
        for no_color in [false, true] {
            let mut app = fixture(no_color);
            app.history.clear();
            app.apply(UiEvent::Endpoint {
                id: 6,
                start_sample: 0,
                end_sample: 16_000,
                provisional: "OLDER PENDING".into(),
                truncated: false,
            });
            app.apply(UiEvent::Partial {
                id: 9,
                text: "NEWEST LIVE WORDS".into(),
            });
            app.apply(UiEvent::Final {
                id: 6,
                text: "LATE OLDER FINAL".into(),
                wall_ms: 1.0,
            });
            app.apply(UiEvent::Final {
                id: 10,
                text: String::new(),
                wall_ms: 1.0,
            });
            let (text, buffer) = snapshot(width, height, &app);
            assert!(
                text.find("NEWEST LIVE WORDS").expect("newest text")
                    < text.find("LATE OLDER FINAL").expect("older text")
            );
            assert!(text.contains("NEWEST FIRST"));
            assert_eq!(text.matches("FINAL").count(), 2); // One header and the older row's text.
            assert_eq!(app.history.len(), 3); // Empty final remains in accounting/history.
            if no_color {
                assert!(buffer
                    .content
                    .iter()
                    .all(|cell| cell.fg == Color::Reset && cell.bg == Color::Reset));
            }
        }
    }
}

#[test]
fn page_down_reads_older_page_up_returns_newer_and_follow_anchors_the_top() {
    for (width, height) in [(160, 48), (120, 34), (80, 24)] {
        for no_color in [false, true] {
            let mut app = fixture(no_color);
            app.history.clear();
            for id in 0..40 {
                app.apply(UiEvent::Final {
                    id,
                    text: format!("ENTRY {id:02}"),
                    wall_ms: 1.0,
                });
            }
            let (newest, _) = snapshot(width, height, &app);
            assert!(newest.contains("ENTRY 39"));
            app.scroll_page(-1, 6);
            let (older, _) = snapshot(width, height, &app);
            assert!(!older.contains("ENTRY 39"));
            assert!(older.contains("ENTRY 37"));
            app.scroll_page(1, 6);
            let (newer, _) = snapshot(width, height, &app);
            assert!(newer.contains("ENTRY 39"));
            assert!(app.follow);
            app.scroll_page(-1, 100_000);
            let (oldest, _) = snapshot(width, height, &app);
            assert!(oldest.contains("ENTRY 00"));
            app.scroll_page(1, 6);
            let (back_up, _) = snapshot(width, height, &app);
            assert!(!back_up.contains("ENTRY 00"));
            app.follow();
            assert!(snapshot(width, height, &app).0.contains("ENTRY 39"));
        }
    }
}
