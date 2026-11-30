//! Witnesses for complete stage access and useful inspector matrix area.
use super::*;
use crate::tui::scheduler::PowerMode;
use ratatui::{backend::TestBackend, Terminal};
use ultra_engine::telemetry::{AttentionHeadView, AttentionSnapshot, LayerStat};

fn app() -> App {
    let mut app = App::new(
        "fixture".into(),
        String::new(),
        String::new(),
        String::new(),
        PowerMode::Auto,
        false,
    );
    app.true_color = true;
    app.arch.n_blocks = 16;
    app.arch.heads = 6;
    app.layer_stats = (0..=18)
        .map(|stage_id| LayerStat {
            stage_id,
            rate_div: 1,
            rms: 0.8,
            peak_abs: 1.0,
            update_ratio: 0.4,
            novelty: 0.2,
            sparsity: 0.1,
            bands: [0.6; 16],
            block_ns: 100_000,
        })
        .collect();
    app
}
fn snapshot(app: &App, width: u16, height: u16) -> String {
    let mut term = Terminal::new(TestBackend::new(width, height)).unwrap();
    term.draw(|frame| draw(frame, app)).unwrap();
    term.backend()
        .buffer()
        .content
        .iter()
        .map(|cell| cell.symbol())
        .collect()
}
#[test]
fn large_xray_shows_all_stages_and_smaller_xray_can_reach_final_projection() {
    let mut app = app();
    app.set_view(ViewMode::XRay);
    let large = snapshot(&app, 160, 50);
    for label in ["STEM", "B01", "B16", "LN", "PROJ"] {
        assert!(large.contains(label), "{label} hidden in large inspector");
    }
    for (w, h) in [(120, 40), (80, 24)] {
        app.xray_scroll = u16::MAX;
        let small = snapshot(&app, w, h);
        assert!(small.contains("PROJ"), "last stage unreachable at {w}x{h}");
    }
}
#[test]
fn attention_grid_has_all_heads_and_colored_data_at_supported_sizes() {
    let mut app = app();
    app.set_view(ViewMode::Lens);
    for _ in 0..32 {
        app.push_attention(AttentionSnapshot {
            layer: 0,
            rate_div: 1,
            nk: 64,
            heads: (0..6)
                .map(|head| AttentionHeadView {
                    head,
                    weights: vec![1.0 / 64.0; 64],
                    entropy_bits: 6.0,
                    peak_lag_ms: 40.0,
                })
                .collect(),
        });
    }
    for (w, h) in [(160, 50), (120, 40), (80, 24)] {
        let text = snapshot(&app, w, h);
        for head in 0..6 {
            assert!(
                text.contains(&format!("H{head} ·")),
                "head {head} hidden at {w}x{h}"
            );
        }
        assert!(text.contains('▀'), "attention matrix empty at {w}x{h}");
    }
}
