//! Explicit showcase preset. Display policy never changes recognition or capture.
use super::app::App;
use super::theme::ColormapKind;
use super::tiers::{ViewMode, VisualTier};

pub(super) fn enable(app: &mut App) {
    app.showcase = true;
    app.spotlight = false;
    app.no_ambient = true;
    app.auto_night_active = false;
    app.governor.set_requested(VisualTier::V5Cinema);
    app.colormap = ColormapKind::Ocean;
    app.set_view(ViewMode::Cockpit);
}

/// Both keyboard and voice snapshots capture a completed frame, never the cleared back buffer.
pub(super) fn save_snapshot(
    terminal: &mut super::terminal::TerminalGuard,
    app: &App,
) -> Result<std::path::PathBuf, String> {
    let buffer = capture_buffer(terminal.terminal_mut(), app).map_err(|error| error.to_string())?;
    super::export::save_svg_snapshot(&buffer)
}

fn capture_buffer<B: ratatui::backend::Backend>(
    terminal: &mut ratatui::Terminal<B>,
    app: &App,
) -> Result<ratatui::buffer::Buffer, B::Error> {
    let mut renderer = super::render::Renderer::default();
    terminal
        .draw(|frame| renderer.draw(frame, app))
        .map(|frame| frame.buffer.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::scheduler::PowerMode;

    #[test]
    fn showcase_is_explicit_and_preserves_accessibility_and_capture_policy() {
        let mut app = App::new(
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            PowerMode::Eco,
            true,
        );
        app.reduced_motion = true;
        let before_sleep = app.sleep.clone();
        assert!(!app.showcase);
        enable(&mut app);
        assert!(app.showcase && app.no_ambient && app.no_color && app.reduced_motion);
        assert_eq!(app.governor.requested, VisualTier::V5Cinema);
        assert_eq!(app.colormap, ColormapKind::Ocean);
        assert_eq!(app.view, ViewMode::Cockpit);
        assert_eq!(app.sleep.captured_samples, before_sleep.captured_samples);
        assert!(app.train.is_none());
        assert_eq!(app.power, PowerMode::Eco);
    }

    #[test]
    fn choosing_inspectors_requests_their_observation_tier() {
        let mut app = App::new(
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            PowerMode::Auto,
            false,
        );
        app.set_view(ViewMode::XRay);
        assert_eq!(app.governor.requested, VisualTier::V3XRay);
        app.set_view(ViewMode::Lens);
        assert_eq!(app.governor.requested, VisualTier::V4Lens);
        app.set_view(ViewMode::Cockpit);
        assert_eq!(app.governor.requested, VisualTier::V4Lens);
    }
}

#[cfg(test)]
mod interaction_tests {
    use super::*;
    use crate::tui::{app::UiEvent, scheduler::PowerMode};
    use ratatui::{backend::TestBackend, Terminal};

    fn app() -> App {
        App::new(
            "fixture".into(),
            String::new(),
            String::new(),
            String::new(),
            PowerMode::Auto,
            false,
        )
    }
    fn text(buffer: &ratatui::buffer::Buffer) -> String {
        buffer.content.iter().map(|cell| cell.symbol()).collect()
    }
    #[test]
    fn snapshot_contains_visible_text_after_prior_frames_and_tracks_new_text() {
        let mut app = app();
        app.apply(UiEvent::Partial {
            id: 0,
            text: "SNAPSHOT FIRST".into(),
        });
        let mut terminal = Terminal::new(TestBackend::new(120, 40)).unwrap();
        terminal
            .draw(|frame| super::super::render::Renderer::default().draw(frame, &app))
            .unwrap();
        assert!(text(&capture_buffer(&mut terminal, &app).unwrap()).contains("SNAPSHOT FIRST"));
        app.apply(UiEvent::Partial {
            id: 0,
            text: "SNAPSHOT UPDATED".into(),
        });
        let captured = capture_buffer(&mut terminal, &app).unwrap();
        assert!(text(&captured).contains("SNAPSHOT UPDATED"));
        assert!(!text(&captured).contains("SNAPSHOT FIRST"));
        assert!(super::super::export::buffer_to_svg(&captured).contains("<text "));
    }
    #[test]
    fn spotlight_can_override_flow_and_return_to_it() {
        let mut app = app();
        enable(&mut app);
        app.spotlight = true;
        let mut terminal = Terminal::new(TestBackend::new(120, 40)).unwrap();
        assert!(
            text(&capture_buffer(&mut terminal, &app).unwrap()).contains("SPOTLIGHT TELEPROMPTER")
        );
        app.spotlight = false;
        assert!(
            !text(&capture_buffer(&mut terminal, &app).unwrap()).contains("SPOTLIGHT TELEPROMPTER")
        );
    }
}
