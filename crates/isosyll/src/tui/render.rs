//! Responsive transcript-first rendering with live-selectable Visual Tiers (`V0`–`V5`).

use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph, Wrap};
use ratatui::Frame;

use super::app::{App, SourceState};
pub(super) use super::theme::{ColormapKind, Palette};
use super::tiers::{ViewMode, VisualTier};

mod beam;
mod drawer;
mod flow;
mod lens;
mod live_diff;
mod live_models;
mod panels;
mod resources;
mod train;
mod transcript;
mod voice;
mod waterfall;
mod waveform;
mod xray;

pub(super) use xray::EncoderMetric;

use beam::{draw_beam_compact, draw_beam_view};
use drawer::{draw_night_view, draw_visual_drawer};
use lens::draw_lens_view;
use live_diff::draw_live_diff_overlay;
use live_models::draw_live_models_overlay;
use panels::{draw_footer, draw_header, draw_help, draw_rail, draw_tiny};
use resources::{draw_resource_band, draw_resource_history, ResourceChartCache};
use train::draw_train_view;
use transcript::{draw_transcript, TranscriptViewportCache};
use voice::{draw_spotlight_view, draw_voice_cheatsheet, draw_voice_hud};
use waterfall::draw_waterfall;
use waveform::draw_signal;
use xray::draw_xray_view;

pub struct Renderer {
    transcript: TranscriptViewportCache,
    resources: ResourceChartCache,
    lut_kind: Option<ColormapKind>,
    lut: [[u8; 3]; 256],
    pub(super) train_prompt_drawn: bool,
}

impl Default for Renderer {
    fn default() -> Self {
        Self {
            transcript: TranscriptViewportCache::default(),
            resources: ResourceChartCache::default(),
            lut_kind: None,
            lut: [[0; 3]; 256],
            train_prompt_drawn: false,
        }
    }
}

impl Renderer {
    pub fn draw(&mut self, frame: &mut Frame<'_>, app: &App) {
        self.train_prompt_drawn = false;
        if self.lut_kind != Some(app.colormap) {
            self.lut = app.colormap.build_lut();
            self.lut_kind = Some(app.colormap);
        }
        draw_frame(
            frame,
            app,
            &self.lut,
            &mut self.transcript,
            &mut self.resources,
            &mut self.train_prompt_drawn,
        );
    }
}

#[cfg(test)]
fn draw(frame: &mut Frame<'_>, app: &App) {
    Renderer::default().draw(frame, app);
}

fn draw_frame(
    frame: &mut Frame<'_>,
    app: &App,
    lut: &[[u8; 3]; 256],
    cache: &mut TranscriptViewportCache,
    resource_cache: &mut ResourceChartCache,
    train_prompt_drawn: &mut bool,
) {
    let p = Palette::for_app(app);
    let full_area = frame.area();
    frame.render_widget(Block::default().style(p.text()), full_area);
    if full_area.width == 0 || full_area.height == 0 {
        return;
    }
    let (area, voice_hud_area) =
        if app.voice.is_enabled() && full_area.width >= 50 && full_area.height >= 16 {
            let split = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Min(14), Constraint::Length(1)])
                .split(full_area);
            (split[0], Some(split[1]))
        } else {
            (full_area, None)
        };
    if area.width < 50 || area.height < 14 {
        draw_tiny(frame, area, app, p, cache);
    } else if app.showcase && app.view == ViewMode::Cockpit && !app.spotlight {
        flow::draw_flow(frame, area, app, p, lut, cache);
    } else if app.spotlight {
        let parts = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(3),
                Constraint::Min(8),
                Constraint::Length(3),
            ])
            .split(area);
        draw_header(frame, parts[0], app, p);
        draw_spotlight_view(frame, parts[1], app, p);
        draw_footer(frame, parts[2], app, p);
    } else if app.resource_history || app.view == ViewMode::Resources {
        let parts = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(3),
                Constraint::Length(3),
                Constraint::Min(5),
                Constraint::Length(3),
            ])
            .split(area);
        draw_header(frame, parts[0], app, p);
        draw_resource_band(frame, parts[1], app, p);
        draw_resource_history(frame, parts[2], app, p, resource_cache);
        draw_footer(frame, parts[3], app, p);
    } else if app.view == ViewMode::Night {
        let parts = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(3),
                Constraint::Length(3),
                Constraint::Min(5),
                Constraint::Length(3),
            ])
            .split(area);
        draw_header(frame, parts[0], app, p);
        draw_resource_band(frame, parts[1], app, p);
        draw_night_view(frame, parts[2], app, p, cache);
        draw_footer(frame, parts[3], app, p);
    } else if app.view == ViewMode::Train {
        let parts = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(3),
                Constraint::Min(10),
                Constraint::Length(3),
            ])
            .split(area);
        draw_header(frame, parts[0], app, p);
        *train_prompt_drawn = draw_train_view(frame, parts[1], app, p);
        draw_footer(frame, parts[2], app, p);
    } else if matches!(app.view, ViewMode::XRay | ViewMode::Lens | ViewMode::Beam) {
        let parts = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(3),
                Constraint::Length(3),
                Constraint::Min(5),
                Constraint::Length(3),
            ])
            .split(area);
        draw_header(frame, parts[0], app, p);
        draw_resource_band(frame, parts[1], app, p);
        draw_inspector_view(frame, parts[2], app, p, lut, cache);
        draw_footer(frame, parts[3], app, p);
    } else {
        draw_cockpit(frame, area, app, p, lut, cache);
    }
    if let Some(hud_area) = voice_hud_area {
        draw_voice_hud(frame, hud_area, app, p);
    }
    if app.visual_drawer {
        draw_visual_drawer(frame, full_area, app, p);
    }
    if app.voice_cheatsheet {
        draw_voice_cheatsheet(frame, full_area, app, p);
    }
    if app.live_learn.drawer_open {
        draw_live_diff_overlay(frame, full_area, app, p);
    }
    if app.live_learn.models_overlay_open {
        draw_live_models_overlay(frame, full_area, app, p);
    }
    if app.help {
        draw_help(frame, full_area, app, p);
    }
    if app
        .snapshot_flash_until_ms
        .is_some_and(|until| app.now_ms <= until)
    {
        frame.render_widget(
            Block::default()
                .borders(ratatui::widgets::Borders::ALL)
                .border_style(Style::default().fg(p.green).add_modifier(Modifier::BOLD)),
            full_area,
        );
    }
    if app.help || app.visual_drawer || app.train_profile_overlay {
        *train_prompt_drawn = false;
    }
    // Reset every cell, including blank canvas cells, for a complete monochrome fallback.
    if app.no_color {
        for cell in &mut frame.buffer_mut().content {
            cell.set_fg(Color::Reset).set_bg(Color::Reset);
        }
    }
}

fn draw_cockpit(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &App,
    p: Palette,
    lut: &[[u8; 3]; 256],
    cache: &mut TranscriptViewportCache,
) {
    let tier = app.effective_tier();
    if tier == VisualTier::V0Stealth {
        let parts = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(3),
                Constraint::Length(3),
                Constraint::Min(5),
                Constraint::Length(3),
            ])
            .split(area);
        draw_header(frame, parts[0], app, p);
        draw_resource_band(frame, parts[1], app, p);
        draw_transcript(frame, parts[2], app, p, cache);
        draw_footer(frame, parts[3], app, p);
        return;
    }

    let waveform_height = if area.height >= 34 { 9 } else { 6 };
    let parts = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Length(3),
            Constraint::Length(waveform_height),
            Constraint::Min(5),
            Constraint::Length(3),
        ])
        .split(area);
    draw_header(frame, parts[0], app, p);
    draw_resource_band(frame, parts[1], app, p);

    let wide_waterfall = area.width >= 105 && area.height >= 28 && tier.wants_mel();
    if wide_waterfall {
        let stage = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
            .split(parts[2]);
        draw_signal(frame, stage[0], app, p);
        draw_waterfall(frame, stage[1], app, p, lut);
    } else {
        draw_signal(frame, parts[2], app, p);
    }

    if area.width >= 105 {
        let body = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([
                Constraint::Min(40),
                Constraint::Length(if area.width >= 150 { 36 } else { 31 }),
            ])
            .split(parts[3]);
        draw_transcript(frame, body[0], app, p, cache);
        if tier.wants_beam() && !app.beam.candidates.is_empty() && body[1].height >= 20 {
            let right = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Length(9), Constraint::Min(10)])
                .split(body[1]);
            draw_beam_compact(frame, right[0], app, p);
            draw_rail(frame, right[1], app, p, lut, !wide_waterfall);
        } else {
            draw_rail(frame, body[1], app, p, lut, !wide_waterfall);
        }
    } else if app.spectrum {
        let body = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Min(5), Constraint::Length(5)])
            .split(parts[3]);
        draw_transcript(frame, body[0], app, p, cache);
        draw_waterfall(frame, body[1], app, p, lut);
    } else {
        draw_transcript(frame, parts[3], app, p, cache);
    }
    draw_footer(frame, parts[4], app, p);
}

fn draw_inspector_view(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &App,
    p: Palette,
    lut: &[[u8; 3]; 256],
    cache: &mut TranscriptViewportCache,
) {
    let split = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(8),
            Constraint::Length(if area.height >= 30 { 7 } else { 4 }),
        ])
        .split(area);
    let (title, req_tier, desc) = match app.view {
        ViewMode::XRay => (
            " CONFORMER NEURAL X-RAY / F2 ",
            VisualTier::V3XRay,
            "Dynamic Model.arch Conformer spine, KV-cache ring, 9-phase profiler & 3s slow-mo.",
        ),
        ViewMode::Lens => (
            " 6-HEAD RoPE ATTENTION LENS / F3 ",
            VisualTier::V4Lens,
            "Live sliding-window attention matrix (-5.12s..0ms) with entropy (H) & peak lag.",
        ),
        _ => (
            " BEAM CANOPY & COMMIT THEATER / F4 ",
            VisualTier::V2Studio,
            "Live beam hypothesis competition, margin gate, trailing-blank fuse & commit diffs.",
        ),
    };
    if app.effective_tier() < req_tier {
        let msg = vec![
            Line::styled(
                format!(
                    " Requires {} or higher (current: {})",
                    req_tier,
                    app.governor.badge()
                ),
                Style::default().fg(p.yellow).add_modifier(Modifier::BOLD),
            ),
            Line::from(""),
            Line::styled(format!(" {desc}"), Style::default().fg(p.muted)),
            Line::from(""),
            Line::from(vec![
                Span::styled(" Press ", Style::default().fg(p.muted)),
                Span::styled(
                    format!("{}", req_tier.index()),
                    Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
                ),
                Span::styled(" or ", Style::default().fg(p.muted)),
                Span::styled(
                    "]",
                    Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
                ),
                Span::styled(" to raise Visuals, or ", Style::default().fg(p.muted)),
                Span::styled(
                    "F1",
                    Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
                ),
                Span::styled(" for Cockpit.", Style::default().fg(p.muted)),
            ]),
        ];
        frame.render_widget(
            Paragraph::new(msg)
                .block(p.block(title))
                .style(p.text())
                .wrap(Wrap { trim: false }),
            split[0],
        );
    } else {
        match app.view {
            ViewMode::XRay => draw_xray_view(frame, split[0], app, p, lut),
            ViewMode::Lens => draw_lens_view(frame, split[0], app, p, lut),
            ViewMode::Beam => draw_beam_view(frame, split[0], app, p),
            _ => draw_waterfall(frame, split[0], app, p, lut),
        }
    }
    draw_transcript(frame, split[1], app, p, cache);
}

fn state_color(app: &App, p: Palette) -> Color {
    match app.state {
        SourceState::Listening => p.green,
        SourceState::Paused | SourceState::Reconnecting | SourceState::Draining => p.yellow,
        SourceState::Finished => p.cyan,
        SourceState::Cancelled | SourceState::Failed => p.red,
    }
}

#[cfg(test)]
#[path = "render/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "render/inspector_tests.rs"]
mod inspector_tests;
