//! Responsive transcript-first rendering with Unicode-aware display wrapping.

use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Color, Style};
use ratatui::widgets::{Block, Borders};
use ratatui::Frame;

use super::app::{App, SourceState};
mod panels;
mod resources;
mod transcript;

use panels::{
    draw_footer, draw_header, draw_help, draw_rail, draw_signal, draw_tiny, draw_waterfall,
};
use resources::{draw_resource_band, draw_resource_history, ResourceChartCache};
use transcript::{draw_transcript, TranscriptViewportCache};

#[derive(Clone, Copy)]
struct Palette {
    background: Color,
    foreground: Color,
    muted: Color,
    cyan: Color,
    magenta: Color,
    green: Color,
    yellow: Color,
    red: Color,
    border: Color,
}

impl Palette {
    fn for_app(app: &App) -> Self {
        if app.no_color {
            return Self {
                background: Color::Reset,
                foreground: Color::Reset,
                muted: Color::Reset,
                cyan: Color::Reset,
                magenta: Color::Reset,
                green: Color::Reset,
                yellow: Color::Reset,
                red: Color::Reset,
                border: Color::Reset,
            };
        }
        if app.true_color {
            Self {
                background: Color::Rgb(9, 15, 26),
                foreground: Color::Rgb(227, 237, 246),
                muted: Color::Rgb(119, 143, 166),
                cyan: Color::Rgb(68, 224, 244),
                magenta: Color::Rgb(218, 134, 255),
                green: Color::Rgb(139, 230, 180),
                yellow: Color::Rgb(249, 206, 115),
                red: Color::Rgb(255, 121, 143),
                border: Color::Rgb(37, 56, 78),
            }
        } else {
            Self {
                background: Color::Indexed(233),
                foreground: Color::Indexed(255),
                muted: Color::Indexed(245),
                cyan: Color::Indexed(51),
                magenta: Color::Indexed(177),
                green: Color::Indexed(120),
                yellow: Color::Indexed(222),
                red: Color::Indexed(210),
                border: Color::Indexed(238),
            }
        }
    }

    fn text(self) -> Style {
        Style::default().fg(self.foreground).bg(self.background)
    }

    fn block(self, title: &str) -> Block<'_> {
        Block::default()
            .title(title)
            .borders(Borders::ALL)
            .border_style(Style::default().fg(self.border))
            .style(self.text())
    }
}

#[derive(Default)]
pub struct Renderer {
    transcript: TranscriptViewportCache,
    resources: ResourceChartCache,
}

impl Renderer {
    pub fn draw(&mut self, frame: &mut Frame<'_>, app: &App) {
        draw_frame(frame, app, &mut self.transcript, &mut self.resources);
    }
}

#[cfg(test)]
fn draw(frame: &mut Frame<'_>, app: &App) {
    Renderer::default().draw(frame, app);
}

fn draw_frame(
    frame: &mut Frame<'_>,
    app: &App,
    cache: &mut TranscriptViewportCache,
    resource_cache: &mut ResourceChartCache,
) {
    let p = Palette::for_app(app);
    let area = frame.area();
    frame.render_widget(Block::default().style(p.text()), area);
    if area.width == 0 || area.height == 0 {
        return;
    }
    if area.width < 50 || area.height < 14 {
        draw_tiny(frame, area, app, p, cache);
    } else if app.resource_history {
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
    } else {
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
        draw_signal(frame, parts[2], app, p);
        if area.width >= 105 {
            let body = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([
                    Constraint::Min(40),
                    Constraint::Length(if area.width >= 150 { 35 } else { 30 }),
                ])
                .split(parts[3]);
            draw_transcript(frame, body[0], app, p, cache);
            draw_rail(frame, body[1], app, p);
        } else {
            if app.spectrum {
                let body = Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([Constraint::Min(5), Constraint::Length(5)])
                    .split(parts[3]);
                draw_transcript(frame, body[0], app, p, cache);
                draw_waterfall(frame, body[1], app, p);
            } else {
                draw_transcript(frame, parts[3], app, p, cache);
            }
        }
        draw_footer(frame, parts[4], app, p);
    }
    if app.help {
        draw_help(frame, area, app, p);
    }
    // Reset every cell, including blank canvas cells, for a complete monochrome fallback.
    if app.no_color {
        for cell in &mut frame.buffer_mut().content {
            cell.set_fg(Color::Reset).set_bg(Color::Reset);
        }
    }
}

fn state_color(app: &App, p: Palette) -> Color {
    match app.state {
        SourceState::Listening => p.green,
        SourceState::Paused | SourceState::Draining => p.yellow,
        SourceState::Finished => p.cyan,
        SourceState::Cancelled | SourceState::Failed => p.red,
    }
}

#[cfg(test)]
#[path = "render/tests.rs"]
mod tests;
