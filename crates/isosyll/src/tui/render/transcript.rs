//! Grapheme-aware transcript wrapping and revision rendering.

use std::collections::VecDeque;

use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use super::Palette;
use crate::tui::app::{App, Segment, TuiPhase};

fn sample_time(samples: u64) -> String {
    let tenths = samples / 1_600;
    format!(
        "{:02}:{:02}.{}",
        tenths / 600,
        (tenths / 10) % 60,
        tenths % 10
    )
}

/// Wrap styled spans at grapheme boundaries and terminal display columns.
pub(super) fn wrap_spans(spans: Vec<Span<'static>>, width: usize) -> Vec<Line<'static>> {
    let width = width.max(1);
    let mut lines = Vec::new();
    let mut current: Vec<Span<'static>> = Vec::new();
    let mut columns = 0;
    for span in spans {
        for grapheme in span.content.graphemes(true) {
            if grapheme == "\n" {
                lines.push(Line::from(std::mem::take(&mut current)));
                columns = 0;
                continue;
            }
            let grapheme_width = UnicodeWidthStr::width(grapheme);
            if columns > 0 && columns + grapheme_width > width {
                lines.push(Line::from(std::mem::take(&mut current)));
                columns = 0;
            }
            if grapheme_width <= width {
                if let Some(previous) = current
                    .last_mut()
                    .filter(|previous| previous.style == span.style)
                {
                    previous.content.to_mut().push_str(grapheme);
                } else {
                    current.push(Span::styled(grapheme.to_owned(), span.style));
                }
                columns += grapheme_width;
            }
        }
    }
    if !current.is_empty() || lines.is_empty() {
        lines.push(Line::from(current));
    }
    lines
}

fn row_lines(row: &Segment, width: usize, p: Palette) -> (Vec<Line<'static>>, usize) {
    let mut lines = Vec::new();
    let (status, color) = match row.phase {
        TuiPhase::Provisional => ("LIVE", p.magenta),
        TuiPhase::Pending => ("REFINING", p.yellow),
        TuiPhase::Final => ("FINAL", p.green),
        TuiPhase::Incomplete => ("INCOMPLETE", p.red),
    };
    let stable = row.stable_prefix_bytes.min(row.text.len());
    let stable_percent = if row.text.is_empty() {
        0
    } else {
        stable * 100 / row.text.len()
    };
    let time = format!(
        " {}–{}",
        sample_time(row.start_sample),
        sample_time(row.end_sample)
    );
    lines.extend(wrap_spans(
        vec![
            Span::styled(
                format!(" {status} "),
                Style::default().fg(color).add_modifier(Modifier::BOLD),
            ),
            Span::styled(time, Style::default().fg(p.muted)),
            Span::styled(
                format!("  ↺ {}", row.revisions),
                Style::default().fg(p.muted),
            ),
            Span::styled(
                if row.phase == TuiPhase::Provisional {
                    format!("  stability {stable_percent}%")
                } else {
                    String::new()
                },
                Style::default().fg(p.muted),
            ),
        ],
        width,
    ));
    let header_count = lines.len();
    let text_style = Style::default().fg(if row.phase == TuiPhase::Final {
        p.foreground
    } else {
        p.muted
    });
    let revision_style = Style::default().fg(if row.phase == TuiPhase::Incomplete {
        p.red
    } else {
        p.magenta
    });
    let text = if row.text.is_empty() {
        "(no words)"
    } else {
        &row.text
    };
    let split = if row.text.is_empty() {
        text.len()
    } else {
        stable
    };
    lines.extend(wrap_spans(
        vec![
            Span::raw(" "),
            Span::styled(text[..split].to_owned(), text_style),
            Span::styled(
                text[split..].to_owned(),
                if row.revisions > 0 || row.phase != TuiPhase::Final {
                    revision_style
                } else {
                    text_style
                },
            ),
        ],
        width,
    ));
    if !row.note.is_empty() {
        lines.extend(wrap_spans(
            vec![Span::styled(
                format!(" ! {}", row.note),
                Style::default().fg(p.red),
            )],
            width,
        ));
    }
    lines.push(Line::from(""));
    (lines, header_count)
}

#[derive(PartialEq, Eq)]
struct ViewportKey {
    epoch: u64,
    width: usize,
    height: usize,
    scroll: usize,
    follow: bool,
    no_color: bool,
    true_color: bool,
}

/// Only the visible styled lines are cached, never a styled copy of the full history.
#[derive(Default)]
pub(super) struct TranscriptViewportCache {
    key: Option<ViewportKey>,
    visible: Vec<Line<'static>>,
    headers: Vec<(usize, u64, u64)>,
    #[cfg(test)]
    builds: usize,
}

impl TranscriptViewportCache {
    fn lines(&mut self, app: &App, width: usize, height: usize, p: Palette) -> &[Line<'static>] {
        let key = ViewportKey {
            epoch: app.transcript_epoch,
            width,
            height,
            scroll: app.scroll,
            follow: app.follow,
            no_color: app.no_color,
            true_color: app.true_color,
        };
        let header_changed = self.headers.iter().any(|&(index, start, end)| {
            app.history.get(index).is_none_or(|row| {
                row.start_sample / 1_600 != start || row.end_sample / 1_600 != end
            })
        });
        if self.key.as_ref() != Some(&key) || header_changed {
            self.headers.clear();
            self.visible.clear();
            for (line, header_index) in viewport(app, width, height, p) {
                if let Some(index) = header_index {
                    if !self.headers.iter().any(|&(stored, _, _)| stored == index) {
                        let row = &app.history[index];
                        self.headers.push((
                            index,
                            row.start_sample / 1_600,
                            row.end_sample / 1_600,
                        ));
                    }
                }
                self.visible.push(line);
            }
            self.key = Some(key);
            #[cfg(test)]
            {
                self.builds += 1;
            }
        }
        &self.visible
    }
}

fn viewport(
    app: &App,
    width: usize,
    height: usize,
    p: Palette,
) -> Vec<(Line<'static>, Option<usize>)> {
    if height == 0 {
        return Vec::new();
    }
    if app.history.is_empty() {
        let lines = vec![
            Line::from(""),
            Line::styled("  Ready. Speak naturally.", Style::default().fg(p.cyan)),
            Line::styled(
                "  Committed text appears after a pause.",
                Style::default().fg(p.muted),
            ),
            Line::styled(
                "  Live text is provisional while refinement runs.",
                Style::default().fg(p.muted),
            ),
        ];
        let bottom = lines.len().saturating_sub(height);
        let start = if app.follow {
            bottom
        } else {
            bottom.saturating_sub(app.scroll)
        };
        return lines
            .into_iter()
            .skip(start)
            .take(height)
            .map(|line| (line, None))
            .collect();
    }
    let scroll = if app.follow { 0 } else { app.scroll };
    let mut skipped = 0;
    let mut visible = Vec::with_capacity(height);
    let mut top_fallback = VecDeque::with_capacity(height);
    'rows: for (index, row) in app.history.iter().enumerate().rev() {
        let (lines, header_count) = row_lines(row, width, p);
        for (line_index, line) in lines.into_iter().enumerate().rev() {
            let entry = (line, (line_index < header_count).then_some(index));
            if scroll > 0 {
                if top_fallback.len() == height {
                    top_fallback.pop_front();
                }
                top_fallback.push_back(entry.clone());
            }
            if skipped < scroll {
                skipped += 1;
                continue;
            }
            visible.push(entry);
            if visible.len() == height {
                break 'rows;
            }
        }
    }
    if visible.len() < height && scroll > 0 {
        visible = top_fallback.into_iter().collect();
    }
    visible.reverse();
    visible
}

pub(super) fn draw_transcript(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &App,
    p: Palette,
    cache: &mut TranscriptViewportCache,
) {
    let title = format!(
        " TRANSCRIPT  /  {}{} ",
        if app.follow { "FOLLOW" } else { "SCROLLED" },
        if app.evicted > 0 {
            format!("  /  {} older segments evicted", app.evicted)
        } else {
            String::new()
        }
    );
    let block = p.block(&title);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 || inner.width == 0 {
        return;
    }
    let visible = cache
        .lines(app, usize::from(inner.width), usize::from(inner.height), p)
        .to_vec();
    frame.render_widget(Paragraph::new(visible).style(p.text()), inner);
}

#[cfg(test)]
#[path = "viewport_tests.rs"]
mod tests;
