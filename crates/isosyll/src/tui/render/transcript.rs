//! Grapheme-aware transcript wrapping and revision rendering.

use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use super::Palette;
use crate::tui::app::{App, TuiPhase};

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
    let mut current = Vec::new();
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
                current.push(Span::styled(grapheme.to_owned(), span.style));
                columns += grapheme_width;
            }
        }
    }
    if !current.is_empty() || lines.is_empty() {
        lines.push(Line::from(current));
    }
    lines
}

fn transcript_lines(app: &App, width: usize, p: Palette) -> Vec<Line<'static>> {
    if app.history.is_empty() {
        return vec![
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
    }
    let mut lines = Vec::new();
    for row in &app.history {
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
    }
    lines
}

pub(super) fn draw_transcript(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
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
    let lines = transcript_lines(app, usize::from(inner.width), p);
    let bottom = lines.len().saturating_sub(usize::from(inner.height));
    let start = if app.follow {
        bottom
    } else {
        bottom.saturating_sub(app.scroll)
    };
    let visible: Vec<_> = lines
        .into_iter()
        .skip(start)
        .take(usize::from(inner.height))
        .collect();
    frame.render_widget(Paragraph::new(visible).style(p.text()), inner);
}
