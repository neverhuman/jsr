//! Grapheme-aware transcript wrapping and revision rendering.

use std::collections::VecDeque;

use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use super::live_diff::segment_live_badge;
use super::Palette;
use crate::tui::app::{App, Segment, TuiPhase};
use crate::tui::heatmap::{
    build_confidence_spans, confidence_legend_spans, split_sentences_newest_first, HeatMapMode,
};
use crate::tui::theme::{ColormapKind, ThemeKind};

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

fn row_header(
    row: &Segment,
    is_latest: bool,
    width: usize,
    app: &App,
    p: Palette,
) -> Vec<Line<'static>> {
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
    let badge = if is_latest {
        format!(" ▶ {status} ")
    } else {
        format!(" {status} ")
    };
    let mut spans = vec![
        Span::styled(
            badge,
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
    ];
    if row.phase == TuiPhase::Final {
        if let Some(chip) = segment_live_badge(app, row.id, p) {
            spans.push(chip);
        }
    }
    lines.extend(wrap_spans(spans, width));
    lines
}

fn row_lines(
    row: &Segment,
    is_latest: bool,
    width: usize,
    app: &App,
    p: Palette,
) -> (Vec<Line<'static>>, usize) {
    let mut lines = row_header(row, is_latest, width, app, p);
    let stable = row.stable_prefix_bytes.min(row.text.len());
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
    let use_heatmap = !row.text.is_empty()
        && !row.words.is_empty()
        && app.heatmap_mode != HeatMapMode::Off
        && !p.no_color;
    let sentences = if row.text.is_empty() {
        vec![(0, text)]
    } else {
        split_sentences_newest_first(text)
    };
    if sentences.len() > 1 {
        for (word_offset, sentence) in sentences {
            let mut spans = vec![Span::raw(" ")];
            if use_heatmap {
                spans.extend(build_confidence_spans(
                    sentence,
                    &row.words,
                    word_offset,
                    app.heatmap_mode,
                    app.theme,
                    app.colormap,
                    p,
                    text_style,
                    is_latest,
                ));
            } else {
                spans.push(Span::styled(sentence.to_owned(), text_style));
            }
            lines.extend(wrap_spans(spans, width));
        }
    } else if use_heatmap {
        let mut spans = vec![Span::raw(" ")];
        spans.extend(build_confidence_spans(
            text,
            &row.words,
            0,
            app.heatmap_mode,
            app.theme,
            app.colormap,
            p,
            text_style,
            is_latest,
        ));
        lines.extend(wrap_spans(spans, width));
    } else {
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
    }
    if app.show_phonemes && !row.phones.is_empty() {
        let ph_style = Style::default().fg(p.cyan);
        lines.extend(wrap_spans(
            vec![
                Span::styled(" /", Style::default().fg(p.muted)),
                Span::styled(row.phones.clone(), ph_style),
                Span::styled("/", Style::default().fg(p.muted)),
            ],
            width,
        ));
    }
    if !row.note.is_empty() {
        lines.extend(wrap_spans(
            vec![Span::styled(
                format!(" ! {}", row.note),
                Style::default().fg(p.red),
            )],
            width,
        ));
    }
    if is_latest && app.history.len() > 1 && width >= 12 {
        let rule_len = width.saturating_sub(2).min(64);
        lines.push(Line::styled(
            format!(" {}", "─".repeat(rule_len)),
            Style::default().fg(p.border),
        ));
    } else {
        lines.push(Line::from(""));
    }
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
    theme: ThemeKind,
    colormap: ColormapKind,
    heatmap_mode: HeatMapMode,
    show_phonemes: bool,
}

#[derive(Clone, Copy)]
struct HeaderStamp {
    screen_line: usize,
    row: usize,
    is_latest: bool,
    header_line: usize,
    header_count: usize,
    start: u64,
    end: u64,
}

/// Only visible styled lines are retained; header clocks do not rewrap text.
#[derive(Default)]
pub(super) struct TranscriptViewportCache {
    key: Option<ViewportKey>,
    visible: Vec<Line<'static>>,
    headers: Vec<HeaderStamp>,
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
            theme: app.theme,
            colormap: app.colormap,
            heatmap_mode: app.heatmap_mode,
            show_phonemes: app.show_phonemes,
        };
        if self.key.as_ref() != Some(&key) || !self.refresh_headers(app, width, p) {
            if self
                .key
                .as_ref()
                .is_none_or(|old| old.width != width || old.height != height)
            {
                app.cache_transcript_scroll_limit(None);
            }
            self.headers.clear();
            self.visible.clear();
            for (screen_line, (line, header)) in
                viewport(app, width, height, p).into_iter().enumerate()
            {
                if let Some((row, is_latest, header_line, header_count)) = header {
                    self.headers.push(HeaderStamp {
                        screen_line,
                        row,
                        is_latest,
                        header_line,
                        header_count,
                        start: app.history[row].start_sample / 1_600,
                        end: app.history[row].end_sample / 1_600,
                    });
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

    /// Clock-only header changes update visible headers without wrapping transcript bodies.
    fn refresh_headers(&mut self, app: &App, width: usize, p: Palette) -> bool {
        for index in 0..self.headers.len() {
            let stamp = self.headers[index];
            let Some(row) = app.history.get(stamp.row) else {
                return false;
            };
            if row.start_sample / 1_600 == stamp.start && row.end_sample / 1_600 == stamp.end {
                continue;
            }
            let lines = row_header(row, stamp.is_latest, width, app, p);
            if lines.len() != stamp.header_count {
                app.cache_transcript_scroll_limit(None);
                return false;
            }
            for header in self
                .headers
                .iter_mut()
                .filter(|header| header.row == stamp.row)
            {
                self.visible[header.screen_line] = lines[header.header_line].clone();
                header.start = row.start_sample / 1_600;
                header.end = row.end_sample / 1_600;
            }
        }
        true
    }
}

type ViewportLine = (Line<'static>, Option<(usize, bool, usize, usize)>);

fn viewport(app: &App, width: usize, height: usize, p: Palette) -> Vec<ViewportLine> {
    if height == 0 {
        return Vec::new();
    }
    if app.history.is_empty() {
        app.cache_transcript_scroll_limit(Some(0));
        return vec![
            Line::styled("  Ready. Speak naturally.", Style::default().fg(p.cyan)),
            Line::styled(
                "  Committed text appears after a pause.",
                Style::default().fg(p.muted),
            ),
            Line::styled(
                "  Live text is provisional while refinement runs.",
                Style::default().fg(p.muted),
            ),
        ]
        .into_iter()
        .take(height)
        .map(|line| (line, None))
        .collect();
    }
    let scroll = if app.follow {
        0
    } else {
        app.scroll
            .min(app.transcript_scroll_limit().unwrap_or(usize::MAX))
    };
    let mut seen = 0_usize;
    let mut visible = Vec::with_capacity(height);
    let mut tail = VecDeque::with_capacity(height);
    let mut complete = true;
    let mut first_emitted = false;
    'rows: for (index, row) in app.history.iter().enumerate().rev() {
        if row.phase == TuiPhase::Final && row.text.trim().is_empty() {
            continue;
        }
        let is_latest = !first_emitted;
        first_emitted = true;
        let (lines, header_count) = row_lines(row, is_latest, width, app, p);
        let count = lines.len();
        for (line_index, line) in lines.into_iter().enumerate() {
            let entry = (
                line,
                (line_index < header_count).then_some((index, is_latest, line_index, header_count)),
            );
            if scroll > 0 {
                if tail.len() == height {
                    tail.pop_front();
                }
                tail.push_back(entry.clone());
            }
            if seen >= scroll {
                visible.push(entry);
            }
            seen += 1;
            if visible.len() == height {
                complete = index == 0 && line_index + 1 == count;
                break 'rows;
            }
        }
    }
    if complete {
        let limit = seen.saturating_sub(height);
        app.cache_transcript_scroll_limit(Some(limit));
        if visible.len() < height && scroll > limit {
            visible = tail.into_iter().collect();
        }
    }
    visible
}

pub(super) fn draw_transcript(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &App,
    p: Palette,
    cache: &mut TranscriptViewportCache,
) {
    let title_str = format!(
        " TRANSCRIPT  /  {}{} ",
        if app.follow {
            "NEWEST FIRST"
        } else {
            "SCROLLED / OLDER"
        },
        if app.evicted > 0 {
            format!("  /  {} older segments evicted", app.evicted)
        } else {
            String::new()
        }
    );
    let mut title_spans = vec![Span::raw(title_str)];
    if area.width >= 76 {
        title_spans.extend(confidence_legend_spans(
            app.heatmap_mode,
            app.theme,
            app.colormap,
            p,
        ));
    }
    let block = p.block("").title(Line::from(title_spans));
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
