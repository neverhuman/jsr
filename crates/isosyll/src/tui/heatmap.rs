//! Perceptual OKLab per-word confidence heat map & newest-first sentence splitter.
#![forbid(unsafe_code)]

use std::fmt;
use std::str::FromStr;

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::Span;
use ultra_engine::WordConfidence;

use super::theme::{mix_oklab, rgb_to_xterm256, ColormapKind, Palette, ThemeKind};

/// Rendering mode for per-word acoustic+beam confidence color coding.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HeatMapMode {
    /// Perceptual OKLab crimson -> amber -> gold -> emerald -> cyan-mint ramp (default ON).
    #[default]
    Thermal,
    /// Tracks the active Observatory colormap LUT (`Inferno`, `Viridis`, `Plasma`, `Ocean`, `IceFire`).
    Colormap,
    /// Disabled: monochrome phase/revision styling only.
    Off,
}

impl HeatMapMode {
    pub fn next(self) -> Self {
        match self {
            Self::Thermal => Self::Colormap,
            Self::Colormap => Self::Off,
            Self::Off => Self::Thermal,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Thermal => "thermal",
            Self::Colormap => "colormap",
            Self::Off => "off",
        }
    }
}

impl fmt::Display for HeatMapMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

impl FromStr for HeatMapMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "thermal" | "on" | "true" => Ok(Self::Thermal),
            "colormap" | "lut" | "palette" => Ok(Self::Colormap),
            "off" | "false" | "none" => Ok(Self::Off),
            _ => Err(format!(
                "heatmap mode must be thermal|colormap|off (got '{value}')"
            )),
        }
    }
}

fn thermal_anchors(theme: ThemeKind) -> &'static [(f32, [u8; 3])] {
    match theme {
        // WCAG AA (>= 4.5:1) dark jewel tones on light Paper background [246, 248, 251].
        ThemeKind::Paper => &[
            (0.00, [184, 29, 56]),
            (0.55, [184, 86, 0]),
            (0.75, [138, 100, 0]),
            (0.90, [18, 116, 71]),
            (1.00, [9, 104, 115]),
        ],
        // Vivid OKLab perceptual anchors on dark themes (Obsidian, Ember, Phosphor, HighContrast).
        _ => &[
            (0.00, [255, 90, 110]),
            (0.55, [255, 158, 68]),
            (0.75, [246, 213, 92]),
            (0.90, [92, 224, 160]),
            (1.00, [110, 240, 232]),
        ],
    }
}

fn sample_anchors(anchors: &[(f32, [u8; 3])], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    let mut seg = 0;
    while seg + 2 < anchors.len() && t > anchors[seg + 1].0 {
        seg += 1;
    }
    let (t0, c0) = anchors[seg];
    let (t1, c1) = anchors[seg + 1];
    let local = ((t - t0) / (t1 - t0).max(1e-6)).clamp(0.0, 1.0);
    mix_oklab(c0, c1, local)
}

fn to_color(rgb: [u8; 3], p: Palette) -> Color {
    if p.no_color {
        Color::Reset
    } else if p.true_color {
        Color::Rgb(rgb[0], rgb[1], rgb[2])
    } else {
        Color::Indexed(rgb_to_xterm256(rgb))
    }
}

/// Resolve foreground style for a single word confidence `conf` in `[0.0, 1.0]`.
pub fn confidence_style(
    conf: f32,
    mode: HeatMapMode,
    theme: ThemeKind,
    colormap: ColormapKind,
    p: Palette,
    bold: bool,
) -> Style {
    if p.no_color || mode == HeatMapMode::Off {
        return if bold {
            Style::default().add_modifier(Modifier::BOLD)
        } else {
            Style::default()
        };
    }
    let c = if conf.is_finite() {
        conf.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let fg = match mode {
        HeatMapMode::Thermal => {
            if theme == ThemeKind::HighContrast {
                if c < 0.45 {
                    p.red
                } else if c < 0.72 {
                    p.yellow
                } else if c < 0.88 {
                    p.green
                } else {
                    p.cyan
                }
            } else {
                to_color(sample_anchors(thermal_anchors(theme), c), p)
            }
        }
        HeatMapMode::Colormap => {
            let lut = colormap.build_lut();
            let idx = ((0.30 + 0.70 * c) * 255.0).round() as usize;
            let mut rgb = lut[idx.min(255)];
            if theme == ThemeKind::Paper {
                rgb = mix_oklab(rgb, [18, 26, 38], 0.48);
            }
            to_color(rgb, p)
        }
        HeatMapMode::Off => return Style::default(),
    };
    let mut style = Style::default().fg(fg);
    if bold {
        style = style.add_modifier(Modifier::BOLD);
    }
    if c < 0.45 {
        style = style.add_modifier(Modifier::UNDERLINED);
    }
    style
}

fn is_abbreviation(segment: &str) -> bool {
    let last = segment
        .split_whitespace()
        .last()
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(
        last.as_str(),
        "dr." | "mr." | "mrs." | "ms." | "st." | "jr." | "sr." | "vs." | "e.g." | "i.e."
    )
}

/// Split `text` into `(first_word_index, sentence_slice)` ordered **newest sentence first**.
/// Single-sentence utterances return `vec![(0, text)]` without altering text.
pub fn split_sentences_newest_first(text: &str) -> Vec<(usize, &str)> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let mut pieces: Vec<&str> = Vec::new();
    let mut start = 0usize;
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if matches!(b, b'.' | b'?' | b'!') {
            let mut end = i + 1;
            while end < bytes.len() && matches!(bytes[end], b'"' | b'\'' | b')' | b']') {
                end += 1;
            }
            if end < bytes.len() && bytes[end].is_ascii_whitespace() {
                let candidate = trimmed[start..end].trim();
                let abbrev = b == b'.' && is_abbreviation(candidate);
                if !candidate.is_empty() && !abbrev {
                    pieces.push(candidate);
                    let mut next = end;
                    while next < bytes.len() && bytes[next].is_ascii_whitespace() {
                        next += 1;
                    }
                    start = next;
                    i = next;
                    continue;
                }
            }
        }
        i += 1;
    }
    let tail = trimmed[start..].trim();
    if !tail.is_empty() {
        pieces.push(tail);
    }
    let mut indexed = Vec::with_capacity(pieces.len());
    let mut word_cursor = 0usize;
    for p in pieces {
        let wc = p.split_whitespace().count();
        indexed.push((word_cursor, p));
        word_cursor += wc;
    }
    indexed.reverse();
    indexed
}

fn clean_word(raw: &str) -> String {
    raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
        .to_ascii_lowercase()
}

/// Render `text` as individually styled word spans using real per-word confidences.
#[allow(clippy::too_many_arguments)]
pub fn build_confidence_spans(
    text: &str,
    words: &[WordConfidence],
    word_offset: usize,
    mode: HeatMapMode,
    theme: ThemeKind,
    colormap: ColormapKind,
    p: Palette,
    fallback_style: Style,
    bold: bool,
) -> Vec<Span<'static>> {
    if words.is_empty() || mode == HeatMapMode::Off || p.no_color {
        return vec![Span::styled(text.to_owned(), fallback_style)];
    }
    let mut spans = Vec::new();
    let mut cursor = word_offset;
    let mut idx = 0usize;
    let len = text.len();
    while idx < len {
        let rest = &text[idx..];
        let ws_len = rest
            .char_indices()
            .take_while(|(_, ch)| ch.is_whitespace())
            .last()
            .map_or(0, |(pos, ch)| pos + ch.len_utf8());
        if ws_len > 0 {
            spans.push(Span::styled(rest[..ws_len].to_owned(), fallback_style));
            idx += ws_len;
            continue;
        }
        let word_len = rest
            .char_indices()
            .take_while(|(_, ch)| !ch.is_whitespace())
            .last()
            .map_or(rest.len(), |(pos, ch)| pos + ch.len_utf8());
        let token = &rest[..word_len];
        let key = clean_word(token);
        let conf = find_word_confidence(words, &mut cursor, &key);
        let style = match conf {
            Some(score) => confidence_style(score, mode, theme, colormap, p, bold),
            None => fallback_style,
        };
        spans.push(Span::styled(token.to_owned(), style));
        idx += word_len;
    }
    spans
}

fn find_word_confidence(words: &[WordConfidence], cursor: &mut usize, key: &str) -> Option<f32> {
    if words.is_empty() {
        return None;
    }
    let start = (*cursor).min(words.len());
    let end = (start + 3).min(words.len());
    if !key.is_empty() {
        for (pos, entry) in words.iter().enumerate().take(end).skip(start) {
            if clean_word(&entry.word) == key {
                *cursor = pos + 1;
                return Some(entry.confidence);
            }
        }
    }
    if start < words.len() {
        let score = words[start].confidence;
        *cursor = start + 1;
        Some(score)
    } else {
        words.last().map(|w| w.confidence)
    }
}

/// Compact confidence heat-map legend swatches for the `TRANSCRIPT` border title.
pub fn confidence_legend_spans(
    mode: HeatMapMode,
    theme: ThemeKind,
    colormap: ColormapKind,
    p: Palette,
) -> Vec<Span<'static>> {
    if mode == HeatMapMode::Off {
        return Vec::new();
    }
    let muted = if p.no_color {
        Style::default()
    } else {
        Style::default().fg(p.muted)
    };
    vec![
        Span::styled("  CONF [", muted),
        Span::styled("■", confidence_style(0.25, mode, theme, colormap, p, false)),
        Span::styled(" low ", muted),
        Span::styled("■", confidence_style(0.68, mode, theme, colormap, p, false)),
        Span::styled(" mid ", muted),
        Span::styled("■", confidence_style(0.96, mode, theme, colormap, p, false)),
        Span::styled(" high] ", muted),
    ]
}

#[cfg(test)]
#[path = "heatmap_tests.rs"]
mod tests;
