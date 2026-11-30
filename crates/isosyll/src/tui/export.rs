//! Deterministic vector SVG snapshot export (`S` key) from any `ratatui::Buffer` (0600 private).
#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs::OpenOptions;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use ratatui::buffer::Buffer;
use ratatui::style::Color;

/// Render a `ratatui::Buffer` into a crisp, self-contained vector SVG string.
pub fn buffer_to_svg(buffer: &Buffer) -> String {
    const CELL_W: u32 = 9;
    const CELL_H: u32 = 18;
    const PAD: u32 = 12;
    let w = u32::from(buffer.area.width) * CELL_W + PAD * 2;
    let h = u32::from(buffer.area.height) * CELL_H + PAD * 2;

    let mut out = String::with_capacity(
        usize::from(buffer.area.width) * usize::from(buffer.area.height) * 48,
    );
    let _ = writeln!(
        out,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">"#
    );
    let _ = writeln!(out, r##"<rect width="{w}" height="{h}" fill="#090e18"/>"##);
    let _ = writeln!(
        out,
        r#"<g font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,monospace" font-size="14">"#
    );

    for y in buffer.area.y..buffer.area.bottom() {
        let py = PAD + u32::from(y - buffer.area.y) * CELL_H;
        for x in buffer.area.x..buffer.area.right() {
            let cell = &buffer[(x, y)];
            let px = PAD + u32::from(x - buffer.area.x) * CELL_W;
            if let Some(bg) = color_hex(cell.bg) {
                let _ = writeln!(
                    out,
                    r#"<rect x="{px}" y="{py}" width="{CELL_W}" height="{CELL_H}" fill="{bg}"/>"#
                );
            }
            let sym = cell.symbol();
            if sym.is_empty() || sym == " " {
                continue;
            }
            let fg = color_hex(cell.fg).unwrap_or_else(|| "#eaf2f8".to_owned());
            let _ = writeln!(
                out,
                r#"<text x="{px}" y="{}" fill="{fg}">{}</text>"#,
                py + 14,
                xml_escape(sym)
            );
        }
    }
    out.push_str("</g>\n</svg>\n");
    out
}

/// Write a private (`0600`) timestamped SVG snapshot into the default state/snapshot directory.
pub fn save_svg_snapshot(buffer: &Buffer) -> Result<PathBuf, String> {
    let dir = snapshot_dir()?;
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let path = dir.join(format!("isosyll-snapshot-{stamp}.svg"));
    write_private(&path, buffer_to_svg(buffer).as_bytes())?;
    Ok(path)
}

fn snapshot_dir() -> Result<PathBuf, String> {
    if let Some(state) = std::env::var_os("XDG_STATE_HOME").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(state).join("isosyll").join("snapshots"));
    }
    let home = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .ok_or_else(|| "HOME is not set".to_owned())?;
    Ok(PathBuf::from(home)
        .join(".local")
        .join("state")
        .join("isosyll")
        .join("snapshots"))
}

fn write_private(path: &Path, bytes: &[u8]) -> Result<(), String> {
    #[cfg(unix)]
    use std::os::unix::fs::OpenOptionsExt;

    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    opts.mode(0o600);
    let mut file = opts
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    file.write_all(bytes)
        .and_then(|()| file.flush())
        .map_err(|e| format!("{}: {e}", path.display()))
}

fn color_hex(color: Color) -> Option<String> {
    match color {
        Color::Rgb(r, g, b) => Some(format!("#{r:02x}{g:02x}{b:02x}")),
        Color::Indexed(idx) => {
            let [r, g, b] = xterm256_to_rgb(idx);
            Some(format!("#{r:02x}{g:02x}{b:02x}"))
        }
        Color::Reset => None,
        _ => Some("#eaf2f8".to_owned()),
    }
}

fn xterm256_to_rgb(idx: u8) -> [u8; 3] {
    if idx < 16 {
        return [200, 210, 220];
    }
    if idx >= 232 {
        let v = 8 + (idx - 232) * 10;
        return [v, v, v];
    }
    let levels = [0u8, 95, 135, 175, 215, 255];
    let n = idx - 16;
    [
        levels[(n / 36) as usize],
        levels[((n % 36) / 6) as usize],
        levels[(n % 6) as usize],
    ]
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::layout::Rect;
    use ratatui::style::Style;

    #[test]
    fn buffer_to_svg_emits_valid_escaped_svg_cells() {
        let mut buf = Buffer::empty(Rect::new(0, 0, 8, 2));
        buf.set_string(
            0,
            0,
            "A<B>&▀",
            Style::default()
                .fg(Color::Rgb(73, 216, 232))
                .bg(Color::Rgb(9, 14, 24)),
        );
        let svg = buffer_to_svg(&buf);
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("#49d8e8"));
        assert!(svg.contains("#090e18"));
        assert!(svg.contains("&lt;"));
        assert!(svg.contains("&amp;"));
        assert!(svg.contains("▀"));
        assert!(svg.trim_end().ends_with("</svg>"));
    }
}
