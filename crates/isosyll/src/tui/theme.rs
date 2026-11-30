//! Perceptual OKLab color system, 5 WCAG-verified themes, and 5 monotone 256-entry LUT colormaps.
#![forbid(unsafe_code)]

use std::fmt;
use std::str::FromStr;

use ratatui::style::{Color, Style};
use ratatui::widgets::{Block, Borders};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ThemeKind {
    #[default]
    Obsidian,
    Ember,
    Phosphor,
    Paper,
    HighContrast,
}

impl ThemeKind {
    pub const ALL: [Self; 5] = [
        Self::Obsidian,
        Self::Ember,
        Self::Phosphor,
        Self::Paper,
        Self::HighContrast,
    ];

    pub fn next(self) -> Self {
        let idx = Self::ALL.iter().position(|&t| t == self).unwrap_or(0);
        Self::ALL[(idx + 1) % Self::ALL.len()]
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Obsidian => "obsidian",
            Self::Ember => "ember",
            Self::Phosphor => "phosphor",
            Self::Paper => "paper",
            Self::HighContrast => "high-contrast",
        }
    }
}

impl fmt::Display for ThemeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

impl FromStr for ThemeKind {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "obsidian" | "default" => Ok(Self::Obsidian),
            "ember" => Ok(Self::Ember),
            "phosphor" | "crt" => Ok(Self::Phosphor),
            "paper" | "light" => Ok(Self::Paper),
            "high-contrast" | "hc" | "contrast" => Ok(Self::HighContrast),
            _ => Err(format!(
                "--theme must be obsidian|ember|phosphor|paper|high-contrast (got '{value}')"
            )),
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColormapKind {
    #[default]
    Inferno,
    Viridis,
    Plasma,
    Ocean,
    IceFire,
}

impl ColormapKind {
    pub const ALL: [Self; 5] = [
        Self::Inferno,
        Self::Viridis,
        Self::Plasma,
        Self::Ocean,
        Self::IceFire,
    ];

    pub fn next(self) -> Self {
        let idx = Self::ALL.iter().position(|&c| c == self).unwrap_or(0);
        Self::ALL[(idx + 1) % Self::ALL.len()]
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Inferno => "inferno",
            Self::Viridis => "viridis",
            Self::Plasma => "plasma",
            Self::Ocean => "ocean",
            Self::IceFire => "icefire",
        }
    }

    fn anchors(self) -> &'static [(f32, [u8; 3])] {
        match self {
            Self::Inferno => &[
                (0.00, [10, 12, 22]),
                (0.25, [72, 16, 102]),
                (0.50, [178, 52, 92]),
                (0.75, [242, 134, 34]),
                (1.00, [252, 246, 178]),
            ],
            Self::Viridis => &[
                (0.00, [18, 12, 42]),
                (0.25, [59, 82, 139]),
                (0.50, [33, 145, 140]),
                (0.75, [94, 201, 98]),
                (1.00, [253, 231, 37]),
            ],
            Self::Plasma => &[
                (0.00, [14, 10, 56]),
                (0.25, [110, 18, 160]),
                (0.50, [198, 66, 122]),
                (0.75, [245, 142, 62]),
                (1.00, [244, 248, 130]),
            ],
            Self::Ocean => &[
                (0.00, [8, 14, 24]),
                (0.28, [12, 64, 92]),
                (0.58, [25, 152, 150]),
                (0.82, [102, 224, 198]),
                (1.00, [238, 252, 246]),
            ],
            Self::IceFire => &[
                (0.00, [10, 14, 26]),
                (0.28, [36, 98, 186]),
                (0.55, [86, 196, 228]),
                (0.80, [252, 158, 66]),
                (1.00, [255, 244, 214]),
            ],
        }
    }

    pub fn build_lut(self) -> [[u8; 3]; 256] {
        let anchors = self.anchors();
        let mut lut = [[0u8; 3]; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            let t = i as f32 / 255.0;
            let mut seg = 0;
            while seg + 2 < anchors.len() && t > anchors[seg + 1].0 {
                seg += 1;
            }
            let (t0, c0) = anchors[seg];
            let (t1, c1) = anchors[seg + 1];
            let local = ((t - t0) / (t1 - t0).max(1e-6)).clamp(0.0, 1.0);
            *slot = mix_oklab(c0, c1, local);
        }
        lut
    }
}

impl fmt::Display for ColormapKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

impl FromStr for ColormapKind {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "inferno" => Ok(Self::Inferno),
            "viridis" => Ok(Self::Viridis),
            "plasma" => Ok(Self::Plasma),
            "ocean" => Ok(Self::Ocean),
            "icefire" | "ice-fire" => Ok(Self::IceFire),
            _ => Err(format!(
                "--colormap must be inferno|viridis|plasma|ocean|icefire (got '{value}')"
            )),
        }
    }
}

/// Complete resolved palette for the current terminal color depth and theme.
#[derive(Clone, Copy)]
pub struct Palette {
    pub background: Color,
    pub surface: Color,
    pub foreground: Color,
    pub muted: Color,
    pub cyan: Color,
    pub magenta: Color,
    pub green: Color,
    pub yellow: Color,
    pub red: Color,
    pub lavender: Color,
    pub border: Color,
    pub no_color: bool,
    pub true_color: bool,
}

#[derive(Clone, Copy)]
struct RgbPalette {
    bg: [u8; 3],
    surface: [u8; 3],
    fg: [u8; 3],
    muted: [u8; 3],
    cyan: [u8; 3],
    magenta: [u8; 3],
    green: [u8; 3],
    yellow: [u8; 3],
    red: [u8; 3],
    lavender: [u8; 3],
    border: [u8; 3],
}

fn rgb_spec(theme: ThemeKind) -> RgbPalette {
    match theme {
        ThemeKind::Obsidian => RgbPalette {
            bg: [9, 14, 24],
            surface: [16, 24, 38],
            fg: [234, 242, 248],
            muted: [148, 170, 192],
            cyan: [73, 216, 232],
            magenta: [216, 138, 255],
            green: [122, 232, 178],
            yellow: [248, 202, 108],
            red: [255, 122, 144],
            lavender: [185, 166, 255],
            border: [44, 66, 92],
        },
        ThemeKind::Ember => RgbPalette {
            bg: [11, 13, 20],
            surface: [18, 22, 32],
            fg: [242, 246, 250],
            muted: [152, 168, 186],
            cyan: [25, 196, 182],
            magenta: [255, 138, 66],
            green: [96, 224, 152],
            yellow: [255, 196, 74],
            red: [255, 108, 118],
            lavender: [182, 146, 255],
            border: [48, 64, 84],
        },
        ThemeKind::Phosphor => RgbPalette {
            bg: [6, 15, 10],
            surface: [11, 24, 16],
            fg: [198, 252, 210],
            muted: [118, 184, 136],
            cyan: [98, 242, 162],
            magenta: [228, 212, 110],
            green: [74, 234, 128],
            yellow: [244, 216, 96],
            red: [255, 132, 112],
            lavender: [154, 234, 186],
            border: [34, 78, 52],
        },
        ThemeKind::Paper => RgbPalette {
            bg: [246, 248, 251],
            surface: [235, 240, 246],
            fg: [18, 26, 38],
            muted: [74, 92, 112],
            cyan: [0, 109, 132],
            magenta: [138, 42, 156],
            green: [18, 118, 72],
            yellow: [156, 96, 0],
            red: [186, 36, 56],
            lavender: [92, 68, 168],
            border: [176, 190, 206],
        },
        ThemeKind::HighContrast => RgbPalette {
            bg: [0, 0, 0],
            surface: [16, 16, 16],
            fg: [255, 255, 255],
            muted: [196, 206, 216],
            cyan: [80, 244, 255],
            magenta: [255, 140, 255],
            green: [96, 255, 156],
            yellow: [255, 232, 82],
            red: [255, 112, 112],
            lavender: [204, 182, 255],
            border: [132, 144, 160],
        },
    }
}

impl Palette {
    pub fn for_app(app: &crate::tui::app::App) -> Self {
        Self::resolve(app.theme, app.no_color, app.true_color)
    }

    pub fn resolve(theme: ThemeKind, no_color: bool, true_color: bool) -> Self {
        if no_color {
            return Self {
                background: Color::Reset,
                surface: Color::Reset,
                foreground: Color::Reset,
                muted: Color::Reset,
                cyan: Color::Reset,
                magenta: Color::Reset,
                green: Color::Reset,
                yellow: Color::Reset,
                red: Color::Reset,
                lavender: Color::Reset,
                border: Color::Reset,
                no_color: true,
                true_color: false,
            };
        }
        let s = rgb_spec(theme);
        let map = |rgb: [u8; 3]| -> Color {
            if true_color {
                Color::Rgb(rgb[0], rgb[1], rgb[2])
            } else {
                Color::Indexed(rgb_to_xterm256(rgb))
            }
        };
        Self {
            background: map(s.bg),
            surface: map(s.surface),
            foreground: map(s.fg),
            muted: map(s.muted),
            cyan: map(s.cyan),
            magenta: map(s.magenta),
            green: map(s.green),
            yellow: map(s.yellow),
            red: map(s.red),
            lavender: map(s.lavender),
            border: map(s.border),
            no_color: false,
            true_color,
        }
    }

    pub fn text(self) -> Style {
        Style::default().fg(self.foreground).bg(self.background)
    }

    pub fn block(self, title: &str) -> Block<'_> {
        Block::default()
            .title(title)
            .borders(Borders::ALL)
            .border_style(Style::default().fg(self.border))
            .style(self.text())
    }

    /// Map a `[0, 1]` scalar via a precomputed 256-entry OKLab LUT, with 2×2 Bayer dithering on 256-color.
    pub fn map_lut(self, lut: &[[u8; 3]; 256], value: f32, x: u16, y: u16) -> Color {
        if self.no_color {
            return Color::Reset;
        }
        let v = value.clamp(0.0, 1.0);
        if self.true_color {
            let rgb = lut[(v * 255.0).round() as usize];
            Color::Rgb(rgb[0], rgb[1], rgb[2])
        } else {
            const BAYER2: [[f32; 2]; 2] = [[-0.015, 0.015], [0.005, -0.005]];
            let dithered = (v + BAYER2[usize::from(y & 1)][usize::from(x & 1)]).clamp(0.0, 1.0);
            let rgb = lut[(dithered * 255.0).round() as usize];
            Color::Indexed(rgb_to_xterm256(rgb))
        }
    }
}

// --- OKLab perceptual color space (Björn Ottosson) ---

fn srgb_to_linear(c: u8) -> f32 {
    let v = f32::from(c) / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(v: f32) -> u8 {
    let v = v.clamp(0.0, 1.0);
    let s = if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

pub fn srgb_to_oklab(rgb: [u8; 3]) -> [f32; 3] {
    let (r, g, b) = (
        srgb_to_linear(rgb[0]),
        srgb_to_linear(rgb[1]),
        srgb_to_linear(rgb[2]),
    );
    let l = (0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

pub fn oklab_to_srgb(lab: [f32; 3]) -> [u8; 3] {
    let l = (lab[0] + 0.396_337_78 * lab[1] + 0.215_803_76 * lab[2]).powi(3);
    let m = (lab[0] - 0.105_561_346 * lab[1] - 0.063_854_17 * lab[2]).powi(3);
    let s = (lab[0] - 0.089_484_18 * lab[1] - 1.291_485_5 * lab[2]).powi(3);
    [
        linear_to_srgb(4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s),
        linear_to_srgb(-1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s),
        linear_to_srgb(-0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s),
    ]
}

pub fn mix_oklab(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let la = srgb_to_oklab(a);
    let lb = srgb_to_oklab(b);
    let t = t.clamp(0.0, 1.0);
    oklab_to_srgb([
        la[0] + (lb[0] - la[0]) * t,
        la[1] + (lb[1] - la[1]) * t,
        la[2] + (lb[2] - la[2]) * t,
    ])
}

/// Fast xterm-256 palette mapping (6×6×6 color cube + 24-step greyscale ramp).
pub fn rgb_to_xterm256(rgb: [u8; 3]) -> u8 {
    let levels = [0u8, 95, 135, 175, 215, 255];
    let nearest = |c: u8| -> usize {
        levels
            .iter()
            .enumerate()
            .min_by_key(|(_, &l)| l.abs_diff(c))
            .map_or(0, |(i, _)| i)
    };
    let (ri, gi, bi) = (nearest(rgb[0]), nearest(rgb[1]), nearest(rgb[2]));
    let cube_rgb = [levels[ri], levels[gi], levels[bi]];
    let cube_idx = 16 + 36 * ri + 6 * gi + bi;

    let avg = (u16::from(rgb[0]) + u16::from(rgb[1]) + u16::from(rgb[2])) / 3;
    let grey_step = ((avg.saturating_sub(8)) / 10).min(23) as usize;
    let grey_val = (8 + grey_step * 10) as u8;
    let grey_rgb = [grey_val, grey_val, grey_val];

    let dist = |x: [u8; 3], y: [u8; 3]| -> i32 {
        (i32::from(x[0]) - i32::from(y[0])).pow(2)
            + (i32::from(x[1]) - i32::from(y[1])).pow(2)
            + (i32::from(x[2]) - i32::from(y[2])).pow(2)
    };
    if dist(rgb, grey_rgb) < dist(rgb, cube_rgb) {
        (232 + grey_step) as u8
    } else {
        cube_idx as u8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn relative_luminance(rgb: [u8; 3]) -> f32 {
        0.2126 * srgb_to_linear(rgb[0])
            + 0.7152 * srgb_to_linear(rgb[1])
            + 0.0722 * srgb_to_linear(rgb[2])
    }

    fn contrast_ratio(a: [u8; 3], b: [u8; 3]) -> f32 {
        let la = relative_luminance(a);
        let lb = relative_luminance(b);
        let (hi, lo) = if la > lb { (la, lb) } else { (lb, la) };
        (hi + 0.05) / (lo + 0.05)
    }

    #[test]
    fn oklab_round_trip_is_accurate() {
        for rgb in [
            [0, 0, 0],
            [255, 255, 255],
            [73, 216, 232],
            [248, 202, 108],
            [178, 52, 92],
        ] {
            let back = oklab_to_srgb(srgb_to_oklab(rgb));
            for c in 0..3 {
                assert!(
                    rgb[c].abs_diff(back[c]) <= 1,
                    "mismatch {rgb:?} -> {back:?}"
                );
            }
        }
    }

    #[test]
    fn all_themes_meet_wcag_contrast_targets() {
        for theme in ThemeKind::ALL {
            let s = rgb_spec(theme);
            let fg_cr = contrast_ratio(s.fg, s.bg);
            let muted_cr = contrast_ratio(s.muted, s.bg);
            assert!(fg_cr >= 7.0, "theme {theme} text contrast {fg_cr:.2} < 7.0");
            assert!(
                muted_cr >= 4.5,
                "theme {theme} muted contrast {muted_cr:.2} < 4.5"
            );
        }
    }

    #[test]
    fn all_colormaps_have_monotone_oklab_lightness() {
        for map in ColormapKind::ALL {
            let lut = map.build_lut();
            let mut prev_l = -1.0_f32;
            for (idx, &rgb) in lut.iter().enumerate() {
                let l = srgb_to_oklab(rgb)[0];
                assert!(
                    l + 0.015 >= prev_l,
                    "colormap {map} non-monotone lightness at {idx}: {l:.4} < {prev_l:.4}"
                );
                prev_l = prev_l.max(l);
            }
        }
    }
}
