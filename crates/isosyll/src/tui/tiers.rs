//! Live-selectable visual tiers (`V0`–`V5`), view modes, and closed-loop compute governor.
#![forbid(unsafe_code)]

use std::fmt;
use std::str::FromStr;

/// Compute-selectable visual intensity. Never alters ASR decoding or transcript output.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VisualTier {
    V0Stealth = 0,
    V1Crisp = 1,
    #[default]
    V2Studio = 2,
    V3XRay = 3,
    V4Lens = 4,
    V5Cinema = 5,
}

impl VisualTier {
    pub const ALL: [Self; 6] = [
        Self::V0Stealth,
        Self::V1Crisp,
        Self::V2Studio,
        Self::V3XRay,
        Self::V4Lens,
        Self::V5Cinema,
    ];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn from_index(idx: usize) -> Self {
        Self::ALL[idx.min(Self::ALL.len() - 1)]
    }

    pub fn step_up(self) -> Self {
        Self::from_index(self.index().saturating_add(1))
    }

    pub fn step_down(self) -> Self {
        Self::from_index(self.index().saturating_sub(1))
    }

    pub fn code(self) -> &'static str {
        match self {
            Self::V0Stealth => "V0",
            Self::V1Crisp => "V1",
            Self::V2Studio => "V2",
            Self::V3XRay => "V3",
            Self::V4Lens => "V4",
            Self::V5Cinema => "V5",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::V0Stealth => "STEALTH",
            Self::V1Crisp => "CRISP",
            Self::V2Studio => "STUDIO",
            Self::V3XRay => "X-RAY",
            Self::V4Lens => "LENS",
            Self::V5Cinema => "CINEMA",
        }
    }

    pub fn summary(self) -> &'static str {
        match self {
            Self::V0Stealth => "Transcript + status only (<0.5% CPU, event-only idle)",
            Self::V1Crisp => "Braille waveform + dBFS meter + sleep & resource ribbon",
            Self::V2Studio => "Half-block Mel waterfall + 4-tier transcript + beam top-4",
            Self::V3XRay => "Conformer neural spine + KV ring + 9-phase flame + commit",
            Self::V4Lens => "6-head RoPE attention lens (entropy/lag) + beam canopy",
            Self::V5Cinema => "60 FPS + centroid ridge + springs + phosphor & sleep FX",
        }
    }

    pub fn active_fps(self) -> u64 {
        match self {
            Self::V0Stealth => 10,
            Self::V1Crisp => 20,
            Self::V2Studio => 24,
            Self::V3XRay => 30,
            Self::V4Lens => 40,
            Self::V5Cinema => 60,
        }
    }

    pub fn idle_fps(self) -> u64 {
        match self {
            Self::V0Stealth => 0,
            Self::V1Crisp | Self::V2Studio | Self::V3XRay => 1,
            Self::V4Lens | Self::V5Cinema => 2,
        }
    }

    pub fn spectrum_hz(self) -> u64 {
        match self {
            Self::V0Stealth | Self::V1Crisp => 0,
            Self::V2Studio => 12,
            Self::V3XRay => 15,
            Self::V4Lens => 20,
            Self::V5Cinema => 25,
        }
    }

    pub fn ui_cpu_ceiling_pct(self) -> f64 {
        match self {
            Self::V0Stealth => 2.0,
            Self::V1Crisp => 4.0,
            Self::V2Studio => 8.0,
            Self::V3XRay => 14.0,
            Self::V4Lens => 22.0,
            Self::V5Cinema => 32.0,
        }
    }

    pub fn tty_byte_ceiling_kibs(self) -> f64 {
        match self {
            Self::V0Stealth => 32.0,
            Self::V1Crisp => 96.0,
            Self::V2Studio => 256.0,
            Self::V3XRay => 384.0,
            Self::V4Lens => 512.0,
            Self::V5Cinema => 1_024.0,
        }
    }

    #[allow(dead_code)]
    pub fn default_layer_stride(self) -> u64 {
        match self {
            Self::V3XRay => 2,
            Self::V4Lens | Self::V5Cinema => 1,
            _ => 0,
        }
    }

    pub fn wants_waveform(self) -> bool {
        self >= Self::V1Crisp
    }

    pub fn wants_mel(self) -> bool {
        self >= Self::V2Studio
    }

    #[allow(dead_code)]
    pub fn wants_beam(self) -> bool {
        self >= Self::V2Studio
    }

    #[allow(dead_code)]
    pub fn wants_layers(self) -> bool {
        self >= Self::V3XRay
    }

    #[allow(dead_code)]
    pub fn wants_attention(self) -> bool {
        self >= Self::V4Lens
    }

    #[allow(dead_code)]
    pub fn wants_fx(self) -> bool {
        self >= Self::V5Cinema
    }
}

impl fmt::Display for VisualTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", self.code(), self.name())
    }
}

impl FromStr for VisualTier {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "0" | "v0" | "stealth" | "quiet" | "text" => Ok(Self::V0Stealth),
            "1" | "v1" | "crisp" | "signal" => Ok(Self::V1Crisp),
            "2" | "v2" | "studio" | "flow" => Ok(Self::V2Studio),
            "3" | "v3" | "xray" | "x-ray" | "layers" => Ok(Self::V3XRay),
            "4" | "v4" | "lens" | "attention" => Ok(Self::V4Lens),
            "5" | "v5" | "cinema" | "max" | "observatory" => Ok(Self::V5Cinema),
            _ => Err(format!(
                "--visuals must be 0..5 or stealth|crisp|studio|xray|lens|cinema (got '{value}')"
            )),
        }
    }
}

/// Primary workspace view (`F1`–`F7` / `Tab`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ViewMode {
    #[default]
    Cockpit,
    XRay,
    Lens,
    Beam,
    Resources,
    Night,
    Train,
}

impl ViewMode {
    pub const ALL: [Self; 7] = [
        Self::Cockpit,
        Self::XRay,
        Self::Lens,
        Self::Beam,
        Self::Resources,
        Self::Night,
        Self::Train,
    ];

    pub fn next(self) -> Self {
        let idx = Self::ALL.iter().position(|&v| v == self).unwrap_or(0);
        Self::ALL[(idx + 1) % Self::ALL.len()]
    }

    pub fn prev(self) -> Self {
        let idx = Self::ALL.iter().position(|&v| v == self).unwrap_or(0);
        Self::ALL[(idx + Self::ALL.len() - 1) % Self::ALL.len()]
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Cockpit => "F1 Cockpit",
            Self::XRay => "F2 X-Ray",
            Self::Lens => "F3 Lens",
            Self::Beam => "F4 Beam",
            Self::Resources => "F5 Resources",
            Self::Night => "F6 Night",
            Self::Train => "F7 Train",
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WaterfallMode {
    #[default]
    Auto,
    Scroll,
    Sweep,
}

impl WaterfallMode {
    pub fn toggle(self) -> Self {
        match self {
            Self::Auto => Self::Sweep,
            Self::Sweep => Self::Scroll,
            Self::Scroll => Self::Auto,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Scroll => "scroll",
            Self::Sweep => "sweep",
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WaveGlyph {
    #[default]
    Braille,
    Blocks,
}

impl WaveGlyph {
    pub fn toggle(self) -> Self {
        match self {
            Self::Braille => Self::Blocks,
            Self::Blocks => Self::Braille,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Braille => "braille",
            Self::Blocks => "blocks",
        }
    }
}

#[path = "governor.rs"]
mod governor;
#[allow(unused_imports)]
pub use governor::{Governor, GovernorMode, GovernorSample};

#[cfg(test)]
#[path = "tiers_tests.rs"]
mod tests;
