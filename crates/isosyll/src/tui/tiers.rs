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

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum GovernorMode {
    #[default]
    Auto,
    Locked,
}

impl GovernorMode {
    pub fn toggle(self) -> Self {
        match self {
            Self::Auto => Self::Locked,
            Self::Locked => Self::Auto,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Locked => "locked",
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct GovernorSample {
    pub now_ms: u64,
    pub ui_cpu_pct: f64,
    pub render_ms: f64,
    pub write_ms: f64,
    pub tty_kibs: f64,
    pub audio_backlog_ms: f64,
}

/// Ordered degradation steps (0 = full requested fidelity).
const MAX_DEGRADE_STEP: u8 = 5;

/// Closed-loop adaptive compute governor with 2 s / 5 s / 10 s hysteresis.
#[derive(Debug, Clone)]
pub struct Governor {
    pub mode: GovernorMode,
    pub requested: VisualTier,
    pub ssh_session: bool,
    degrade_step: u8,
    over_budget_since: Option<u64>,
    backlog_since: Option<u64>,
    last_downshift_ms: Option<u64>,
    headroom_since: Option<u64>,
    reason: &'static str,
}

impl Governor {
    pub fn new(requested: VisualTier, ssh_session: bool) -> Self {
        Self {
            mode: GovernorMode::Auto,
            requested,
            ssh_session,
            degrade_step: 0,
            over_budget_since: None,
            backlog_since: None,
            last_downshift_ms: None,
            headroom_since: None,
            reason: "",
        }
    }

    pub fn set_requested(&mut self, tier: VisualTier) {
        self.requested = tier;
        self.degrade_step = 0;
        self.over_budget_since = None;
        self.headroom_since = None;
        self.reason = "";
    }

    pub fn effective_tier(&self) -> VisualTier {
        if self.mode == GovernorMode::Locked || self.degrade_step < 4 {
            return self.requested;
        }
        let drop_levels = usize::from(self.degrade_step.saturating_sub(3));
        VisualTier::from_index(self.requested.index().saturating_sub(drop_levels))
    }

    pub fn force_sweep(&self) -> bool {
        self.ssh_session || (self.mode == GovernorMode::Auto && self.degrade_step >= 1)
    }

    #[allow(dead_code)]
    pub fn fx_allowed(&self, reduced_motion: bool) -> bool {
        if reduced_motion || !self.effective_tier().wants_fx() {
            return false;
        }
        !(self.mode == GovernorMode::Auto && self.degrade_step >= 2)
    }

    pub fn fps_cap(&self, focused: bool) -> u64 {
        if !focused {
            return 2;
        }
        let base = self.effective_tier().active_fps();
        if self.mode == GovernorMode::Locked || self.degrade_step < 3 {
            return base;
        }
        base.min(20)
    }

    #[allow(dead_code)]
    pub fn layer_stride(&self) -> u64 {
        let base = self.effective_tier().default_layer_stride();
        if base == 0 {
            return 0;
        }
        if self.mode == GovernorMode::Auto && self.degrade_step >= 3 {
            (base * 2).min(4)
        } else {
            base
        }
    }

    pub fn reason(&self) -> &'static str {
        if self.mode == GovernorMode::Locked || self.degrade_step == 0 {
            ""
        } else {
            self.reason
        }
    }

    pub fn is_degraded(&self) -> bool {
        self.mode == GovernorMode::Auto && self.degrade_step > 0
    }

    pub fn badge(&self) -> String {
        let eff = self.effective_tier();
        if eff != self.requested {
            format!("{}→{} auto", self.requested.code(), eff.code())
        } else if self.is_degraded() {
            format!("{} {} (auto)", eff.code(), eff.name())
        } else if self.mode == GovernorMode::Locked {
            format!("{} {} (lock)", eff.code(), eff.name())
        } else {
            format!("{} {}", eff.code(), eff.name())
        }
    }

    /// Update governor state from 500 ms telemetry sample. Returns true if effective policy changed.
    pub fn observe(&mut self, s: GovernorSample) -> bool {
        if self.mode == GovernorMode::Locked {
            return false;
        }
        let eff = self.effective_tier();
        let period_ms = 1_000.0 / self.fps_cap(true).max(1) as f64;
        // Emergency audio backlog guard (>750 ms once or >250 ms sustained 500 ms).
        if s.audio_backlog_ms >= 750.0 {
            return self.downshift(s.now_ms, 2, "audio backlog");
        }
        if s.audio_backlog_ms >= 250.0 {
            let since = *self.backlog_since.get_or_insert(s.now_ms);
            if s.now_ms.saturating_sub(since) >= 500 {
                self.backlog_since = None;
                return self.downshift(s.now_ms, 2, "audio backlog");
            }
        } else {
            self.backlog_since = None;
        }

        let tty_over = s.tty_kibs > eff.tty_byte_ceiling_kibs() || s.write_ms > period_ms * 0.5;
        let cpu_over = s.ui_cpu_pct > eff.ui_cpu_ceiling_pct() || s.render_ms > period_ms * 0.5;
        let over = tty_over || cpu_over;
        if over {
            self.headroom_since = None;
            let since = *self.over_budget_since.get_or_insert(s.now_ms);
            if s.now_ms.saturating_sub(since) >= 2_000 {
                self.over_budget_since = None;
                let why = if tty_over { "TTY cap" } else { "CPU cap" };
                return self.downshift(s.now_ms, 1, why);
            }
            return false;
        }
        self.over_budget_since = None;

        // Upshift only after 5 s hold + 10 s sustained >=20% headroom.
        if self.degrade_step == 0 {
            self.headroom_since = None;
            return false;
        }
        let held = self
            .last_downshift_ms
            .is_none_or(|t| s.now_ms.saturating_sub(t) >= 5_000);
        let comfortable = s.tty_kibs < eff.tty_byte_ceiling_kibs() * 0.8
            && s.write_ms < period_ms * 0.35
            && s.ui_cpu_pct < eff.ui_cpu_ceiling_pct() * 0.8
            && s.audio_backlog_ms < 100.0;
        if held && comfortable {
            let since = *self.headroom_since.get_or_insert(s.now_ms);
            if s.now_ms.saturating_sub(since) >= 10_000 {
                self.degrade_step = self.degrade_step.saturating_sub(1);
                self.headroom_since = None;
                if self.degrade_step == 0 {
                    self.reason = "";
                }
                return true;
            }
        } else {
            self.headroom_since = None;
        }
        false
    }

    fn downshift(&mut self, now_ms: u64, delta: u8, why: &'static str) -> bool {
        let next = (self.degrade_step + delta).min(MAX_DEGRADE_STEP);
        if next != self.degrade_step {
            self.degrade_step = next;
            self.last_downshift_ms = Some(now_ms);
            self.headroom_since = None;
            self.reason = why;
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visual_tiers_parse_and_step_monotonically() {
        assert_eq!(
            "studio".parse::<VisualTier>().unwrap(),
            VisualTier::V2Studio
        );
        assert_eq!("0".parse::<VisualTier>().unwrap(), VisualTier::V0Stealth);
        assert_eq!(
            "cinema".parse::<VisualTier>().unwrap(),
            VisualTier::V5Cinema
        );
        assert!("bogus".parse::<VisualTier>().is_err());
        assert_eq!(VisualTier::V0Stealth.step_down(), VisualTier::V0Stealth);
        assert_eq!(VisualTier::V5Cinema.step_up(), VisualTier::V5Cinema);
        assert!(!VisualTier::V0Stealth.wants_waveform());
        assert!(VisualTier::V1Crisp.wants_waveform());
        assert!(!VisualTier::V1Crisp.wants_mel());
        assert!(VisualTier::V2Studio.wants_mel());
        assert!(VisualTier::V3XRay.wants_layers());
        assert!(VisualTier::V4Lens.wants_attention());
        assert!(VisualTier::V5Cinema.wants_fx());
    }

    #[test]
    fn governor_obeys_hysteresis_and_backlog_guard() {
        let mut g = Governor::new(VisualTier::V5Cinema, false);
        assert!(!g.force_sweep());
        assert!(g.fx_allowed(false));
        assert_eq!(g.fps_cap(false), 2);

        // Sustained 2 s TTY overrun forces Sweep first.
        assert!(!g.observe(GovernorSample {
            now_ms: 0,
            tty_kibs: 2_000.0,
            ..Default::default()
        }));
        assert!(g.observe(GovernorSample {
            now_ms: 2_000,
            tty_kibs: 2_000.0,
            ..Default::default()
        }));
        assert!(g.force_sweep());
        assert_eq!(g.reason(), "TTY cap");

        // Emergency audio backlog drops immediately by 2 steps.
        assert!(g.observe(GovernorSample {
            now_ms: 2_500,
            audio_backlog_ms: 800.0,
            ..Default::default()
        }));
        assert!(!g.fx_allowed(false));
        assert_eq!(g.reason(), "audio backlog");

        // Must hold 5 s + 10 s comfortable before stepping back up.
        assert!(!g.observe(GovernorSample {
            now_ms: 8_000,
            ..Default::default()
        }));
        assert!(!g.observe(GovernorSample {
            now_ms: 17_000,
            ..Default::default()
        }));
        assert!(g.observe(GovernorSample {
            now_ms: 18_500,
            ..Default::default()
        }));
    }
}
