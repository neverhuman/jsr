//! Closed-loop adaptive compute governor with hysteresis and audio backlog guard.
#![forbid(unsafe_code)]

use super::VisualTier;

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
