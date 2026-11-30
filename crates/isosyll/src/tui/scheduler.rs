//! Event-driven visualization scheduling. The decoder's policy is independent of this module.

use std::fmt;
use std::str::FromStr;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum PowerMode {
    #[default]
    Auto,
    Eco,
    Performance,
}

impl fmt::Display for PowerMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Auto => "auto",
            Self::Eco => "eco",
            Self::Performance => "performance",
        })
    }
}

impl FromStr for PowerMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "auto" => Ok(Self::Auto),
            "eco" => Ok(Self::Eco),
            "performance" => Ok(Self::Performance),
            _ => Err(format!(
                "--power must be auto, eco, or performance (got '{value}')"
            )),
        }
    }
}

impl PowerMode {
    pub fn active_fps(self) -> u64 {
        match self {
            Self::Auto => 20,
            Self::Eco => 10,
            Self::Performance => 30,
        }
    }

    pub fn quiet_fps(self) -> u64 {
        match self {
            Self::Eco => 1,
            Self::Auto => 20,
            Self::Performance => 30,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn spectrum_hz(self) -> u64 {
        match self {
            Self::Auto => 10,
            Self::Eco => 4,
            Self::Performance => 15,
        }
    }
}

/// All times are monotonic milliseconds supplied by the caller, making limits testable.
pub struct Scheduler {
    mode: PowerMode,
    last_activity: u64,
    last_draw: Option<u64>,
    last_spectrum: Option<u64>,
    dirty: bool,
    input_dirty: bool,
    frozen: bool,
    paused: bool,
}

impl Scheduler {
    pub fn new(mode: PowerMode, now_ms: u64) -> Self {
        Self {
            mode,
            last_activity: now_ms,
            last_draw: None,
            last_spectrum: None,
            dirty: true,
            input_dirty: true,
            frozen: false,
            paused: false,
        }
    }

    pub fn activity(&mut self, now_ms: u64) {
        self.last_activity = now_ms;
    }

    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    /// Human input and resize responses bypass an idle redraw delay.
    pub fn mark_input_dirty(&mut self) {
        self.dirty = true;
        self.input_dirty = true;
    }

    /// The UI clock owns periodic sample deadlines, independent of input-only draws.
    pub fn mark_sample_dirty(&mut self) {
        self.dirty = true;
        self.input_dirty = true;
    }

    pub fn set_frozen(&mut self, value: bool) {
        if self.frozen != value {
            self.frozen = value;
            self.mark_input_dirty();
        }
    }

    pub fn set_paused(&mut self, value: bool) {
        if self.paused != value {
            self.paused = value;
            self.mark_input_dirty();
        }
    }

    pub fn quiet(&self, now_ms: u64) -> bool {
        now_ms.saturating_sub(self.last_activity) >= 2_000
    }

    pub fn fps(&self, now_ms: u64) -> u64 {
        if self.quiet(now_ms) {
            self.mode.quiet_fps()
        } else {
            self.mode.active_fps()
        }
    }

    pub fn draw_due(&self, now_ms: u64) -> bool {
        self.next_wait_ms(now_ms) == Some(0)
    }

    pub fn drawn(&mut self, now_ms: u64) {
        self.last_draw = Some(now_ms);
        self.dirty = false;
        self.input_dirty = false;
    }

    /// `None` means there is no rendering deadline: block on real events.
    pub fn next_wait_ms(&self, now_ms: u64) -> Option<u64> {
        if !self.dirty {
            return None;
        }
        if self.input_dirty {
            return Some(0);
        }
        if self.frozen {
            return None;
        }
        let interval = 1_000_u64.div_ceil(self.fps(now_ms));
        Some(self.last_draw.map_or(0, |last| {
            interval.saturating_sub(now_ms.saturating_sub(last))
        }))
    }

    /// Call only when new audio is available. This reserves an analysis slot when true.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn spectrum_due(&mut self, now_ms: u64, visible: bool) -> bool {
        self.spectrum_due_at(now_ms, visible, self.mode.spectrum_hz())
    }

    pub fn spectrum_due_at(&mut self, now_ms: u64, visible: bool, hz: u64) -> bool {
        if !visible || self.frozen || self.paused || hz == 0 {
            return false;
        }
        let interval = 1_000_u64.div_ceil(hz);
        if self
            .last_spectrum
            .is_some_and(|last| now_ms.saturating_sub(last) < interval)
        {
            return false;
        }
        self.last_spectrum = Some(now_ms);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirty_only_caps_and_two_second_quiet_transition() {
        for mode in [PowerMode::Auto, PowerMode::Eco, PowerMode::Performance] {
            let mut s = Scheduler::new(mode, 0);
            assert!(s.draw_due(0));
            s.drawn(0);
            assert_eq!(s.next_wait_ms(10_000), None);
            s.mark_dirty();
            let active_interval = 1_000_u64.div_ceil(mode.active_fps());
            assert!(!s.draw_due(active_interval - 1));
            assert!(s.draw_due(active_interval));
            assert!(!s.quiet(1_999));
            assert!(s.quiet(2_000));
            s.drawn(2_000);
            s.mark_dirty();
            let quiet_interval = 1_000_u64.div_ceil(mode.quiet_fps());
            assert!(!s.draw_due(2_000 + quiet_interval - 1));
            assert!(s.draw_due(2_000 + quiet_interval));
            s.activity(3_000);
            assert!(!s.quiet(3_001));
        }
    }

    #[test]
    fn hidden_fft_is_disabled_and_input_is_prompt_in_eco_quiet() {
        let mut s = Scheduler::new(PowerMode::Eco, 0);
        assert!(!s.spectrum_due(0, false));
        assert!(s.spectrum_due(0, true));
        assert!(!s.spectrum_due(249, true));
        assert!(s.spectrum_due(250, true));
        s.set_frozen(true);
        assert!(!s.spectrum_due(1_000, true));
        s.drawn(3_000);
        assert_eq!(s.next_wait_ms(3_001), None);
        s.mark_dirty();
        assert_eq!(s.next_wait_ms(3_001), None);
        s.mark_input_dirty();
        assert!(s.draw_due(3_001));
        s.set_frozen(false);
        s.set_paused(true);
        assert!(!s.spectrum_due(4_000, true));
        s.drawn(4_000);
        assert_eq!(s.next_wait_ms(99_000), None);
    }

    #[test]
    fn default_cadence_stays_fifty_ms_in_quiet_and_eco_is_explicit() {
        assert_eq!(Scheduler::new(PowerMode::Auto, 0).fps(20_000), 20);
        assert_eq!(Scheduler::new(PowerMode::Performance, 0).fps(20_000), 30);
        assert_eq!(Scheduler::new(PowerMode::Eco, 0).fps(20_000), 1);
        let mut s = Scheduler::new(PowerMode::Eco, 0);
        s.drawn(10_000);
        s.mark_input_dirty();
        assert!(s.draw_due(10_001));
    }
}
