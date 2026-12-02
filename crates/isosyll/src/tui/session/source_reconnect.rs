//! Bounded backoff and device selection policy for recoverable microphone disconnects.

use std::time::{Duration, Instant};

const RAPID_FLAP_WINDOW: Duration = Duration::from_secs(3);
const FALLBACK_AFTER_ATTEMPTS: u32 = 4;

#[derive(Default)]
pub(super) struct ReconnectState {
    active: bool,
    attempts: u32,
    next_try: Option<Instant>,
    last_connected_at: Option<Instant>,
    rapid_flaps: u32,
}

impl ReconnectState {
    pub(super) fn active(&self) -> bool {
        self.active
    }

    pub(super) fn begin(&mut self, now: Instant) {
        if self
            .last_connected_at
            .is_some_and(|at| now.saturating_duration_since(at) < RAPID_FLAP_WINDOW)
        {
            self.rapid_flaps = (self.rapid_flaps + 1).min(4);
        } else {
            self.rapid_flaps = 0;
        }
        self.active = true;
        self.attempts = 0;
        let delay_ms = match self.rapid_flaps {
            0 => 250,
            1 => 500,
            _ => 1_000,
        };
        self.next_try = Some(now + Duration::from_millis(delay_ms));
    }

    pub(super) fn retry_now(&mut self, now: Instant) {
        if self.active {
            self.next_try = Some(now);
        }
    }

    pub(super) fn wait_boundary(&mut self, now: Instant) {
        if self.active {
            self.next_try = Some(now + Duration::from_millis(25));
        }
    }

    pub(super) fn schedule_retry(&mut self, now: Instant) {
        if self.active {
            let delay_ms = if self.rapid_flaps >= 2 { 1_000 } else { 500 };
            self.next_try = Some(now + Duration::from_millis(delay_ms));
        }
    }

    pub(super) fn mark_connected(&mut self, now: Instant) {
        self.active = false;
        self.attempts = 0;
        self.next_try = None;
        self.last_connected_at = Some(now);
    }

    pub(super) fn clear(&mut self) {
        self.active = false;
        self.attempts = 0;
        self.next_try = None;
    }

    pub(super) fn wait_duration(&self, now: Instant) -> Option<Duration> {
        self.next_try
            .and_then(|at| at.checked_duration_since(now))
            .filter(|wait| !wait.is_zero())
    }

    /// Returns `(preferred_device_ids, allow_default_fallback)` for the next reopen attempt.
    /// Explicit `--device` never falls back to a different device. Automatic sessions give
    /// the prior device a short grace window before falling back to the system default input.
    pub(super) fn next_plan<'a>(
        &mut self,
        initial_id: Option<&'a str>,
        last_id: Option<&'a str>,
        explicit_device: bool,
    ) -> (Vec<&'a str>, bool) {
        self.attempts = self.attempts.saturating_add(1);
        let allow_fallback = !explicit_device && self.attempts >= FALLBACK_AFTER_ATTEMPTS;
        let mut preferred = Vec::with_capacity(2);
        let order = if allow_fallback {
            [initial_id, last_id]
        } else {
            [last_id, initial_id]
        };
        for id in order.into_iter().flatten() {
            if !id.is_empty() && !preferred.contains(&id) {
                preferred.push(id);
            }
        }
        (preferred, allow_fallback)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_device_never_falls_back_to_default() {
        let mut state = ReconnectState::default();
        let start = Instant::now();
        state.begin(start);
        for _ in 0..10 {
            let (preferred, fallback) = state.next_plan(Some("dev-a"), Some("dev-a"), true);
            assert_eq!(preferred, vec!["dev-a"]);
            assert!(!fallback);
        }
    }

    #[test]
    fn automatic_session_retries_same_device_then_allows_default_fallback() {
        let mut state = ReconnectState::default();
        let start = Instant::now();
        state.begin(start);
        assert_eq!(state.wait_duration(start), Some(Duration::from_millis(250)));
        for _ in 0..3 {
            let (preferred, fallback) = state.next_plan(Some("bose"), Some("bose"), false);
            assert_eq!(preferred, vec!["bose"]);
            assert!(!fallback);
        }
        let (preferred, fallback) = state.next_plan(Some("bose"), Some("bose"), false);
        assert_eq!(preferred, vec!["bose"]);
        assert!(fallback);
    }

    #[test]
    fn fallback_session_prefers_active_mic_first_then_original_on_fallback() {
        let mut state = ReconnectState::default();
        let start = Instant::now();
        state.begin(start);
        let (preferred, fallback) = state.next_plan(Some("bose"), Some("builtin"), false);
        assert_eq!(preferred, vec!["builtin", "bose"]);
        assert!(!fallback);
        for _ in 0..2 {
            let _ = state.next_plan(Some("bose"), Some("builtin"), false);
        }
        let (preferred, fallback) = state.next_plan(Some("bose"), Some("builtin"), false);
        assert_eq!(preferred, vec!["bose", "builtin"]);
        assert!(fallback);
    }

    #[test]
    fn rapid_flapping_backs_off_and_resets_after_stable_connection() {
        let mut state = ReconnectState::default();
        let t0 = Instant::now();
        state.mark_connected(t0);
        state.begin(t0 + Duration::from_millis(200));
        assert_eq!(
            state.wait_duration(t0 + Duration::from_millis(200)),
            Some(Duration::from_millis(500))
        );
        state.mark_connected(t0 + Duration::from_millis(700));
        state.begin(t0 + Duration::from_millis(900));
        assert_eq!(
            state.wait_duration(t0 + Duration::from_millis(900)),
            Some(Duration::from_millis(1_000))
        );
        state.mark_connected(t0 + Duration::from_secs(2));
        state.begin(t0 + Duration::from_secs(6));
        assert_eq!(
            state.wait_duration(t0 + Duration::from_secs(6)),
            Some(Duration::from_millis(250))
        );
    }
}
