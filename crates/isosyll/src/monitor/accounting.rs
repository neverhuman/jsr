//! Integer counter differencing. Failed queries never replace a valid baseline.

use super::types::{Activity, RawCounters, ResourceSnapshot, ResourceView, HISTORY_LIMIT};

#[derive(Default)]
pub(super) struct Accounting {
    pub view: ResourceView,
    cpu: Option<(u64, u64)>,
    energy: Option<(u64, u64)>,
    last_read: Option<u64>,
    last_energy: Option<u64>,
    energy_confirmed: bool,
    energy_total_nj: u128,
    cpu_total_ns: u128,
    epoch: u64,
}

impl Accounting {
    pub fn sample(
        &mut self,
        elapsed_ns: u64,
        unix_ms: u64,
        raw: Option<RawCounters>,
        activity: Activity,
    ) -> ResourceSnapshot {
        let mut snapshot = ResourceSnapshot {
            elapsed_ns,
            unix_ms,
            raw,
            activity,
            ..ResourceSnapshot::default()
        };
        if let Some(raw) = &snapshot.raw {
            self.last_read = Some(elapsed_ns);
            if let Some(rss) = raw.rss_bytes {
                self.view.totals.peak_rss_bytes =
                    Some(self.view.totals.peak_rss_bytes.unwrap_or(0).max(rss));
            }
            if let Some((time, previous)) = self.cpu {
                if let Some(delta) = raw.cpu_ns.checked_sub(previous) {
                    if let Some(interval) = elapsed_ns.checked_sub(time).filter(|v| *v > 0) {
                        snapshot.cpu_percent = Some(delta as f64 / interval as f64 * 100.0);
                        snapshot.core_equivalents = snapshot.cpu_percent.map(|p| p / 100.0);
                        snapshot.cpu_interval_s = Some(interval as f64 * 1e-9);
                        self.cpu_total_ns += u128::from(delta);
                    }
                } else {
                    snapshot.gap = true;
                }
            }
            self.cpu = Some((elapsed_ns, raw.cpu_ns));
            if let Some(energy) = raw.energy_nj {
                // A successful all-zero query does not establish energy support. Once a
                // nonzero value is observed, later constant counters measure genuine idle.
                let confirmed = self.energy_confirmed || energy > 0;
                if let Some((time, previous)) = self.energy {
                    if let Some(delta) = energy.checked_sub(previous) {
                        if confirmed {
                            if let Some(interval) = elapsed_ns.checked_sub(time).filter(|v| *v > 0)
                            {
                                self.energy_total_nj += u128::from(delta);
                                snapshot.interval_s = Some(interval as f64 * 1e-9);
                                snapshot.watts = Some(delta as f64 / interval as f64);
                            }
                        }
                    } else {
                        snapshot.gap = true;
                    }
                }
                self.energy_confirmed = confirmed;
                self.energy = Some((elapsed_ns, energy));
                if confirmed {
                    self.last_energy = Some(elapsed_ns);
                    snapshot.energy_available = true;
                }
            }
        } else {
            snapshot.gap = true;
        }
        if snapshot.gap {
            self.view.totals.gaps += 1;
            // An epoch is a counter reset, not a failed read whose counters can bridge.
            if snapshot.raw.is_some() {
                self.epoch += 1;
            }
        }
        snapshot.epoch = self.epoch;
        snapshot.age_s = self
            .last_read
            .map_or(elapsed_ns, |t| elapsed_ns.saturating_sub(t)) as f64
            * 1e-9;
        snapshot.energy_age_s =
            self.last_energy
                .map_or(elapsed_ns, |t| elapsed_ns.saturating_sub(t)) as f64
                * 1e-9;
        snapshot.joules = self
            .energy_confirmed
            .then_some(self.energy_total_nj as f64 / 1_000_000_000.0);
        self.view.totals.joules = snapshot.joules;
        self.view.totals.cpu_s = self.cpu_total_ns as f64 / 1_000_000_000.0;
        if let Some(watts) = snapshot.watts {
            self.view.totals.peak_watts =
                Some(self.view.totals.peak_watts.unwrap_or(0.0).max(watts));
        }
        self.view.totals.samples += 1;
        if self.view.samples.len() == HISTORY_LIMIT {
            self.view.samples.pop_front();
        }
        self.view.samples.push_back(snapshot.clone());
        snapshot
    }
}
