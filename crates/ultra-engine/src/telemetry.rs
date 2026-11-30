//! Strictly read-only, zero-cost-when-off neural telemetry DTOs and per-layer tap reducer.
#![forbid(unsafe_code)]

use std::time::Instant;

use crate::model::Arch;
use crate::prof::Prof;

/// Dynamic model topology summary derived from `Model.arch` (never hardcoded).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ArchSummary {
    pub n_blocks: usize,
    pub lower: usize,
    pub mid: usize,
    pub fin: usize,
    pub d: usize,
    pub heads: usize,
    pub left: usize,
    pub chunk: usize,
    pub isa: String,
    pub precision: String,
}

impl ArchSummary {
    pub fn from_arch(a: &Arch, isa: &str, precision: &str) -> Self {
        Self {
            n_blocks: a.n_blocks,
            lower: a.lower,
            mid: a.mid,
            fin: a.fin,
            d: a.d,
            heads: a.heads,
            left: a.left,
            chunk: a.chunk,
            isa: isa.to_owned(),
            precision: precision.to_owned(),
        }
    }

    pub fn is_multirate(&self) -> bool {
        self.mid > 0
    }
}

/// Read-only snapshot of encoder KV-cache occupancy (25 Hz + optional 12.5 Hz multirate group).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KvOccupancy {
    pub kv_len: usize,
    pub capacity: usize,
    pub kv_int8: bool,
    pub encoder_frame: usize,
    pub mid_kv_len: usize,
    pub mid_capacity: usize,
}

/// One ranked hypothesis in the live beam snapshot.
#[derive(Debug, Clone, PartialEq)]
pub struct BeamCandidateView {
    pub token_ids: Vec<u32>,
    pub text: String,
    pub score: f32,
    /// Relative mass within displayed candidates (`exp(score - logsumexp)`), never calibrated posterior.
    pub relative_mass: f32,
}

/// Bounded read-only snapshot of active live beam search state.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BeamSnapshot {
    pub shared_prefix: String,
    pub candidates: Vec<BeamCandidateView>,
    pub top2_margin: Option<f32>,
    pub configured_width: usize,
    pub active_width: usize,
    pub non_blank_step: bool,
}

impl BeamSnapshot {
    /// Build a bounded read-only snapshot from optional `BeamState` + token decoder.
    pub fn from_beam(
        beam: Option<&crate::beam::BeamState>,
        greedy_tokens: &[u32],
        configured_width: usize,
        non_blank_step: bool,
        max_hyps: usize,
        mut decode: impl FnMut(&[u32]) -> String,
    ) -> Self {
        let Some(beam) = beam else {
            let text = decode(greedy_tokens);
            let candidates = if greedy_tokens.is_empty() {
                Vec::new()
            } else {
                vec![BeamCandidateView {
                    token_ids: greedy_tokens[greedy_tokens.len().saturating_sub(64)..].to_vec(),
                    text: text.clone(),
                    score: 0.0,
                    relative_mass: 1.0,
                }]
            };
            return Self {
                shared_prefix: text,
                candidates,
                top2_margin: None,
                configured_width: configured_width.max(1),
                active_width: 1,
                non_blank_step,
            };
        };
        let mut ranked: Vec<_> = beam.hyps.iter().collect();
        ranked.sort_by(|a, b| b.score.total_cmp(&a.score));
        let top2_margin = if ranked.len() >= 2 {
            let gap = ranked[0].score - ranked[1].score;
            gap.is_finite().then_some(gap)
        } else {
            None
        };
        let shown: Vec<_> = ranked.into_iter().take(max_hyps.max(1)).collect();
        let max_s = shown
            .first()
            .map_or(0.0_f32, |h| if h.score.is_finite() { h.score } else { 0.0 });
        let lse = max_s
            + shown
                .iter()
                .map(|h| {
                    if h.score.is_finite() {
                        (h.score - max_s).exp()
                    } else {
                        0.0
                    }
                })
                .sum::<f32>()
                .max(1e-12)
                .ln();
        let candidates = shown
            .iter()
            .map(|h| {
                let mass = if h.score.is_finite() {
                    (h.score - lse).exp().clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let tail_start = h.tokens.len().saturating_sub(64);
                BeamCandidateView {
                    token_ids: h.tokens[tail_start..].to_vec(),
                    text: decode(&h.tokens),
                    score: if h.score.is_finite() { h.score } else { 0.0 },
                    relative_mass: mass,
                }
            })
            .collect();
        Self {
            shared_prefix: decode(beam.shared_prefix()),
            candidates,
            top2_margin,
            configured_width: configured_width.max(1),
            active_width: beam.hyps.len(),
            non_blank_step: beam.last_non_blank_step,
        }
    }
}

/// Reduced per-stage encoder activation statistics collected via `Engine::decode_tapped`.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerStat {
    /// `0` = stem, `1..=n_blocks` = Conformer blocks, `n+1` = final norm, `n+2` = joiner proj.
    pub stage_id: usize,
    /// `1` for 25 Hz stages, `2` for 12.5 Hz multirate middle stages.
    pub rate_div: u8,
    pub rms: f32,
    pub peak_abs: f32,
    /// Relative layer update `||x_l - x_{l-1}||_2 / (||x_{l-1}||_2 + 1e-6)`.
    pub update_ratio: f32,
    /// Temporal novelty `1 - cos(x_l[t], x_l[t-1])` within the chunk (0 if single row).
    pub novelty: f32,
    /// Fraction of elements with `|x| < 0.05 * rms`.
    pub sparsity: f32,
    /// 16-band channel RMS micro-heatmap normalized to `[0, 1]`.
    pub bands: [f32; 16],
    /// Measured wall nanoseconds spent in this stage during the tapped chunk.
    pub block_ns: u32,
}

/// Reusable reducer attached to `Engine::decode_tapped` at `V3+` (zero work when unattached).
#[derive(Debug, Default)]
pub struct LayerCollector {
    pub stats: Vec<LayerStat>,
    prev_last_row: Vec<f32>,
    prev_stage_norm: f32,
    last_tick: Option<Instant>,
    lower: usize,
    mid: usize,
}

impl LayerCollector {
    pub fn new(lower: usize, mid: usize) -> Self {
        Self {
            stats: Vec::with_capacity(32),
            prev_last_row: Vec::new(),
            prev_stage_norm: 0.0,
            last_tick: None,
            lower,
            mid,
        }
    }

    pub fn begin_chunk(&mut self) {
        self.stats.clear();
        self.prev_last_row.clear();
        self.prev_stage_norm = 0.0;
        self.last_tick = Some(Instant::now());
    }

    /// Tap callback compatible with `crate::encoder::Tap`.
    pub fn record(&mut self, stage_id: usize, data: &[f32], rows: usize) {
        let now = Instant::now();
        let block_ns = self.last_tick.map_or(0, |t| {
            now.duration_since(t).as_nanos().min(u128::from(u32::MAX)) as u32
        });
        self.last_tick = Some(now);
        if rows == 0 || data.is_empty() {
            return;
        }
        let width = data.len() / rows;
        if width == 0 {
            return;
        }
        let mut sum_sq = 0.0_f64;
        let mut peak = 0.0_f32;
        for &v in data {
            if v.is_finite() {
                let a = v.abs();
                peak = peak.max(a);
                sum_sq += f64::from(v) * f64::from(v);
            }
        }
        let rms = (sum_sq / data.len() as f64).sqrt() as f32;
        let sparse_thresh = 0.05 * rms.max(1e-6);
        let sparse_count = data
            .iter()
            .filter(|&&v| v.is_finite() && v.abs() < sparse_thresh)
            .count();
        let sparsity = sparse_count as f32 / data.len() as f32;

        // 16-band channel RMS micro-heatmap over the latest row in the chunk.
        let last_row = &data[(rows - 1) * width..rows * width];
        let mut bands = [0.0_f32; 16];
        let mut max_band = 1e-6_f32;
        for (bi, slot) in bands.iter_mut().enumerate() {
            let lo = bi * width / 16;
            let hi = ((bi + 1) * width / 16).max(lo + 1).min(width);
            let mut bsq = 0.0_f64;
            for &v in &last_row[lo..hi] {
                if v.is_finite() {
                    bsq += f64::from(v) * f64::from(v);
                }
            }
            *slot = (bsq / (hi - lo).max(1) as f64).sqrt() as f32;
            max_band = max_band.max(*slot);
        }
        for slot in &mut bands {
            *slot = (*slot / max_band).clamp(0.0, 1.0);
        }

        // Layer-to-layer update ratio when widths match.
        let last_norm = last_row
            .iter()
            .filter(|v| v.is_finite())
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt() as f32;
        let update_ratio = if self.prev_last_row.len() == width && self.prev_stage_norm > 1e-6 {
            let diff_sq: f64 = last_row
                .iter()
                .zip(&self.prev_last_row)
                .map(|(&a, &b)| {
                    let d = if a.is_finite() && b.is_finite() {
                        f64::from(a - b)
                    } else {
                        0.0
                    };
                    d * d
                })
                .sum();
            (diff_sq.sqrt() as f32 / (self.prev_stage_norm + 1e-6)).min(4.0)
        } else {
            0.0
        };

        // Temporal novelty across first vs last row within this chunk.
        let novelty = if rows >= 2 {
            let first_row = &data[..width];
            cosine_distance(first_row, last_row)
        } else {
            0.0
        };

        self.prev_last_row.clear();
        self.prev_last_row.extend_from_slice(last_row);
        self.prev_stage_norm = last_norm;

        let rate_div = if self.mid > 0 && stage_id > self.lower && stage_id <= self.lower + self.mid
        {
            2
        } else {
            1
        };

        self.stats.push(LayerStat {
            stage_id,
            rate_div,
            rms,
            peak_abs: peak,
            update_ratio,
            novelty,
            sparsity,
            bands,
            block_ns,
        });
    }
}

fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b) {
        if x.is_finite() && y.is_finite() {
            dot += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
        }
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (1.0 - (dot / denom).clamp(-1.0, 1.0)) as f32
    }
}

/// Trace of one endpoint commit refinement pass (for Commit Surgery Theater).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CommitTrace {
    pub provisional: String,
    pub committed: String,
    pub revised: bool,
    pub first_width: usize,
    pub final_width: usize,
    pub selected_hyp: usize,
    pub wall_ms: f64,
    pub cpu_ms: f64,
}

/// Delta of the 9 engine `Prof` phases since the previous sample.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PhaseProfile {
    pub ns: [u64; 9],
}

impl PhaseProfile {
    pub fn from_pair(enc: &Prof, dec: &Prof) -> Self {
        let mut ns = [0u64; 9];
        for (slot, (&e, &d)) in ns.iter_mut().zip(enc.ns.iter().zip(&dec.ns)) {
            *slot = e.saturating_add(d);
        }
        Self { ns }
    }

    pub fn delta_since(self, prev: Self) -> Self {
        let mut ns = [0u64; 9];
        for (slot, (&cur, &old)) in ns.iter_mut().zip(self.ns.iter().zip(&prev.ns)) {
            *slot = cur.saturating_sub(old);
        }
        Self { ns }
    }

    pub fn total_ns(self) -> u64 {
        self.ns.iter().copied().sum()
    }
}

/// One head's row-normalized RoPE attention distribution over the sliding KV window.
#[derive(Debug, Clone, PartialEq)]
pub struct AttentionHeadView {
    pub head: usize,
    /// Normalized attention probabilities over `[oldest..newest]` keys (`sum ≈ 1.0`).
    pub weights: Vec<f32>,
    /// Shannon entropy in bits (`-sum p log2 p`).
    pub entropy_bits: f32,
    /// Peak lookback lag in milliseconds relative to newest key (`0 ms` = attending to present).
    pub peak_lag_ms: f32,
}

/// Single-layer multi-head RoPE attention snapshot captured by [`AttentionTap`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AttentionSnapshot {
    pub layer: usize,
    pub rate_div: u8,
    pub nk: usize,
    pub heads: Vec<AttentionHeadView>,
}

/// Opt-in zero-cost-when-None attention tap attached to `EncWorkspace`.
#[derive(Debug, Clone)]
pub struct AttentionTap {
    pub target_layer: usize,
    pub captured: Option<AttentionSnapshot>,
}

impl AttentionTap {
    pub fn new(target_layer: usize) -> Self {
        Self {
            target_layer,
            captured: None,
        }
    }

    pub fn begin_layer(&mut self, layer: usize, rate_div: u8, nk: usize, n_heads: usize) {
        self.captured = Some(AttentionSnapshot {
            layer,
            rate_div,
            nk,
            heads: Vec::with_capacity(n_heads),
        });
    }

    /// Normalize raw kernel scores (handles both AVX2 normalized & scalar/NEON unnormalized kernels)
    /// and record Shannon entropy (bits) + peak lookback lag (ms).
    pub fn record_head(&mut self, head: usize, raw_row: &[f32], rate_div: u8) {
        let Some(snap) = self.captured.as_mut() else {
            return;
        };
        let nk = raw_row.len();
        if nk == 0 {
            return;
        }
        let sum: f64 = raw_row
            .iter()
            .filter(|v| v.is_finite() && **v > 0.0)
            .map(|&v| f64::from(v))
            .sum();
        let inv = if sum > 1e-12 { 1.0 / sum } else { 0.0 };
        let mut weights = Vec::with_capacity(nk);
        let mut entropy = 0.0_f64;
        let mut best_idx = nk - 1;
        let mut best_p = -1.0_f32;
        for (idx, &raw) in raw_row.iter().enumerate() {
            let p = if raw.is_finite() && raw > 0.0 {
                (f64::from(raw) * inv) as f32
            } else {
                0.0
            };
            weights.push(p);
            if p > best_p {
                best_p = p;
                best_idx = idx;
            }
            if p > 1e-9 {
                entropy -= f64::from(p) * f64::from(p).log2();
            }
        }
        let lag_frames = (nk - 1).saturating_sub(best_idx);
        let peak_lag_ms = lag_frames as f32 * 40.0 * f32::from(rate_div.max(1));
        snap.heads.push(AttentionHeadView {
            head,
            weights,
            entropy_bits: entropy.max(0.0) as f32,
            peak_lag_ms,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_tap_normalizes_unnormalized_scores_and_computes_entropy_and_lag() {
        let mut tap = AttentionTap::new(2);
        tap.begin_layer(2, 1, 4, 2);
        // Unnormalized uniform weights -> entropy == log2(4) == 2.0 bits
        tap.record_head(0, &[2.0, 2.0, 2.0, 2.0], 1);
        // Peaked at oldest key (idx 0 of 4 -> lag = 3 frames = 120 ms)
        tap.record_head(1, &[100.0, 0.0, 0.0, 0.0], 1);
        let snap = tap.captured.expect("captured");
        assert_eq!(snap.heads.len(), 2);
        assert!((snap.heads[0].entropy_bits - 2.0).abs() < 1e-4);
        assert!((snap.heads[1].entropy_bits).abs() < 1e-4);
        assert!((snap.heads[1].peak_lag_ms - 120.0).abs() < 1e-3);
    }

    #[test]
    fn layer_collector_computes_finite_rms_bands_update_and_novelty() {
        let mut c = LayerCollector::new(4, 4);
        c.begin_chunk();
        let row0 = vec![1.0_f32; 32];
        let mut chunk = vec![0.0_f32; 64];
        chunk[..32].copy_from_slice(&row0);
        for (i, v) in chunk[32..64].iter_mut().enumerate() {
            *v = if i % 2 == 0 { 2.0 } else { -1.0 };
        }
        c.record(1, &chunk, 2);
        c.record(5, &chunk, 2); // multirate middle block
        assert_eq!(c.stats.len(), 2);
        assert_eq!(c.stats[0].rate_div, 1);
        assert_eq!(c.stats[1].rate_div, 2);
        assert!(c.stats[0].rms > 0.5 && c.stats[0].rms.is_finite());
        assert!(c.stats[0].novelty > 0.1);
        assert!(c.stats[1].update_ratio < 1e-5); // identical last row
        assert!(c.stats[0].bands.iter().all(|b| (0.0..=1.0).contains(b)));
    }
}
