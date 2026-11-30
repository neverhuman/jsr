//! Bounded visual history on the 16 kHz source clock. Missing model intervals stay missing.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};

use ultra_engine::telemetry::{AttentionSnapshot, LayerStat};

const SAMPLE_RATE: u64 = 16_000;
const RETAIN_SAMPLES: u64 = 20 * SAMPLE_RATE;
const AUDIO_CAP: usize = 2_400;
const MEL_CAP: usize = 2_048;
const LAYER_CAP: usize = 256;
const WORD_CAP: usize = 512;
const SEGMENT_CAP: usize = 64;
const UPDATE_CAP: usize = 128;
const SEGMENT_WORD_CAP: usize = 512;

#[derive(Debug, Clone)]
pub(super) struct AudioBin {
    pub start_sample: u64,
    pub end_sample: u64,
    pub min: f32,
    pub max: f32,
    pub rms: f32,
    pub gate_open: bool,
}

#[derive(Debug, Clone)]
pub(super) struct MelColumn {
    pub start_sample: u64,
    pub end_sample: u64,
    pub bins: Vec<f32>,
}

#[derive(Debug, Clone)]
pub(super) struct LayerColumn {
    pub start_sample: u64,
    pub end_sample: u64,
    pub stats: Vec<LayerStat>,
}

#[derive(Debug, Clone)]
pub(super) struct TimedAttention {
    pub end_sample: u64,
    pub snapshot: AttentionSnapshot,
}

#[derive(Debug, Clone)]
pub(super) struct WordUpdate {
    pub segment_id: u64,
    pub end_sample: u64,
    pub text: String,
}

/// Times are first-observed transcript updates, never forced word alignments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct WordMark {
    pub segment_id: u64,
    pub source_sample: u64,
    pub text: String,
}

#[derive(Debug, Default, Clone)]
pub(super) struct TimelineBatch {
    pub audio: VecDeque<AudioBin>,
    pub mel: VecDeque<MelColumn>,
    pub layers: VecDeque<LayerColumn>,
    pub words: VecDeque<WordUpdate>,
    pub attention: Option<TimedAttention>,
}

impl TimelineBatch {
    /// Reduce actual PCM to at most 10 ms bins, keeping absolute source boundaries.
    pub fn push_audio(&mut self, start: u64, pcm: &[i16], gate_open: bool) {
        let mut offset = 0;
        while offset < pcm.len() {
            let lo = start.saturating_add(offset as u64);
            let count = (160 - (lo % 160) as usize).min(pcm.len() - offset);
            let values = &pcm[offset..offset + count];
            let mut min = 1.0_f32;
            let mut max = -1.0_f32;
            let mut sum = 0.0_f64;
            for &sample in values {
                let value = f32::from(sample) / 32768.0;
                min = min.min(value);
                max = max.max(value);
                sum += f64::from(value).powi(2);
            }
            bounded_push(
                &mut self.audio,
                AudioBin {
                    start_sample: lo,
                    end_sample: lo.saturating_add(count as u64),
                    min,
                    max,
                    rms: (sum / count as f64).sqrt() as f32,
                    gate_open,
                },
                AUDIO_CAP,
            );
            offset += count;
        }
    }

    pub fn push_mel(&mut self, start: u64, end: u64, bins: &[f32]) {
        if start >= end || bins.is_empty() {
            return;
        }
        bounded_push(
            &mut self.mel,
            MelColumn {
                start_sample: start,
                end_sample: end,
                bins: bins.iter().take(128).map(|&v| finite_unit(v)).collect(),
            },
            MEL_CAP,
        );
    }

    pub fn push_layers(&mut self, start: u64, end: u64, stats: &[LayerStat]) {
        if start >= end || stats.is_empty() {
            return;
        }
        bounded_push(
            &mut self.layers,
            LayerColumn {
                start_sample: start,
                end_sample: end,
                stats: stats.iter().take(64).cloned().map(clean_stat).collect(),
            },
            LAYER_CAP,
        );
    }

    pub fn push_words(&mut self, id: u64, end: u64, text: &str) {
        bounded_push(
            &mut self.words,
            WordUpdate {
                segment_id: id,
                end_sample: end,
                text: text
                    .split_whitespace()
                    .take(SEGMENT_WORD_CAP)
                    .map(clean_word)
                    .collect::<Vec<_>>()
                    .join(" "),
            },
            UPDATE_CAP,
        );
    }

    pub fn set_attention(&mut self, end: u64, mut snapshot: AttentionSnapshot) {
        snapshot.heads.truncate(32);
        for head in &mut snapshot.heads {
            head.weights.truncate(512);
            head.weights.iter_mut().for_each(|v| *v = finite_unit(*v));
            head.entropy_bits = finite_positive(head.entropy_bits);
            head.peak_lag_ms = finite_positive(head.peak_lag_ms);
        }
        if self
            .attention
            .as_ref()
            .is_none_or(|old| end >= old.end_sample)
        {
            self.attention = Some(TimedAttention {
                end_sample: end,
                snapshot,
            });
        }
    }
}

#[derive(Debug, Default, Clone)]
struct SegmentWords {
    observed_at: u64,
    marks: Vec<WordMark>,
}

#[derive(Debug, Clone)]
pub(super) struct Timeline {
    pub audio: VecDeque<AudioBin>,
    pub mel: VecDeque<MelColumn>,
    pub layers: VecDeque<LayerColumn>,
    pub words: VecDeque<WordMark>,
    pub attention: Option<TimedAttention>,
    pub end_sample: u64,
    pub window_samples: u64,
    segments: BTreeMap<u64, SegmentWords>,
}

impl Default for Timeline {
    fn default() -> Self {
        Self {
            audio: VecDeque::new(),
            mel: VecDeque::new(),
            layers: VecDeque::new(),
            words: VecDeque::new(),
            attention: None,
            end_sample: 0,
            window_samples: 8 * SAMPLE_RATE,
            segments: BTreeMap::new(),
        }
    }
}

impl Timeline {
    /// The first window has fixed scale and blank future; later windows scroll.
    pub fn window(&self) -> (u64, u64) {
        (
            self.end_sample.saturating_sub(self.window_samples),
            self.end_sample.max(self.window_samples),
        )
    }

    pub fn zoom_in(&mut self) {
        self.window_samples = (self.window_samples / 2).max(2 * SAMPLE_RATE);
    }

    pub fn zoom_out(&mut self) {
        self.window_samples = self.window_samples.saturating_mul(2).min(RETAIN_SAMPLES);
    }

    pub fn ingest(&mut self, batch: TimelineBatch, end_sample: u64) {
        self.end_sample = self.end_sample.max(end_sample);
        let cutoff = self.end_sample.saturating_sub(RETAIN_SAMPLES);
        prune(&mut self.audio, cutoff);
        prune(&mut self.mel, cutoff);
        prune(&mut self.layers, cutoff);
        for mut value in batch.audio {
            value.min = finite_signed(value.min);
            value.max = finite_signed(value.max).max(value.min);
            value.rms = finite_unit(value.rms);
            insert_interval(&mut self.audio, value, cutoff, AUDIO_CAP);
        }
        for mut value in batch.mel {
            value.bins.truncate(128);
            value.bins.iter_mut().for_each(|v| *v = finite_unit(*v));
            if !value.bins.is_empty() {
                insert_interval(&mut self.mel, value, cutoff, MEL_CAP);
            }
        }
        for mut value in batch.layers {
            value.stats.truncate(64);
            value.stats = value.stats.into_iter().map(clean_stat).collect();
            if !value.stats.is_empty() {
                insert_interval(&mut self.layers, value, cutoff, LAYER_CAP);
            }
        }
        for update in batch.words.into_iter().take(UPDATE_CAP) {
            self.update_words(update, cutoff);
        }
        self.segments.retain(|_, words| words.observed_at >= cutoff);
        while self.segments.len() > SEGMENT_CAP {
            let oldest = self
                .segments
                .iter()
                .min_by_key(|(_, v)| v.observed_at)
                .map(|(&id, _)| id);
            if let Some(id) = oldest {
                self.segments.remove(&id);
            }
        }
        let mut words: Vec<_> = self
            .segments
            .values()
            .flat_map(|s| s.marks.iter())
            .filter(|w| w.source_sample >= cutoff && w.source_sample <= self.end_sample)
            .cloned()
            .collect();
        words.sort_by_key(|w| w.source_sample);
        self.words = words
            .into_iter()
            .rev()
            .take(WORD_CAP)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        if let Some(value) = batch.attention {
            if value.end_sample >= cutoff
                && value.end_sample <= self.end_sample
                && self
                    .attention
                    .as_ref()
                    .is_none_or(|old| value.end_sample >= old.end_sample)
            {
                let mut clean = TimelineBatch::default();
                clean.set_attention(value.end_sample, value.snapshot);
                self.attention = clean.attention;
            }
        }
        if self
            .attention
            .as_ref()
            .is_some_and(|v| v.end_sample < cutoff)
        {
            self.attention = None;
        }
    }

    fn update_words(&mut self, update: WordUpdate, cutoff: u64) {
        if update.end_sample < cutoff || update.end_sample > self.end_sample {
            return;
        }
        let state = self.segments.entry(update.segment_id).or_default();
        if update.end_sample < state.observed_at {
            return;
        }
        let tokens: Vec<_> = update
            .text
            .split_whitespace()
            .take(SEGMENT_WORD_CAP)
            .map(clean_word)
            .filter(|s| !s.is_empty())
            .collect();
        let common = tokens
            .iter()
            .zip(&state.marks)
            .take_while(|(a, b)| **a == b.text)
            .count();
        state.marks.truncate(common);
        state
            .marks
            .extend(tokens.into_iter().skip(common).map(|text| WordMark {
                segment_id: update.segment_id,
                source_sample: update.end_sample,
                text,
            }));
        state.observed_at = update.end_sample;
    }
}

fn bounded_push<T>(queue: &mut VecDeque<T>, value: T, cap: usize) {
    while queue.len() >= cap {
        queue.pop_front();
    }
    queue.push_back(value);
}

trait SourceInterval {
    fn range(&self) -> (u64, u64);
}
macro_rules! interval {
    ($($kind:ty),+) => { $(impl SourceInterval for $kind {
        fn range(&self) -> (u64, u64) { (self.start_sample, self.end_sample) }
    })+ };
}
interval!(AudioBin, MelColumn, LayerColumn);

fn prune<T: SourceInterval>(queue: &mut VecDeque<T>, cutoff: u64) {
    queue.retain(|value| value.range().1 > cutoff);
}

/// Exact repeats replace data. Ambiguous partial overlaps keep the first observation;
/// splitting an aggregated bin would invent measurements for its remaining samples.
fn insert_interval<T: SourceInterval>(queue: &mut VecDeque<T>, value: T, cutoff: u64, cap: usize) {
    let (start, end) = value.range();
    if start >= end || end <= cutoff {
        return;
    }
    if let Some(i) = queue.iter().position(|old| old.range() == (start, end)) {
        queue[i] = value;
        return;
    }
    if queue.iter().any(|old| {
        let (lo, hi) = old.range();
        lo < end && start < hi
    }) {
        return;
    }
    let at = queue
        .iter()
        .position(|old| old.range().0 > start)
        .unwrap_or(queue.len());
    queue.insert(at, value);
    while queue.len() > cap {
        queue.pop_front();
    }
}

fn finite_unit(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}
fn finite_signed(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}
fn finite_positive(value: f32) -> f32 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}
fn clean_word(word: &str) -> String {
    word.chars().filter(|c| !c.is_control()).take(64).collect()
}
fn clean_stat(mut stat: LayerStat) -> LayerStat {
    stat.rms = finite_positive(stat.rms);
    stat.peak_abs = finite_positive(stat.peak_abs);
    stat.update_ratio = finite_positive(stat.update_ratio);
    stat.novelty = finite_unit(stat.novelty);
    stat.sparsity = finite_unit(stat.sparsity);
    stat.bands.iter_mut().for_each(|v| *v = finite_unit(*v));
    stat
}

#[cfg(test)]
#[path = "timeline_tests.rs"]
mod tests;
