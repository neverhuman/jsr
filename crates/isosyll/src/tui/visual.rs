//! Latest contiguous audio window and UI-side mailbox sampling; capture never calls this DSP.

use std::sync::{Arc, Mutex};

use super::app::{App, TuiPhase};
use super::scheduler::Scheduler;
use super::session::Visual;
use super::telemetry::{SignalMeter, Spectrum};

pub(super) const AUDIO_WINDOW_SAMPLES: usize = 1_024;

pub(super) fn append_audio_window(window: &mut Vec<f32>, pcm: &[i16]) {
    let pcm = &pcm[pcm.len().saturating_sub(AUDIO_WINDOW_SAMPLES)..];
    let remove = (window.len() + pcm.len()).saturating_sub(AUDIO_WINDOW_SAMPLES);
    window.drain(..remove);
    window.extend(pcm.iter().map(|&sample| f32::from(sample) / 32768.0));
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sample_latest(
    app: &mut App,
    visual: &Arc<Mutex<Visual>>,
    meter: &mut SignalMeter,
    spectrum: &mut Spectrum,
    scheduler: &mut Scheduler,
    now_ms: u64,
    last_packet: &mut u64,
    fft_analyses: &mut u64,
) {
    // Release the live worker's mailbox lock before metering, sorting, FFT, or rendering.
    let snapshot = match visual.lock() {
        Ok(value) => value.clone(),
        Err(_) => return,
    };
    app.metrics.audio_samples = snapshot.samples_16k;
    app.metrics.source_age_ms = snapshot
        .published_at
        .map(|when| when.elapsed().as_secs_f64() * 1_000.0);
    if snapshot.packets == *last_packet {
        return;
    }
    *last_packet = snapshot.packets;
    meter.update(&snapshot.samples);
    app.signal = meter.snapshot();
    app.signal.peak = snapshot.native.peak;
    app.signal.rms = snapshot.native.rms;
    app.signal.clipped = snapshot.native.clipped;
    if snapshot.meaningful {
        scheduler.activity(now_ms);
    }
    if scheduler.spectrum_due(now_ms, app.spectrum) {
        spectrum.replace_window(&snapshot.samples);
        app.push_spectrum(spectrum.analyze());
        *fft_analyses += 1;
    }
    app.metrics.backlog = snapshot.backlog;
    app.metrics.endpoint_remaining_ms = snapshot.endpoint_ms;
    if app.metrics.live_decode_calls != snapshot.live_decode_calls {
        app.metrics.chunk_p50_ms = super::percentile(&snapshot.chunk_ms, 0.5).unwrap_or(0.0);
        app.metrics.chunk_p95_ms = super::percentile(&snapshot.chunk_ms, 0.95).unwrap_or(0.0);
        app.metrics.live_decode_calls = snapshot.live_decode_calls;
    }
    if let Some(row) = app
        .history
        .iter_mut()
        .find(|row| row.id == snapshot.current_id && row.phase == TuiPhase::Provisional)
    {
        row.start_sample = snapshot.range.0;
        row.end_sample = snapshot.range.1;
    }
}

pub(super) fn source_time(samples: u64) -> String {
    let millis = samples / 16;
    format!(
        "{:02}:{:02}.{:03}",
        millis / 60_000,
        (millis / 1_000) % 60,
        millis % 1_000
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rolling_window_retains_latest_contiguous_samples_across_twenty_ms_packets() {
        let mut window = Vec::with_capacity(AUDIO_WINDOW_SAMPLES);
        for packet in 0..6 {
            let pcm: Vec<i16> = (packet * 320..(packet + 1) * 320).collect();
            append_audio_window(&mut window, &pcm);
        }
        let expected: Vec<_> = (1_920 - 1_024..1_920)
            .map(|sample| sample as f32 / 32768.0)
            .collect();
        assert_eq!(window, expected);
        assert_eq!(source_time(16_000 * 61 + 8_000), "01:01.500");
    }
}
