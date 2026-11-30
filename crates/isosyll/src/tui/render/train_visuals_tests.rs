use super::*;
use crate::tui::scheduler::PowerMode;
use crate::tui::timeline::AudioBin;

fn app() -> App {
    App::new(
        "test mic".into(),
        "native PCM".into(),
        "test model".into(),
        "fixture".into(),
        PowerMode::Auto,
        false,
    )
}

#[test]
fn source_intervals_preserve_future_space_gaps_and_window_boundaries() {
    assert_eq!(column_range(0, 16_000, (0, 128_000), 80), Some((0, 10)));
    assert_eq!(
        column_range(64_000, 80_000, (0, 128_000), 80),
        Some((40, 50))
    );
    assert_eq!(column_range(128_000, 144_000, (0, 128_000), 80), None);
    assert_eq!(column_range(0, 0, (0, 128_000), 80), None);
    assert_eq!(column_range(0, 16_000, (16_000, 128_000), 80), None);
    let mut app = app();
    app.timeline.end_sample = 80_000;
    app.timeline.audio.push_back(AudioBin {
        start_sample: 0,
        end_sample: 16_000,
        min: -0.4,
        max: 0.6,
        rms: 0.3,
        gate_open: true,
    });
    app.timeline.audio.push_back(AudioBin {
        start_sample: 64_000,
        end_sample: 80_000,
        min: -0.2,
        max: 0.3,
        rms: 0.1,
        gate_open: true,
    });
    let columns = wave_columns(&app, 80);
    assert_eq!(columns[0], Some((-0.4, 0.6)));
    assert!(columns[10..40].iter().all(Option::is_none));
    assert!(columns[40..50].iter().all(Option::is_some));
    assert!(columns[50..].iter().all(Option::is_none));
}

#[test]
fn native_fallback_is_used_only_without_source_timeline_history() {
    let mut app = app();
    app.metrics.audio_samples = 16_000;
    app.signal.waveform = vec![-0.4, 0.5, f32::NAN, 0.2];
    let columns = wave_columns(&app, 4);
    assert_eq!(columns[0], Some((-0.4, 0.0)));
    assert_eq!(columns[1], Some((0.0, 0.5)));
    assert_eq!(columns[2], Some((0.0, 0.0)));
    app.timeline.end_sample = 256_000;
    app.timeline.audio.push_back(AudioBin {
        start_sample: 0,
        end_sample: 160,
        min: -1.0,
        max: 1.0,
        rms: 0.5,
        gate_open: true,
    });
    assert!(
        wave_columns(&app, 4).iter().all(Option::is_none),
        "expired source history must not be replaced with untimed native data"
    );
}

#[test]
fn compact_mel_pooling_preserves_formant_peaks_and_rejects_nonfinite_values() {
    let mut bins = [0.0; 80];
    bins[31] = 0.82;
    bins[32] = f32::NAN;
    bins[33] = f32::INFINITY;
    assert_eq!(pool_bin(&bins, 3, 8), 0.82);
    assert_eq!(pool_bin(&bins, 2, 8), 0.0);
    assert_eq!(pool_bin(&[], 0, 8), 0.0);
}
