//! Tests for `rational-polyphase-v1` resampler, stereo channel policy, and reset-only regime router.

use ultra_frontend::{analyze_stereo_channels, to_mono_with_policy, ChannelPolicy, Resampler16k};

#[test]
fn resampler_44k1_exact_count_and_packet_invariance() {
    // 10 s at 44,100 Hz -> exact 160,000 samples regardless of packetization (fixes 160,001 drift).
    let n = 441_000usize;
    let pcm: Vec<i16> = (0..n)
        .map(|i| {
            let t = (i as f64) / 44_100.0;
            ((2.0 * std::f64::consts::PI * 440.0 * t).sin() * 14_000.0) as i16
        })
        .collect();

    let mut r_oneshot = Resampler16k::new(44_100).expect("44.1k");
    assert!(r_oneshot.uses_polyphase_table());
    assert!(r_oneshot.delay_ms() <= 3.0);
    let mut y_oneshot = r_oneshot.push(&pcm);
    y_oneshot.extend(r_oneshot.flush());
    assert_eq!(y_oneshot.len(), 160_000);

    let mut r_20ms = Resampler16k::new(44_100).expect("44.1k");
    let mut y_20ms = Vec::with_capacity(160_000);
    for pkt in pcm.chunks(882) {
        y_20ms.extend(r_20ms.push(pkt));
    }
    y_20ms.extend(r_20ms.flush());
    assert_eq!(y_20ms, y_oneshot);

    let mut r_odd = Resampler16k::new(44_100).expect("44.1k");
    let mut y_odd = Vec::with_capacity(160_000);
    for pkt in pcm.chunks(317) {
        y_odd.extend(r_odd.push(pkt));
    }
    y_odd.extend(r_odd.flush());
    assert_eq!(y_odd, y_oneshot);
}

#[test]
fn resampler_192k_and_48k_stopband_rejection_beats_60db() {
    for &rate in &[48_000u32, 96_000, 192_000] {
        let n = rate as usize; // 1.0 s
        let mut r_stop = Resampler16k::new(rate).expect("rate");
        assert!(r_stop.uses_polyphase_table());
        assert!(r_stop.delay_ms() <= 3.0);

        // 10 kHz tone (above 8 kHz Nyquist -> would alias to 6 kHz without proper anti-aliasing).
        let stop_in: Vec<i16> = (0..n)
            .map(|i| {
                let t = (i as f64) / f64::from(rate);
                ((2.0 * std::f64::consts::PI * 10_000.0 * t).sin() * 20_000.0) as i16
            })
            .collect();
        let mut stop_out = r_stop.push(&stop_in);
        stop_out.extend(r_stop.flush());
        // Measure steady-state RMS (skip 20 ms edges).
        let mid = &stop_out[320..stop_out.len() - 320];
        let rms_stop = (mid
            .iter()
            .map(|&s| f64::from(s) * f64::from(s))
            .sum::<f64>()
            / (mid.len() as f64))
            .sqrt();
        let in_rms = 20_000.0 / 2.0_f64.sqrt();
        let atten_db = 20.0 * (rms_stop.max(1e-6) / in_rms).log10();
        assert!(
            atten_db <= -60.0,
            "rate={rate} Hz: 10 kHz stopband attenuation {atten_db:.2} dB (need <= -60 dB)"
        );

        // 1 kHz passband tone preserved within 0.15 dB.
        let mut r_pass = Resampler16k::new(rate).expect("rate");
        let pass_in: Vec<i16> = (0..n)
            .map(|i| {
                let t = (i as f64) / f64::from(rate);
                ((2.0 * std::f64::consts::PI * 1_000.0 * t).sin() * 20_000.0) as i16
            })
            .collect();
        let mut pass_out = r_pass.push(&pass_in);
        pass_out.extend(r_pass.flush());
        let pmid = &pass_out[320..pass_out.len() - 320];
        let rms_pass = (pmid
            .iter()
            .map(|&s| f64::from(s) * f64::from(s))
            .sum::<f64>()
            / (pmid.len() as f64))
            .sqrt();
        let gain_db = 20.0 * (rms_pass / in_rms).log10();
        assert!(
            gain_db.abs() <= 0.15,
            "rate={rate} Hz: 1 kHz passband gain {gain_db:.3} dB (need |gain| <= 0.15 dB)"
        );
    }
}

#[test]
fn stereo_anti_phase_cancellation_detected_and_avoided() {
    let mut stereo = Vec::with_capacity(3200);
    for i in 0..1600 {
        let s =
            ((2.0 * std::f64::consts::PI * 300.0 * (i as f64) / 16_000.0).sin() * 12_000.0) as i16;
        stereo.push(s);
        stereo.push(-s); // exact anti-phase right channel
    }
    let diag = analyze_stereo_channels(&stereo).expect("analyze");
    assert!(diag.coherence < -0.99);
    assert_eq!(diag.recommended, ChannelPolicy::Left);

    let blind_mix = to_mono_with_policy(2, &stereo, ChannelPolicy::Mix).expect("mix");
    assert!(blind_mix.iter().all(|&s| s == 0));

    let auto = to_mono_with_policy(2, &stereo, ChannelPolicy::AutoCoherence).expect("auto");
    let rms = (auto
        .iter()
        .map(|&s| f64::from(s) * f64::from(s))
        .sum::<f64>()
        / (auto.len() as f64))
        .sqrt();
    assert!(
        rms > 8_000.0,
        "AutoCoherence should preserve signal, got rms={rms}"
    );
}
