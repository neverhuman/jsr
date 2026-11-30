use super::*;

fn test_device(name: &str, rate: u32) -> DeviceIdentity {
    DeviceIdentity {
        os: "linux".into(),
        backend: "pipe".into(),
        device_id: Some("hw:2,0".into()),
        device_name: name.into(),
        sample_rate_hz: rate,
        channels: 1,
        sample_format: "i16".into(),
        channel_policy: "mono".into(),
    }
}

fn synth_multitone(freqs: &[f32], amp: f32, gate_silence: bool) -> Vec<i16> {
    let mut out = Vec::with_capacity(16_000);
    for i in 0..16_000 {
        if gate_silence && i < 8_000 {
            out.push(0);
            continue;
        }
        let t = i as f32 / 16_000.0;
        let mut sum = 0.0_f32;
        for &f in freqs {
            sum += (2.0 * std::f32::consts::PI * f * t).sin();
        }
        out.push(((sum / freqs.len() as f32) * amp * 32767.0) as i16);
    }
    out
}

#[test]
fn device_identity_is_deterministic_and_isolates_mics() {
    let a = test_device("Shure MV7", 48_000);
    let b = test_device("Shure MV7", 48_000);
    let c = test_device("AirPods Pro", 16_000);
    assert_eq!(a.chain_revision_id(), b.chain_revision_id());
    assert_ne!(a.chain_revision_id(), c.chain_revision_id());

    let tmp = tempfile::tempdir().unwrap();
    let store = ProfileStore::new(tmp.path());
    let p1 = store
        .open_or_create_for_device("ben", a.clone(), 1000)
        .unwrap();
    let p2 = store.open_or_create_for_device("ben", b, 2000).unwrap();
    let p3 = store.open_or_create_for_device("ben", c, 3000).unwrap();
    assert_eq!(p1.profile_id, p2.profile_id);
    assert_ne!(p1.profile_id, p3.profile_id);
    assert_eq!(store.list_profiles().unwrap().len(), 2);
}

#[test]
fn acoustic_signature_detects_hfp_bandwidth_drop_and_nc_gating() {
    let wideband = synth_multitone(&[400.0, 1200.0, 3900.0, 7000.0], 0.3, false);
    let hfp_narrow = synth_multitone(&[400.0, 1200.0], 0.3, false);
    let gated_nc = synth_multitone(&[400.0, 1200.0, 3900.0, 7000.0], 0.3, true);

    let sig_wide = AcousticSignature::measure_pcm16k(&wideband);
    let sig_hfp = AcousticSignature::measure_pcm16k(&hfp_narrow);
    let sig_nc = AcousticSignature::measure_pcm16k(&gated_nc);

    assert!(sig_wide.bw_rolloff_hz >= 5_400.0);
    assert!(sig_wide.compare(&sig_wide).badge().starts_with("LOCKED"));
    assert!(
        sig_wide.compare(&sig_hfp).is_mismatch(),
        "expected mismatch: wide={sig_wide:?} hfp={sig_hfp:?} cmp={:?}",
        sig_wide.compare(&sig_hfp)
    );
    assert!(sig_nc.gate_frac >= 0.45);
    assert!(sig_nc.snr_db.is_none()); // Honest noise-canceller handling!
}
