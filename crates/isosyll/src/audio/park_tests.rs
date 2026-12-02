//! Synthetic PCM only: no devices, playback or model loading.

use super::*;

fn streaming_reference(pcm: &[i16], rate: u32) -> Vec<i16> {
    // The existing resampler's f64 phase is reduced after each push. A bulk
    // push can round differently at an exact 44.1k endpoint, including one
    // extra padding sample. Compare the specified 20ms acquisition stream,
    // while independently checking its integer source-duration bound.
    let mut filter = Resampler16k::new(rate).unwrap();
    let mut output = Vec::new();
    for batch in pcm.chunks(rate.div_ceil(50) as usize) {
        output.extend(filter.push(batch));
    }
    output.extend(filter.flush());
    assert_eq!(
        output.len() as u64,
        (pcm.len() as u64 * 16_000).div_ceil(u64::from(rate)),
        "streaming reference duration at {rate}"
    );
    output
}

fn assert_pcm(actual: &[i16], expected: &[i16], context: &str) {
    assert_eq!(actual.len(), expected.len(), "sample count: {context}");
    let mismatch = actual
        .iter()
        .zip(expected)
        .enumerate()
        .find(|(_, (a, b))| a != b);
    assert!(
        mismatch.is_none(),
        "first PCM mismatch {mismatch:?}: {context}"
    );
}

fn drain(source: &mut AudioSource, now: Instant) -> Vec<i16> {
    let mut pcm = Vec::new();
    loop {
        match source.poll_at(now).unwrap() {
            AudioPoll::Packet(packet) => pcm.extend(packet.pcm),
            AudioPoll::Eof => return pcm,
            other => panic!("unexpected drain state: {other:?}"),
        }
    }
}

#[test]
fn replay_park_drains_once_and_resume_preserves_native_cursor_across_epochs() {
    for rate in [16_000, 44_100, 48_000] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("synthetic.wav");
        let pcm: Vec<i16> = (0..rate / 3 + 53).map(|i| (i % 17000) as i16).collect();
        ultra_frontend::write_wav_pcm16(&path, rate, &pcm).unwrap();
        let mut source = AudioSource::open(Some(&path), None).unwrap();
        let now = Instant::now() + Duration::from_secs(1000);
        let mut consumed_native = 0;
        let mut emitted = 0;
        let mut prior_fence = 0;
        for _ in 0..3 {
            let AudioPoll::Packet(first) = source.poll_at(now).unwrap() else {
                panic!("expected packet")
            };
            let mut actual = first.pcm;
            let fence = source.training_fence_16k();
            assert!(fence >= prior_fence);
            source.park().unwrap();
            assert!(source.resume().is_err(), "must drain before resuming");
            actual.extend(drain(&mut source, now));
            assert!(matches!(source.poll_at(now).unwrap(), AudioPoll::Eof));
            let end_native = source.input_frames() as usize;
            let expected = streaming_reference(&pcm[consumed_native..end_native], rate);
            assert_pcm(
                &actual,
                &expected,
                &format!("rate {rate}, native start {consumed_native}"),
            );
            consumed_native = end_native;
            emitted += actual.len() as u64;
            source.resume().unwrap();
            assert_eq!(source.output_samples, emitted);
            assert!(source.training_fence_16k() >= fence);
            prior_fence = source.training_fence_16k();
        }
        let actual = drain(&mut source, now);
        let expected = streaming_reference(&pcm[consumed_native..], rate);
        assert_pcm(&actual, &expected, "unread file cursor must not rewind");
        assert_eq!(source.input_frames(), pcm.len() as u64);
    }
}

#[test]
fn closed_callback_queue_backlog_and_resampler_tail_preserve_the_accepted_prefix() {
    for rate in [16_000, 44_100, 48_000] {
        let (mut writer, mut reader) = queue::capture_queue(rate, 1);
        let pcm: Vec<i16> = (0..rate / 4 + 17).map(|i| (i % 21000) as i16).collect();
        writer.push(&pcm, |sample| Some((sample, false)));
        assert_eq!(reader.backlog(), pcm.len());
        drop(writer); // native handle closure prevents further callback acceptance
        let mut actual = Vec::new();
        let mut accepted_native = Vec::new();
        let mut filter = Resampler16k::new(rate).unwrap();
        while let Some(batch) = reader.read(rate.div_ceil(50) as usize).unwrap() {
            accepted_native.extend_from_slice(&batch.pcm);
            assert_eq!(batch.frames as usize, accepted_native.len());
            actual.extend(filter.push(&batch.pcm));
        }
        actual.extend(filter.flush());
        assert_eq!(reader.backlog(), 0);
        assert!(reader.failure().is_none());
        assert_pcm(
            &accepted_native,
            &pcm,
            "every accepted native frame must drain unchanged",
        );
        let expected_pcm = streaming_reference(&pcm, rate);
        assert_pcm(&actual, &expected_pcm, &format!("native backlog at {rate}"));
    }
}

#[test]
fn resume_format_requires_same_device_rate_channels_and_sample_format() {
    let original = AudioFormat {
        label: "synthetic".into(),
        sample_rate: 48_000,
        channels: 2,
        sample_format: "F32".into(),
        is_microphone: true,
        device_id: Some("stable-id".into()),
    };
    assert!(same_input_format(&original, &original));
    for changed in [
        AudioFormat {
            device_id: Some("other-id".into()),
            ..original.clone()
        },
        AudioFormat {
            sample_rate: 44_100,
            ..original.clone()
        },
        AudioFormat {
            channels: 1,
            ..original.clone()
        },
        AudioFormat {
            sample_format: "I16".into(),
            ..original.clone()
        },
    ] {
        assert!(!same_input_format(&original, &changed));
    }
}

#[test]
fn mark_disconnected_preserves_fence_and_allows_stop_pause_and_park() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("synthetic.wav");
    let pcm: Vec<i16> = (0..48_000 / 2).map(|i| (i % 1000) as i16).collect();
    ultra_frontend::write_wav_pcm16(&path, 48_000, &pcm).unwrap();
    let mut source = AudioSource::open(Some(&path), None).unwrap();
    let now = Instant::now() + Duration::from_secs(10);
    assert!(matches!(source.poll_at(now).unwrap(), AudioPoll::Packet(_)));
    let fence_before = source.training_fence_16k();
    source.mark_disconnected();
    assert!(source.training_fence_16k() >= fence_before);
    assert!(source.set_paused(true).is_ok());
    assert!(source.stop().is_ok());
    assert!(source.park().is_ok());
    assert!(AudioError::Disconnected.is_recoverable_disconnect());
    assert!(!AudioError::PermissionDenied.is_recoverable_disconnect());
    assert!(AudioError::PermissionDenied.is_permission_denied());
    assert!(!AudioError::Disconnected.is_permission_denied());
}
