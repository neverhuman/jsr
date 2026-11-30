//! Reblocking and journal witnesses, independent of the live segmenter.

use super::*;

#[test]
fn preallocated_journal_wrap_copies_exact_absolute_ranges() {
    let mut journal = Journal::new(9);
    for sample in 0..27_i16 {
        journal.push(sample).expect("append");
    }
    assert_eq!(journal.capacity() * std::mem::size_of::<i16>(), 18);
    assert_eq!((journal.base(), journal.end(), journal.len()), (18, 27, 9));
    let mut pcm = [0; 7];
    journal.copy(20, &mut pcm).expect("retained range");
    assert_eq!(pcm, [20, 21, 22, 23, 24, 25, 26]);
    assert!(journal.copy(17, &mut pcm).is_err());
    assert!(journal.copy(21, &mut pcm).is_err());
    assert_eq!(
        Route::new(true).journal.capacity() * std::mem::size_of::<i16>(),
        960_000
    );
}

#[test]
fn detector_reblocking_is_invariant_to_random_packet_boundaries() {
    let mut random = 79_u32;
    let input: Vec<i16> = (0..77_331)
        .map(|i| {
            random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            if (20_000..31_000).contains(&i) {
                (random >> 19) as i16
            } else {
                0
            }
        })
        .collect();
    let run = |packets: &[usize]| {
        let mut detectors = Detectors::default();
        let mut cursor = 0;
        let mut trace = Vec::new();
        let mut packet_index = 0;
        while cursor < input.len() {
            let packet = packets[packet_index % packets.len()].min(input.len() - cursor);
            for (offset, sample) in input[cursor..cursor + packet].iter().enumerate() {
                let end = (cursor + offset + 1) as u64;
                let detection = detectors.push(*sample, end).expect("detectors");
                if detection.earshot || detection.sentinel || detection.startup_audible {
                    trace.push((
                        end,
                        detection.earshot,
                        detection.sentinel,
                        detection.startup_audible,
                    ));
                }
            }
            cursor += packet;
            packet_index += 1;
        }
        let tail = detectors.finish().expect("tail");
        (
            trace,
            tail.earshot,
            tail.sentinel,
            detectors.earshot_frames,
            detectors.sentinel_hops,
            detectors.padded_earshot_samples,
            detectors.padded_sentinel_samples,
        )
    };
    let exact = run(&[320]);
    assert_eq!(run(&[1, 73, 127, 591, 1_379, 160, 256]), exact);
    assert_eq!(exact.3, (input.len() as u64).div_ceil(256));
    assert_eq!(exact.4, (input.len() as u64).div_ceil(160));
}

#[test]
fn sub_floor_noise_stays_asleep_and_later_impulse_is_conservatively_routed() {
    let (mut route, _) = controlled(true, 0.0);
    let noise: Vec<i16> = (0..48_000).map(|i| (i % 7) as i16 - 3).collect();
    for packet in noise.chunks(73) {
        route.ingest(packet).expect("sub-floor noise");
        assert!(!route.has_work());
    }
    let mut impulse = [0; 320];
    impulse[20] = 20_000;
    route.ingest(&impulse).expect("isolated impulse");
    assert_eq!(route.stats().last_wake_reason, Some(WakeReason::Sentinel));
    drain(&mut route, false, false);
    conservation(&route);
}
