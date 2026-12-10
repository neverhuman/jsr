//! v6 W0.2 probe: per-call CPU cost of the two sleep detectors on room-noise-like input.
//! Earshot runs every 256 samples (16 ms), Sentinel0 every 160 (10 ms).
//!
//! cargo run --release -p isosyll --example sleep_cost
use std::time::Instant;

use ultra_gate::{GateConfig, Sentinel0, HOP};

fn main() {
    let mut seed = 0x2026_1210_u64;
    let mut noise = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((seed >> 33) % 65) as i16 - 32 // about -60 dBFS white noise
    };
    let secs = 600usize; // ten minutes of audio
    let pcm: Vec<i16> = (0..secs * 16_000).map(|_| noise()).collect();

    let mut det = earshot::Detector::default_boxed();
    let t = Instant::now();
    let mut speech = 0usize;
    for f in pcm.chunks_exact(256) {
        let frame: &[i16; 256] = f.try_into().expect("256");
        if det.predict_i16(frame) >= 0.5 {
            speech += 1;
        }
    }
    let e = t.elapsed().as_secs_f64();

    let mut s0 = Sentinel0::new(GateConfig::default());
    let t = Instant::now();
    let mut hot = 0usize;
    for h in pcm.chunks_exact(HOP) {
        let hop: &[i16; HOP] = h.try_into().expect("hop");
        if s0.push_hop(hop).hot {
            hot += 1;
        }
    }
    let s = t.elapsed().as_secs_f64();
    println!(
        "{{\"audio_s\":{secs},\"earshot_cpu_s\":{e:.4},\"earshot_core_share\":{:.5},\"earshot_us_per_frame\":{:.2},\"earshot_speech_frames\":{speech},\"sentinel_cpu_s\":{s:.4},\"sentinel_core_share\":{:.6},\"sentinel_us_per_hop\":{:.3},\"sentinel_hot_hops\":{hot}}}",
        e / secs as f64,
        e * 1e6 / (pcm.len() / 256) as f64,
        s / secs as f64,
        s * 1e6 / (pcm.len() / HOP) as f64
    );
}
