//! v6 W1: W4 (mid-rise, K2 kernel) vs INT8 `gemm_i8` on the d384 encoder's real GEMM shapes.
//! Checks bit-exactness against the int8 oracle, then times each shape cache-hot and a
//! whole-encoder sweep (16 blocks' GEMMs plus `stem.out`) at M = 1 / 2 / 4.
//!
//! cargo run --release -p ultra-engine --example w4_bench -- [reps]
use std::time::Instant;

use ultra_engine::kernels::{gemm_i8, quantize_row, Isa};
use ultra_engine::quant::{gemm_w4, PackedI8, PackedW4};

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *s >> 33
}

fn layer(n: usize, k: usize, seed: &mut u64) -> (PackedW4, PackedI8) {
    let w: Vec<f32> = (0..n * k)
        .map(|_| (lcg(seed) % 2001) as f32 * 1e-4 - 0.1)
        .collect();
    let b: Vec<f32> = (0..n).map(|_| (lcg(seed) % 200) as f32 * 1e-3).collect();
    let w4 = PackedW4::quantize_rtn(&w, n, k, Some(&b)).expect("w4");
    let i8 = w4.to_packed_i8();
    (w4, i8)
}

struct Acts {
    a: Vec<i8>,
    sa: Vec<f32>,
    ca: Vec<f32>,
}

fn acts(m: usize, k: usize, seed: &mut u64, isa: Isa) -> Acts {
    let mut a = vec![0i8; m * k];
    let (mut sa, mut ca) = (vec![0f32; m], vec![0f32; m]);
    for r in 0..m {
        let x: Vec<f32> = (0..k)
            .map(|_| (lcg(seed) % 2001) as f32 * 1e-3 - 0.6)
            .collect();
        let (s, c) = quantize_row(isa, &x, &mut a[r * k..(r + 1) * k]);
        sa[r] = s;
        ca[r] = c;
    }
    Acts { a, sa, ca }
}

fn main() {
    let reps: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(200);
    let isa = Isa::detect();
    let mut seed = 0x5151_2027_u64;
    // (name, n, k, count per encoder)
    let shapes: [(&str, usize, usize, usize); 7] = [
        ("ff_w1 384->1536", 1536, 384, 32),
        ("ff_w2 1536->384", 384, 1536, 32),
        ("qkv 384->1152", 1152, 384, 16),
        ("att_out 384->384", 384, 384, 16),
        ("pw1 384->768", 768, 384, 16),
        ("pw2 384->384", 384, 384, 16),
        ("stem_out 2432->384", 384, 2432, 1),
    ];
    println!("{{\"kind\":\"meta\",\"isa\":\"{isa:?}\",\"reps\":{reps}}}");
    for &(name, n, k, _) in &shapes {
        let (w4, w8) = layer(n, k, &mut seed);
        for m in [1usize, 2, 4] {
            let x = acts(m, k, &mut seed, isa);
            let mut o4 = vec![0f32; m * n];
            let mut o8 = vec![0f32; m * n];
            gemm_w4(isa, &w4, &x.a, &x.sa, &x.ca, m, &mut o4);
            gemm_i8(isa, &w8, &x.a, &x.sa, &x.ca, m, &mut o8);
            let exact = o4.iter().zip(&o8).all(|(p, q)| p.to_bits() == q.to_bits());
            assert!(exact, "not bit-exact: {name} m={m}");
            let mut best = [f64::MAX; 2];
            for _ in 0..5 {
                let t = Instant::now();
                for _ in 0..reps {
                    gemm_i8(isa, &w8, &x.a, &x.sa, &x.ca, m, &mut o8);
                }
                best[0] = best[0].min(t.elapsed().as_secs_f64() / reps as f64);
                let t = Instant::now();
                for _ in 0..reps {
                    gemm_w4(isa, &w4, &x.a, &x.sa, &x.ca, m, &mut o4);
                }
                best[1] = best[1].min(t.elapsed().as_secs_f64() / reps as f64);
            }
            let macs = (m * n * k) as f64;
            println!(
                "{{\"shape\":\"{name}\",\"m\":{m},\"exact\":true,\"i8_ns\":{:.0},\"w4_ns\":{:.0},\"i8_gmacs\":{:.1},\"w4_gmacs\":{:.1},\"speedup\":{:.3}}}",
                best[0] * 1e9,
                best[1] * 1e9,
                macs / best[0] * 1e-9,
                macs / best[1] * 1e-9,
                best[0] / best[1]
            );
        }
    }
    let mut mats = Vec::new();
    for &(_, n, k, count) in &shapes {
        for _ in 0..count {
            mats.push(layer(n, k, &mut seed));
        }
    }
    let b8: usize = mats
        .iter()
        .map(|(_, w)| w.n().div_ceil(16) * 16 * w.kp())
        .sum();
    let b4: usize = mats.iter().map(|(w, _)| w.bytes()).sum();
    println!(
        "{{\"kind\":\"sweep\",\"matrices\":{},\"int8_mb\":{:.2},\"w4_mb\":{:.2}}}",
        mats.len(),
        b8 as f64 / 1e6,
        b4 as f64 / 1e6
    );
    for m in [1usize, 2, 4] {
        let xs: Vec<Acts> = mats
            .iter()
            .map(|(w, _)| acts(m, w.kp(), &mut seed, isa))
            .collect();
        let mut out = vec![0f32; 4 * 1536];
        let (mut t8, mut t4) = (Vec::new(), Vec::new());
        for _ in 0..31 {
            let t = Instant::now();
            for ((_, w8), x) in mats.iter().zip(&xs) {
                gemm_i8(isa, w8, &x.a, &x.sa, &x.ca, m, &mut out[..m * w8.n()]);
            }
            t8.push(t.elapsed().as_secs_f64());
            let t = Instant::now();
            for ((w4, _), x) in mats.iter().zip(&xs) {
                gemm_w4(isa, w4, &x.a, &x.sa, &x.ca, m, &mut out[..m * w4.n()]);
            }
            t4.push(t.elapsed().as_secs_f64());
        }
        t8.sort_by(f64::total_cmp);
        t4.sort_by(f64::total_cmp);
        let (a, b) = (t8[15], t4[15]);
        println!(
            "{{\"kind\":\"sweep_step\",\"m\":{m},\"i8_ms\":{:.3},\"w4_ms\":{:.3},\"speedup\":{:.3}}}",
            a * 1e3,
            b * 1e3,
            a / b
        );
    }
}
