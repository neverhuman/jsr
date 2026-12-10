//! Cross-ISA bit-exact (`0-ULP`) parity lock for the v6 causal audio frontend.
//!
//! Computes exact FNV-1a 64-bit hashes over `to_le_bytes()` / `to_bits()` for:
//! 1. `Resampler16k` (`rational-polyphase-v1`) at 48 kHz -> 16 kHz and 44.1 kHz -> 16 kHz
//! 2. `analyze_stereo_channels` + `to_mono_with_policy` anti-phase stereo cancellation handling
//! 3. `StreamingCochleaV6` (Ch0 `log_mel`, Ch1 `dual_pcen`, Ch2 `transient_10ms`, `phase_if8`)
//! 4. `RegimeEstimator` (reset-only Do-No-Harm regime classification)
//!
//! Because every stage uses `#![forbid(unsafe_code)]` portable IEEE-754 arithmetic with zero
//! `libm` calls, these golden digests must match bit-for-bit across `x86_64` (glibc/musl) and
//! `aarch64` (NEON / Apple Silicon).

use std::sync::Arc;

use ultra_frontend::mel::MEL_BINS;
use ultra_frontend::{
    analyze_stereo_channels, to_mono_with_policy, ChannelPolicy, CochleaV6Config, GlobalCmvn,
    RegimeConfig, RegimeEstimator, Resampler16k, ResetBoundary, StreamingCochleaV6,
    TrainerMelConfig,
};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn hash_i16(samples: &[i16]) -> u64 {
    let mut h = FNV_OFFSET;
    for &s in samples {
        h = fnv_update(h, &s.to_le_bytes());
    }
    h
}

fn hash_f32(vals: &[f32]) -> u64 {
    let mut h = FNV_OFFSET;
    for &v in vals {
        h = fnv_update(h, &v.to_bits().to_le_bytes());
    }
    h
}

/// Deterministic PRNG (xorshift64*) + multi-harmonic chirp/plosive test signal (zero `libm`).
fn deterministic_pcm(len: usize, seed: u64) -> Vec<i16> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let r = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        let noise = ((r >> 48) as i16) / 12;
        let period = 64 + ((i / 160) % 7) * 11;
        let phase = i % period;
        let tri = if phase < period / 2 {
            ((phase as i32 * 24_000) / (period as i32 / 2)) - 12_000
        } else {
            12_000 - (((phase - period / 2) as i32 * 24_000) / (period as i32 - period as i32 / 2))
        };
        let burst = if (i % 1600) < 48 { 8_000 } else { 0 };
        let val = (tri + i32::from(noise) + burst).clamp(-32_000, 32_000) as i16;
        out.push(val);
    }
    out
}

#[test]
fn cross_isa_0ulp_parity_frontend_pipeline() {
    // 1. 48 kHz -> 16 kHz and 44.1 kHz -> 16 kHz polyphase resampler + chunk invariance
    let src48 = deterministic_pcm(24_000, 0x1234_5678_9abc_def0);
    let mut r48_one = Resampler16k::new(48_000).expect("48k resampler");
    let mut y48_one = r48_one.push(&src48);
    y48_one.extend(r48_one.flush());

    let mut r48_chunked = Resampler16k::new(48_000).expect("48k resampler");
    let mut y48_chunked = Vec::new();
    for ch in src48.chunks(371) {
        y48_chunked.extend(r48_chunked.push(ch));
    }
    y48_chunked.extend(r48_chunked.flush());
    assert_eq!(
        y48_one, y48_chunked,
        "48 kHz resampler must be chunk-invariant"
    );

    let src44 = deterministic_pcm(22_050, 0x0fed_cba9_8765_4321);
    let mut r44 = Resampler16k::new(44_100).expect("44.1k resampler");
    let mut y44 = r44.push(&src44);
    y44.extend(r44.flush());

    // 2. Anti-phase stereo channel policy
    let mut stereo = Vec::with_capacity(y48_one.len() * 2);
    for &s in &y48_one {
        stereo.push(s);
        stereo.push(s.saturating_neg());
    }
    let diag = analyze_stereo_channels(&stereo).expect("stereo diag");
    assert!(
        diag.coherence < -0.99,
        "anti-phase stereo coherence must be ~-1"
    );
    assert_eq!(diag.recommended, ChannelPolicy::Left);
    let mono = to_mono_with_policy(2, &stereo, ChannelPolicy::AutoCoherence).expect("stereo auto");
    assert_eq!(mono, y48_one);

    // 3. StreamingCochleaV6 (Ch0 log_mel, Ch1 dual_pcen, Ch2 transient_10ms, Side phase_if8)
    let mel_cfg = Arc::new(TrainerMelConfig::default_htk(GlobalCmvn::identity()).expect("htk"));
    let cfg = Arc::new(CochleaV6Config::new(Arc::clone(&mel_cfg)));
    let mut c_one = StreamingCochleaV6::new(Arc::clone(&cfg));
    let frames_one = c_one.push_i16(&mono);

    let mut c_chunked = StreamingCochleaV6::new(Arc::clone(&cfg));
    let mut frames_chunked = Vec::new();
    for ch in mono.chunks(137) {
        frames_chunked.extend(c_chunked.push_i16(ch));
    }
    assert_eq!(frames_one.len(), frames_chunked.len());
    for (a, b) in frames_one.iter().zip(frames_chunked.iter()) {
        assert_eq!(a.log_mel, b.log_mel);
        assert_eq!(a.dual_pcen, b.dual_pcen);
        assert_eq!(a.transient_10ms, b.transient_10ms);
        assert_eq!(a.phase_if8, b.phase_if8);
    }

    // 4. RegimeEstimator over deterministic positive mel energies
    let mut reg = RegimeEstimator::new(RegimeConfig::default());
    reg.reset_at_boundary(ResetBoundary::FileSegmentStart);
    let mut reg_bits = Vec::new();
    for f in &frames_one {
        let mut e = [0.0f32; MEL_BINS];
        for (dst, &lm) in e.iter_mut().zip(f.log_mel.iter()) {
            let clamped = lm.clamp(-20.0, 10.0);
            *dst = (clamped + 21.0) * (clamped + 21.0);
        }
        let est = reg.push_mel_energies(&e);
        reg_bits.push(est.snr_db);
        reg_bits.push(est.level_db);
    }

    let mut h_mel = FNV_OFFSET;
    let mut h_pcen = FNV_OFFSET;
    let mut h_trans = FNV_OFFSET;
    let mut h_phase = FNV_OFFSET;
    for f in &frames_one {
        h_mel = fnv_update(h_mel, &hash_f32(&f.log_mel).to_le_bytes());
        h_pcen = fnv_update(h_pcen, &hash_f32(&f.dual_pcen).to_le_bytes());
        h_trans = fnv_update(h_trans, &hash_f32(&f.transient_10ms).to_le_bytes());
        h_phase = fnv_update(h_phase, &hash_f32(&f.phase_if8).to_le_bytes());
    }
    let h_r48 = hash_i16(&y48_one);
    let h_r44 = hash_i16(&y44);
    let h_mono = hash_i16(&mono);
    let h_reg = hash_f32(&reg_bits);

    assert_eq!(frames_one.len(), 48);
    // Exact cross-ISA 0-ULP golden digests verified bit-identical on x86-64 (xbabe3) and
    // aarch64 Apple M3 Ultra NEON (xbabe4) in both debug and --release profiles.
    assert_eq!(
        h_r48, 0xf43f_3693_1130_676e,
        "48 kHz polyphase resampler digest drift"
    );
    assert_eq!(
        h_r44, 0x0981_c7cb_42f5_5d0d,
        "44.1 kHz polyphase resampler digest drift"
    );
    assert_eq!(
        h_mono, 0xf43f_3693_1130_676e,
        "anti-phase stereo mono digest drift"
    );
    assert_eq!(
        h_mel, 0x02cf_8e6d_ebb1_fdaa,
        "Ch0 TrainerLogMel 0-ULP digest drift"
    );
    assert_eq!(
        h_pcen, 0xa43b_141d_dfe4_a989,
        "Ch1 Dual-tau sqrt-PCEN digest drift"
    );
    assert_eq!(
        h_trans, 0xaf11_1e85_4499_36a7,
        "Ch2 10ms transient contrast digest drift"
    );
    assert_eq!(
        h_phase, 0x4ff5_bbea_5798_623f,
        "Side Harmonic-IF-8 phase coherence digest drift"
    );
    assert_eq!(
        h_reg, 0x1a73_af43_123e_5e81,
        "RegimeEstimator 0-ULP digest drift"
    );
}
