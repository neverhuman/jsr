//! Comprehensive unit tests for `ultra-teachers`: SafeTensors multi-dtype I/O & repack,
//! git-repo download guard, Whisper Mel, HF BPE tokenizer, SIMD math F32 vs INT8, synthetic
//! mini-Whisper forward+decode, single-input queue idempotency + re-record re-queue, and
//! personal WER benchmarking.
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use ultra_personal::{
    DataSplit, PendingSave, ProfileLedger, PromptItem, PromptTier, RateBucket, RateMetrics,
    TeacherCheckCache, TeacherWordScore,
};

use crate::benchmark::{run_personal_benchmark, BenchmarkSplit};
use crate::download::ensure_outside_git_repo;
use crate::infer::whisper::WhisperTeacher;
use crate::infer::{TeacherEngine, TeacherOutput};
use crate::math::{Linear, PrecisionMode};
use crate::mel::{WhisperMelFrontend, WHISPER_FRAMES};
use crate::registry::{lookup_model, LEADERBOARD_MODELS};
use crate::safetensors_io::{repack_safetensors, write_safetensors, SafeTensorsStore, StDtype};
use crate::sanity::run_queue_once;
use crate::tokenizer::{HfBpeTokenizer, ScoredToken};
use crate::TeacherError;

pub(crate) fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "jsr_ultra_teachers_{tag}_{}_{}",
        std::process::id(),
        nanos
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn registry_contains_all_11_models_and_guards_noncommercial() {
    assert_eq!(LEADERBOARD_MODELS.len(), 11);
    let nc = lookup_model("oruk-fourier-2b").unwrap();
    assert!(!nc.commercial_ok);
    let wh = lookup_model("thewhisper-large-v3-turbo").unwrap();
    assert!(wh.commercial_ok);
    assert!(wh.arch.rust_native_supported());
}

#[test]
fn download_guard_refuses_git_repository_path() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let err = ensure_outside_git_repo(&manifest_dir).unwrap_err();
    assert!(err.to_string().contains("git repository"));
    let safe_dir = std::env::temp_dir().join("jsr_outside_git_teacher_test");
    assert!(ensure_outside_git_repo(&safe_dir).is_ok());
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn safetensors_roundtrip_f32_bf16_and_repack() {
    let dir = temp_dir("st_io");
    let src = dir.join("model.safetensors");
    let w = vec![1.0_f32, -2.5, 0.25, 3.75, 0.0, -0.5];
    let mut tensors = BTreeMap::new();
    tensors.insert("w".to_owned(), (StDtype::F32, vec![2, 3], f32_bytes(&w)));
    write_safetensors(&src, &tensors, &BTreeMap::new()).unwrap();

    let store = SafeTensorsStore::open(&dir).unwrap();
    let (shape, read_w) = store.read_f32("w").unwrap();
    assert_eq!(shape, vec![2, 3]);
    assert_eq!(read_w, w);

    let bf16_path = dir.join("repacked_bf16.safetensors");
    let n = repack_safetensors(&dir, &bf16_path, StDtype::BF16).unwrap();
    assert_eq!(n, 1);
    let store2 = SafeTensorsStore::open(&bf16_path).unwrap();
    let (_, read_bf16) = store2.read_f32("w").unwrap();
    for (a, b) in w.iter().zip(read_bf16.iter()) {
        assert!((a - b).abs() < 0.02, "{a} vs {b}");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn whisper_mel_produces_finite_128x3000() {
    let mel = WhisperMelFrontend::new(128);
    let mut pcm = vec![0i16; 16_000];
    for (i, s) in pcm.iter_mut().enumerate() {
        let t = i as f32 / 16_000.0;
        *s = ((2.0 * std::f32::consts::PI * 440.0 * t).sin() * 10_000.0) as i16;
    }
    let feats = mel.compute_30s(&pcm);
    assert_eq!(feats.len(), 128 * WHISPER_FRAMES);
    assert!(feats.iter().all(|v| v.is_finite()));
}

#[test]
fn hf_bpe_tokenizer_decodes_words_and_confidences() {
    let dir = temp_dir("tok");
    let tok_json = serde_json::json!({
        "model": {
            "vocab": {
                "hello": 0,
                "Ġworld": 1,
                "<|endoftext|>": 2
            }
        },
        "added_tokens": [
            {"id": 2, "content": "<|endoftext|>", "special": true}
        ]
    });
    let p = dir.join("tokenizer.json");
    fs::write(&p, serde_json::to_vec(&tok_json).unwrap()).unwrap();
    let tok = HfBpeTokenizer::from_file(&p).unwrap();
    let (text, words) = tok.decode_with_word_scores(&[
        ScoredToken {
            id: 0,
            prob: 0.90,
            logprob: 0.90_f32.ln(),
        },
        ScoredToken {
            id: 1,
            prob: 0.80,
            logprob: 0.80_f32.ln(),
        },
    ]);
    assert_eq!(text, "hello world");
    assert_eq!(words.len(), 2);
    assert_eq!(words[0].word, "hello");
    assert_eq!(words[1].word, "world");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn math_linear_exact_and_int8_agree() {
    let w: Vec<f32> = (0..16 * 32)
        .map(|i| ((i as f32 * 0.13).sin()) * 0.5)
        .collect();
    let b: Vec<f32> = (0..16).map(|i| i as f32 * 0.01).collect();
    let x: Vec<f32> = (0..4 * 32).map(|i| (i as f32 * 0.29).cos()).collect();
    let lin_f32 = Linear::from_f32(16, 32, w.clone(), Some(b.clone()), PrecisionMode::Exact);
    let lin_i8 = Linear::from_f32(16, 32, w, Some(b), PrecisionMode::Int8);
    let y1 = lin_f32.forward(&x, 4, 2);
    let y2 = lin_i8.forward(&x, 4, 2);
    assert_eq!(y1.len(), y2.len());
    for (a, b) in y1.iter().zip(y2.iter()) {
        assert!((a - b).abs() < 0.08, "f32={a} int8={b}");
    }
}

#[test]
fn synthetic_mini_whisper_safetensors_forward_and_decode() {
    let dir = temp_dir("mini_whisper");
    let d = 8usize;
    let ff = 16usize;
    let mels = 8usize;
    let vocab = 16usize;
    let max_src = 1500usize;
    let max_tgt = 16usize;

    let cfg = serde_json::json!({
        "d_model": d,
        "encoder_layers": 1,
        "encoder_attention_heads": 2,
        "encoder_ffn_dim": ff,
        "decoder_layers": 1,
        "decoder_attention_heads": 2,
        "decoder_ffn_dim": ff,
        "num_mel_bins": mels,
        "vocab_size": vocab,
        "max_source_positions": max_src,
        "max_target_positions": max_tgt,
        "decoder_start_token_id": 11,
        "eos_token_id": 10
    });
    fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

    let tok_json = serde_json::json!({
        "model": {
            "vocab": {
                "hi": 0, "Ġthere": 1, "<|endoftext|>": 10, "<|startoftranscript|>": 11,
                "<|en|>": 12, "<|transcribe|>": 13, "<|notimestamps|>": 14, "<|nospeech|>": 15
            }
        },
        "added_tokens": [
            {"id": 10, "content": "<|endoftext|>", "special": true},
            {"id": 11, "content": "<|startoftranscript|>", "special": true},
            {"id": 12, "content": "<|en|>", "special": true},
            {"id": 13, "content": "<|transcribe|>", "special": true},
            {"id": 14, "content": "<|notimestamps|>", "special": true},
            {"id": 15, "content": "<|nospeech|>", "special": true}
        ]
    });
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&tok_json).unwrap(),
    )
    .unwrap();

    let mut ts = BTreeMap::new();
    let mut add = |name: &str, shape: Vec<usize>, val: f32| {
        let len: usize = shape.iter().product();
        ts.insert(
            name.to_owned(),
            (StDtype::F32, shape, f32_bytes(&vec![val; len])),
        );
    };
    add("model.encoder.conv1.weight", vec![d, mels, 3], 0.01);
    add("model.encoder.conv1.bias", vec![d], 0.0);
    add("model.encoder.conv2.weight", vec![d, d, 3], 0.01);
    add("model.encoder.conv2.bias", vec![d], 0.0);
    add(
        "model.encoder.embed_positions.weight",
        vec![max_src, d],
        0.0,
    );
    add("model.encoder.layer_norm.weight", vec![d], 1.0);
    add("model.encoder.layer_norm.bias", vec![d], 0.0);
    add(
        "model.encoder.layers.0.self_attn_layer_norm.weight",
        vec![d],
        1.0,
    );
    add(
        "model.encoder.layers.0.self_attn_layer_norm.bias",
        vec![d],
        0.0,
    );
    add(
        "model.encoder.layers.0.self_attn.q_proj.weight",
        vec![d, d],
        0.02,
    );
    add("model.encoder.layers.0.self_attn.q_proj.bias", vec![d], 0.0);
    add(
        "model.encoder.layers.0.self_attn.k_proj.weight",
        vec![d, d],
        0.02,
    );
    add(
        "model.encoder.layers.0.self_attn.v_proj.weight",
        vec![d, d],
        0.02,
    );
    add("model.encoder.layers.0.self_attn.v_proj.bias", vec![d], 0.0);
    add(
        "model.encoder.layers.0.self_attn.out_proj.weight",
        vec![d, d],
        0.02,
    );
    add(
        "model.encoder.layers.0.self_attn.out_proj.bias",
        vec![d],
        0.0,
    );
    add(
        "model.encoder.layers.0.final_layer_norm.weight",
        vec![d],
        1.0,
    );
    add("model.encoder.layers.0.final_layer_norm.bias", vec![d], 0.0);
    add("model.encoder.layers.0.fc1.weight", vec![ff, d], 0.02);
    add("model.encoder.layers.0.fc1.bias", vec![ff], 0.0);
    add("model.encoder.layers.0.fc2.weight", vec![d, ff], 0.02);
    add("model.encoder.layers.0.fc2.bias", vec![d], 0.0);

    // Bias EOS embedding slightly positive so greedy decode terminates cleanly after step 0.
    let mut emb = vec![0.0_f32; vocab * d];
    for c in 0..d {
        emb[10 * d + c] = 2.0;
    }
    add(
        "model.decoder.embed_positions.weight",
        vec![max_tgt, d],
        0.0,
    );
    add("model.decoder.layer_norm.weight", vec![d], 1.0);
    add("model.decoder.layer_norm.bias", vec![d], 0.0);
    add(
        "model.decoder.layers.0.self_attn_layer_norm.weight",
        vec![d],
        1.0,
    );
    add(
        "model.decoder.layers.0.self_attn_layer_norm.bias",
        vec![d],
        0.0,
    );
    add(
        "model.decoder.layers.0.self_attn.q_proj.weight",
        vec![d, d],
        0.02,
    );
    add("model.decoder.layers.0.self_attn.q_proj.bias", vec![d], 0.0);
    add(
        "model.decoder.layers.0.self_attn.k_proj.weight",
        vec![d, d],
        0.02,
    );
    add(
        "model.decoder.layers.0.self_attn.v_proj.weight",
        vec![d, d],
        0.02,
    );
    add("model.decoder.layers.0.self_attn.v_proj.bias", vec![d], 0.0);
    add(
        "model.decoder.layers.0.self_attn.out_proj.weight",
        vec![d, d],
        0.02,
    );
    add(
        "model.decoder.layers.0.self_attn.out_proj.bias",
        vec![d],
        0.0,
    );
    add(
        "model.decoder.layers.0.encoder_attn_layer_norm.weight",
        vec![d],
        1.0,
    );
    add(
        "model.decoder.layers.0.encoder_attn_layer_norm.bias",
        vec![d],
        0.0,
    );
    add(
        "model.decoder.layers.0.encoder_attn.q_proj.weight",
        vec![d, d],
        0.02,
    );
    add(
        "model.decoder.layers.0.encoder_attn.q_proj.bias",
        vec![d],
        0.0,
    );
    add(
        "model.decoder.layers.0.encoder_attn.k_proj.weight",
        vec![d, d],
        0.02,
    );
    add(
        "model.decoder.layers.0.encoder_attn.v_proj.weight",
        vec![d, d],
        0.02,
    );
    add(
        "model.decoder.layers.0.encoder_attn.v_proj.bias",
        vec![d],
        0.0,
    );
    add(
        "model.decoder.layers.0.encoder_attn.out_proj.weight",
        vec![d, d],
        0.02,
    );
    add(
        "model.decoder.layers.0.encoder_attn.out_proj.bias",
        vec![d],
        0.0,
    );
    add(
        "model.decoder.layers.0.final_layer_norm.weight",
        vec![d],
        1.0,
    );
    add("model.decoder.layers.0.final_layer_norm.bias", vec![d], 0.0);
    add("model.decoder.layers.0.fc1.weight", vec![ff, d], 0.02);
    add("model.decoder.layers.0.fc1.bias", vec![ff], 0.0);
    add("model.decoder.layers.0.fc2.weight", vec![d, ff], 0.02);
    add("model.decoder.layers.0.fc2.bias", vec![d], 0.0);
    ts.insert(
        "model.decoder.embed_tokens.weight".to_owned(),
        (StDtype::F32, vec![vocab, d], f32_bytes(&emb)),
    );

    write_safetensors(&dir.join("model.safetensors"), &ts, &BTreeMap::new()).unwrap();

    let teacher =
        WhisperTeacher::load("mini-whisper", "rev1", &dir, PrecisionMode::Exact, 2).unwrap();
    let mel = vec![0.1_f32; mels * 8];
    let enc = teacher.encode_mel(&mel, 8);
    assert_eq!(enc.len(), 4 * d);
    let out = teacher.decode_encoder_features(&enc, 4, std::time::Instant::now());
    assert!(out.no_speech_prob.is_some());
    let _ = fs::remove_dir_all(&dir);
}

struct MockTeacher {
    id: String,
    calls: usize,
    by_len: BTreeMap<usize, String>,
}

impl TeacherEngine for MockTeacher {
    fn model_id(&self) -> &str {
        &self.id
    }
    fn model_rev(&self) -> &str {
        "rev-mock"
    }
    fn precision(&self) -> PrecisionMode {
        PrecisionMode::Exact
    }
    fn transcribe_pcm16k(&mut self, pcm_16k: &[i16]) -> Result<TeacherOutput, TeacherError> {
        self.calls += 1;
        let text = self
            .by_len
            .get(&pcm_16k.len())
            .cloned()
            .unwrap_or_else(|| "the quick brown fox".to_owned());
        Ok(TeacherOutput {
            text: text.clone(),
            tokens: Vec::new(),
            word_scores: text
                .split_whitespace()
                .map(|w| TeacherWordScore {
                    word: w.to_owned(),
                    prob: 0.95,
                    logprob: 0.95_f32.ln(),
                })
                .collect(),
            mean_token_prob: 0.95,
            min_token_prob: 0.92,
            avg_logprob: -0.05,
            no_speech_prob: Some(0.02),
            compression_ratio: 1.0,
            infer_ms: 12,
        })
    }
}

pub(crate) fn commit_clip(
    ledger: &mut ProfileLedger,
    prompt_id: &str,
    text: &str,
    live_hyp: &str,
    split: DataSplit,
    pcm: Vec<i16>,
    attempt: u64,
) -> ultra_personal::CaptureRecord {
    let prompt = PromptItem {
        id: prompt_id.to_owned(),
        family_id: (0..)
            .map(|n| format!("fam-{prompt_id}-{n}"))
            .find(|family| ultra_personal::bank::assign_split(family) == split)
            .unwrap(),
        tier: PromptTier::CorePhonetic,
        split,
        sampling: None,
        display_text: text.to_owned(),
        spoken_text: text.to_owned(),
        critical_spans: Vec::new(),
        source: "test".to_owned(),
    };
    let pending = PendingSave {
        attempt_id: attempt,
        prompt,
        live_hyp: live_hyp.to_owned(),
        final_hyp: None,
        word_sim: 1.0,
        char_sim: 1.0,
        high_value_error: false,
        acoustic_drift: false,
        target_rate: RateBucket::Normal,
        rate: RateMetrics {
            words: text.split_whitespace().count(),
            syllables: 6,
            est_bpe_tokens: 7,
            wpm: 150.0,
            syllables_per_sec: 4.0,
            bpe_tokens_per_sec: 4.5,
            voiced_sec: 1.0,
            total_sec: 1.2,
            measured_bucket: RateBucket::Normal,
            ctc_feasible_25hz: true,
        },
        pcm_16k: pcm,
        note: "test".to_owned(),
        captured_at_ms: attempt * 1000,
        commit_deadline_ms: attempt * 1000,
    };
    ledger
        .commit_pending(&pending, "sess1", "prof1", "chain1", attempt * 1000)
        .unwrap()
}

#[test]
fn single_input_queue_is_idempotent_and_rescores_rerecord_and_benchmarks() {
    let dir = temp_dir("queue_bench");
    let mut ledger = ProfileLedger::open(&dir).unwrap();
    let c1 = commit_clip(
        &mut ledger,
        "p1",
        "the quick brown fox",
        "the quick brown fox",
        DataSplit::Train,
        vec![100; 16_000],
        1,
    );
    let _c2 = commit_clip(
        &mut ledger,
        "p2",
        "jumps over lazy dog",
        "jumps over dog",
        DataSplit::Train,
        vec![200; 18_000],
        2,
    );

    let mut map = BTreeMap::new();
    map.insert(16_000, "the quick brown fox".to_owned());
    map.insert(18_000, "jumps over lazy dog".to_owned());
    map.insert(20_000, "the quick brown fox".to_owned());
    let mut engines: Vec<Box<dyn TeacherEngine>> = vec![Box::new(MockTeacher {
        id: "mock-teacher".to_owned(),
        calls: 0,
        by_len: map.clone(),
    })];

    // Run 1: scores both clips once.
    let s1 = run_queue_once(&dir, &mut engines).unwrap();
    assert_eq!(s1.newly_scored, 2);
    assert_eq!(s1.remaining, 0);

    // Run 2: 100% cache hit -> 0 newly scored!
    let s2 = run_queue_once(&dir, &mut engines).unwrap();
    assert_eq!(s2.newly_scored, 0);
    assert_eq!(s2.skipped_cached, 2);

    // Re-record p1: tombstone c1 + commit new take with new audio_sha256 -> only 1 new clip scored!
    ledger
        .append_undo(&c1.utt_id, "p1", "rerecord", 3000)
        .unwrap();
    let _c1_new = commit_clip(
        &mut ledger,
        "p1",
        "the quick brown fox",
        "the quick brown fox",
        DataSplit::Train,
        vec![300; 20_000],
        3,
    );
    let cache_before = TeacherCheckCache::open(&dir).unwrap();
    let mat = ledger.materialize().unwrap();
    assert_eq!(
        cache_before.unscored_count(&mat.captures, "mock-teacher", "rev-mock"),
        1
    );

    let s3 = run_queue_once(&dir, &mut engines).unwrap();
    assert_eq!(s3.newly_scored, 1);

    // Explicit all-split diagnostic benchmark includes these training fixtures.
    let (report, md_path, json_path) =
        run_personal_benchmark(&dir, BenchmarkSplit::All, None, &mut engines).unwrap();
    assert_eq!(report.utterances, 2);
    assert_eq!(report.rows.len(), 2);
    assert!(md_path.is_file());
    assert!(json_path.is_file());

    let _ = fs::remove_dir_all(&dir);
}
