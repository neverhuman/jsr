//! Synthetic CPU inference: exact/int8 math and a miniature Whisper model.

use super::*;
use crate::infer::whisper::WhisperTeacher;
use crate::math::Linear;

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
