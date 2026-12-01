use std::collections::BTreeMap;
use std::fs;

use crate::infer::qwen3_asr::{parse_qwen3_asr_text, Qwen3AsrTeacher};
use crate::infer::qwen3_math::{compute_audio_cu_seqlens, feat_extract_output_len, post_cnn_len};
use crate::infer::TeacherEngine;
use crate::math::PrecisionMode;
use crate::safetensors_io::{f32_to_bf16, write_safetensors, StDtype};

#[test]
fn feat_extract_lengths_and_cu_seqlens_match_hf_transformers() {
    // 100 mel frames -> 3× stride-2 (k=3,p=1): 100 -> 50 -> 25 -> 13
    assert_eq!(post_cnn_len(100), 13);
    assert_eq!(post_cnn_len(50), 7);
    assert_eq!(post_cnn_len(0), 0);
    // 2.5s = 250 frames = 2*100 + 50 -> 2*13 + 7 = 33 audio tokens
    assert_eq!(feat_extract_output_len(250, 50), 33);
    assert_eq!(compute_audio_cu_seqlens(250, 800, 50), vec![0, 33]);
    // 10.0s = 1000 frames -> 130 audio tokens, window = 13 * 8 = 104 -> [0, 104, 130]
    assert_eq!(feat_extract_output_len(1000, 50), 130);
    assert_eq!(compute_audio_cu_seqlens(1000, 800, 50), vec![0, 104, 130]);
}

#[test]
fn parses_qwen3_asr_language_prefix_and_non_speech_sentinel() {
    assert_eq!(
        parse_qwen3_asr_text("language English", "Hello world."),
        ("Hello world.".to_owned(), false)
    );
    assert_eq!(
        parse_qwen3_asr_text("language None", ""),
        (String::new(), true)
    );
    assert_eq!(
        parse_qwen3_asr_text("", "language English<asr_text>Testing pure Rust."),
        ("Testing pure Rust.".to_owned(), false)
    );
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| f32_to_bf16(v).to_le_bytes())
        .collect()
}

fn insert_bf16(
    map: &mut BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)>,
    name: &str,
    shape: Vec<usize>,
    fill: f32,
) {
    let n: usize = shape.iter().product();
    let vals: Vec<f32> = (0..n)
        .map(|i| fill + ((i % 7) as f32 - 3.0) * 0.005)
        .collect();
    map.insert(name.to_owned(), (StDtype::BF16, shape, bf16_bytes(&vals)));
}

#[test]
fn synthetic_qwen3_asr_safetensors_runs_exact_and_int8_end_to_end() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();

    // Tiny synthetic Qwen3ASRForConditionalGeneration (mel=16, ds=4, audio_d=8, text_d=16, vocab=32).
    let cfg = serde_json::json!({
        "architectures": ["Qwen3ASRForConditionalGeneration"],
        "audio_config": {
            "d_model": 8,
            "downsample_hidden_size": 4,
            "encoder_attention_heads": 2,
            "encoder_ffn_dim": 16,
            "encoder_layers": 1,
            "max_position_embeddings": 13,
            "n_window": 50,
            "n_window_infer": 800,
            "num_mel_bins": 16,
            "output_dim": 16
        },
        "audio_token_id": 6,
        "eos_token_id": [1, 3],
        "text_config": {
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "intermediate_size": 32,
            "vocab_size": 32,
            "rms_norm_eps": 1e-6,
            "rope_parameters": { "rope_theta": 1000000.0 },
            "tie_word_embeddings": true
        }
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();

    // Minimal tokenizer.json with Qwen3-ASR special tokens + "hello" (10) + "Ġworld" (11).
    let tok = serde_json::json!({
        "added_tokens": [
            {"id": 1, "content": "<|endoftext|>", "special": true},
            {"id": 2, "content": "<|im_start|>", "special": true},
            {"id": 3, "content": "<|im_end|>", "special": true},
            {"id": 4, "content": "<|audio_start|>", "special": true},
            {"id": 5, "content": "<|audio_end|>", "special": true},
            {"id": 6, "content": "<|audio_pad|>", "special": true},
            {"id": 7, "content": "<asr_text>", "special": false}
        ],
        "model": {
            "vocab": {
                "system": 8,
                "user": 9,
                "assistant": 12,
                "Ċ": 13,
                "language": 14,
                "ĠEnglish": 15,
                "hello": 10,
                "Ġworld": 11
            }
        }
    });
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec_pretty(&tok).unwrap(),
    )
    .unwrap();

    let mut tensors = BTreeMap::new();
    // Audio Conv2d stem: mel=16 -> 8 -> 4 -> 2; flat = ds(4) * 2 = 8.
    insert_bf16(
        &mut tensors,
        "model.audio_tower.conv2d1.weight",
        vec![4, 1, 3, 3],
        0.02,
    );
    insert_bf16(&mut tensors, "model.audio_tower.conv2d1.bias", vec![4], 0.0);
    insert_bf16(
        &mut tensors,
        "model.audio_tower.conv2d2.weight",
        vec![4, 4, 3, 3],
        0.02,
    );
    insert_bf16(&mut tensors, "model.audio_tower.conv2d2.bias", vec![4], 0.0);
    insert_bf16(
        &mut tensors,
        "model.audio_tower.conv2d3.weight",
        vec![4, 4, 3, 3],
        0.02,
    );
    insert_bf16(&mut tensors, "model.audio_tower.conv2d3.bias", vec![4], 0.0);
    insert_bf16(
        &mut tensors,
        "model.audio_tower.conv_out.weight",
        vec![8, 8],
        0.02,
    );
    insert_bf16(
        &mut tensors,
        "model.audio_tower.ln_post.weight",
        vec![8],
        1.0,
    );
    insert_bf16(&mut tensors, "model.audio_tower.ln_post.bias", vec![8], 0.0);
    {
        let p = "model.audio_tower.layers.0";
        insert_bf16(
            &mut tensors,
            &format!("{p}.self_attn_layer_norm.weight"),
            vec![8],
            1.0,
        );
        insert_bf16(
            &mut tensors,
            &format!("{p}.self_attn_layer_norm.bias"),
            vec![8],
            0.0,
        );
        for k in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            insert_bf16(
                &mut tensors,
                &format!("{p}.self_attn.{k}.weight"),
                vec![8, 8],
                0.02,
            );
            insert_bf16(
                &mut tensors,
                &format!("{p}.self_attn.{k}.bias"),
                vec![8],
                0.0,
            );
        }
        insert_bf16(
            &mut tensors,
            &format!("{p}.final_layer_norm.weight"),
            vec![8],
            1.0,
        );
        insert_bf16(
            &mut tensors,
            &format!("{p}.final_layer_norm.bias"),
            vec![8],
            0.0,
        );
        insert_bf16(&mut tensors, &format!("{p}.fc1.weight"), vec![16, 8], 0.02);
        insert_bf16(&mut tensors, &format!("{p}.fc1.bias"), vec![16], 0.0);
        insert_bf16(&mut tensors, &format!("{p}.fc2.weight"), vec![8, 16], 0.02);
        insert_bf16(&mut tensors, &format!("{p}.fc2.bias"), vec![8], 0.0);
    }
    insert_bf16(
        &mut tensors,
        "model.multi_modal_projector.linear_1.weight",
        vec![8, 8],
        0.02,
    );
    insert_bf16(
        &mut tensors,
        "model.multi_modal_projector.linear_1.bias",
        vec![8],
        0.0,
    );
    insert_bf16(
        &mut tensors,
        "model.multi_modal_projector.linear_2.weight",
        vec![16, 8],
        0.02,
    );
    insert_bf16(
        &mut tensors,
        "model.multi_modal_projector.linear_2.bias",
        vec![16],
        0.0,
    );

    // Language model weights (strongly bias EOS token 3 so synthetic forward terminates cleanly!).
    let mut embed = vec![0.01_f32; 32 * 16];
    for d in 0..16 {
        embed[3 * 16 + d] = 1.5;
    }
    tensors.insert(
        "model.language_model.embed_tokens.weight".to_owned(),
        (StDtype::BF16, vec![32, 16], bf16_bytes(&embed)),
    );
    insert_bf16(
        &mut tensors,
        "model.language_model.norm.weight",
        vec![16],
        1.0,
    );
    {
        let p = "model.language_model.layers.0";
        insert_bf16(
            &mut tensors,
            &format!("{p}.input_layernorm.weight"),
            vec![16],
            1.0,
        );
        insert_bf16(
            &mut tensors,
            &format!("{p}.post_attention_layernorm.weight"),
            vec![16],
            1.0,
        );
        insert_bf16(
            &mut tensors,
            &format!("{p}.self_attn.q_proj.weight"),
            vec![16, 16],
            0.01,
        );
        insert_bf16(
            &mut tensors,
            &format!("{p}.self_attn.k_proj.weight"),
            vec![8, 16],
            0.01,
        );
        insert_bf16(
            &mut tensors,
            &format!("{p}.self_attn.v_proj.weight"),
            vec![8, 16],
            0.01,
        );
        insert_bf16(
            &mut tensors,
            &format!("{p}.self_attn.o_proj.weight"),
            vec![16, 16],
            0.01,
        );
        insert_bf16(
            &mut tensors,
            &format!("{p}.self_attn.q_norm.weight"),
            vec![8],
            1.0,
        );
        insert_bf16(
            &mut tensors,
            &format!("{p}.self_attn.k_norm.weight"),
            vec![8],
            1.0,
        );
        insert_bf16(
            &mut tensors,
            &format!("{p}.mlp.gate_proj.weight"),
            vec![32, 16],
            0.01,
        );
        insert_bf16(
            &mut tensors,
            &format!("{p}.mlp.up_proj.weight"),
            vec![32, 16],
            0.01,
        );
        insert_bf16(
            &mut tensors,
            &format!("{p}.mlp.down_proj.weight"),
            vec![16, 32],
            0.01,
        );
    }

    write_safetensors(&dir.join("model.safetensors"), &tensors, &BTreeMap::new()).unwrap();

    let pcm: Vec<i16> = (0..16_000)
        .map(|i| (((i % 80) as f32 / 80.0 - 0.5) * 4_000.0) as i16)
        .collect();
    for mode in [PrecisionMode::Exact, PrecisionMode::Int8] {
        let mut engine = Qwen3AsrTeacher::load("musci-qwen3-asr", "rev1", dir, mode, 2).unwrap();
        let out = engine.transcribe_pcm16k(&pcm).unwrap();
        assert_eq!(engine.model_id(), "musci-qwen3-asr");
        assert!(out.no_speech_prob.is_some());
        assert!(out.compression_ratio >= 1.0);
    }
}
