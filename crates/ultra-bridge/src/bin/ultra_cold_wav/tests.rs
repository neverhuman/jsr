use super::*;
use ultra_stream::{FakeBackend, FakeBackendConfig};

fn write_wav_16k(path: &Path, samples: usize) {
    let data_bytes = (samples * 2) as u32;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&16_000u32.to_le_bytes());
    buf.extend_from_slice(&32_000u32.to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    buf.resize(44 + data_bytes as usize, 0);
    fs::write(path, buf).unwrap();
}

#[test]
fn parse_args_handles_workers_flag_and_defaults() {
    let s = |v: &[&str]| v.iter().map(|x| (*x).to_string()).collect::<Vec<_>>();
    let c4 = parse_args(&s(&["r1-engine-int8", "m", "w", "out.jsonl"])).unwrap();
    assert_eq!(c4.workers, 1);
    assert!(c4.trace_path.is_none());

    let c5 = parse_args(&s(&["r1-engine-int8", "m", "w", "out.jsonl", "tr.jsonl"])).unwrap();
    assert_eq!(c5.workers, 1);
    assert_eq!(c5.trace_path.as_deref(), Some(Path::new("tr.jsonl")));

    let cw = parse_args(&s(&[
        "r1-engine-int8",
        "m",
        "w",
        "out.jsonl",
        "--workers",
        "8",
    ]))
    .unwrap();
    assert_eq!(cw.workers, 8);

    let cweq = parse_args(&s(&[
        "--workers=4",
        "r1-engine-int8",
        "m",
        "w",
        "out.jsonl",
    ]))
    .unwrap();
    assert_eq!(cweq.workers, 4);

    let cbeam = parse_args(&s(&[
        "--chunk",
        "4",
        "--beam",
        "4",
        "--beam-max-symbols",
        "1",
        "--beam-margin",
        "3.0",
        "--lm",
        "lm.ulm",
        "--lm-weight",
        "0.7",
        "--lodr-weight",
        "0.5",
        "r1-engine-int8",
        "m",
        "w",
        "out.jsonl",
    ]))
    .unwrap();
    assert_eq!(cbeam.chunk, Some(4));
    assert_eq!(cbeam.beam, 4);
    assert_eq!(cbeam.beam_max_symbols, 1);
    assert!((cbeam.beam_margin - 3.0).abs() < 1e-6);
    assert_eq!(cbeam.lm_path.as_deref(), Some(Path::new("lm.ulm")));
    assert!((cbeam.lm_weight - 0.7).abs() < 1e-6);
    assert!((cbeam.lodr_weight - 0.5).abs() < 1e-6);

    assert!(parse_args(&s(&["--workers", "0", "r1-engine-int8", "m", "w", "o"])).is_err());
    assert!(parse_args(&s(&[
        "--workers",
        "2",
        "r1-engine-int8",
        "m",
        "w",
        "o",
        "tr"
    ]))
    .is_err());
    // Beam/LM flags must fail closed on non-native backends.
    assert!(parse_args(&s(&["--beam", "4", "zipformer-int8", "m", "w", "o"])).is_err());
    assert!(parse_args(&s(&[
        "--lm",
        "lm.ulm",
        "--lm-weight",
        "0.7",
        "r1-ort-fp32",
        "m",
        "w",
        "o"
    ]))
    .is_err());
    // --lm with non-positive --lm-weight or orphan LM weights must fail closed.
    assert!(parse_args(&s(&["--lm", "lm.ulm", "r1-engine-int8", "m", "w", "o"])).is_err());
    assert!(parse_args(&s(&[
        "--lm",
        "lm.ulm",
        "--lm-weight",
        "0.0",
        "r1-engine-int8",
        "m",
        "w",
        "o"
    ]))
    .is_err());
    assert!(parse_args(&s(&["--lm-weight", "0.7", "r1-engine-int8", "m", "w", "o"])).is_err());
}

#[test]
fn shard_inputs_balances_durations_deterministically() {
    let items = vec![
        ("u00000".into(), PathBuf::from("u00000.wav"), 100),
        ("u00001".into(), PathBuf::from("u00001.wav"), 500),
        ("u00002".into(), PathBuf::from("u00002.wav"), 400),
        ("u00003".into(), PathBuf::from("u00003.wav"), 300),
        ("u00004".into(), PathBuf::from("u00004.wav"), 200),
        ("u00005".into(), PathBuf::from("u00005.wav"), 100),
    ];
    let shards = shard_inputs(items, 2);
    assert_eq!(shards.len(), 2);
    assert_eq!(shards[0].len() + shards[1].len(), 6);
    let sums: Vec<u64> = shards
        .iter()
        .map(|sh| {
            sh.iter()
                .map(|(id, _)| match id.as_str() {
                    "u00001" => 500,
                    "u00002" => 400,
                    "u00003" => 300,
                    "u00004" => 200,
                    _ => 100,
                })
                .sum()
        })
        .collect();
    assert_eq!(sums, vec![800, 800]);
}

#[test]
fn decode_parallel_matches_single_worker_byte_for_byte() {
    let dir = std::env::temp_dir().join(format!("ultra-cold-wav-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    for (i, samples) in [1600usize, 3200, 4800, 2400, 4000, 1920]
        .into_iter()
        .enumerate()
    {
        write_wav_16k(&dir.join(format!("u{i:05}.wav")), samples);
    }
    let entries = inputs(&dir).unwrap();
    let backend: Arc<dyn Backend> = Arc::new(FakeBackend::new(FakeBackendConfig::default()));

    let mut seq = Vec::new();
    for (id, path, _) in &entries {
        seq.push((id.clone(), decode(&*backend, id, path, None).unwrap()));
    }
    let par = decode_parallel(&backend, entries, 4).unwrap();
    assert_eq!(seq, par);
    let _ = fs::remove_dir_all(&dir);
}
