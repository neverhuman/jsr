//! Extract exact 25 Hz post-LayerNorm Conformer encoder states (`[T, d_model]`) from any
//! released `ultra.r1-weights/v1` INT8 bundle (e.g. `isosyll-model v5.0.0`) for training the
//! drop-in sidecar `phone_head.safetensors` CTC phoneme probe.
//!
//! Usage:
//!   dump_enc <model_dir> <manifest.tsv> <out_dir> [threads]
//! where `<manifest.tsv>` has lines `uid\t/path/to/16khz_s16le.pcm`.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use ultra_engine::{Engine, Isa, Model, Precision, Workspace};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage: dump_enc <model_dir> <manifest.tsv> <out_dir> [threads]");
        std::process::exit(2);
    }
    let model_dir = PathBuf::from(&args[1]);
    let manifest_path = PathBuf::from(&args[2]);
    let out_dir = PathBuf::from(&args[3]);
    let threads: usize = args
        .get(4)
        .and_then(|s| s.parse().ok())
        .unwrap_or(16)
        .max(1);
    fs::create_dir_all(&out_dir)?;

    let model = Arc::new(Model::load(&model_dir, false)?);
    let d_model = model.arch.d;
    let tap_layer = model.arch.n_blocks + 1; // exact post-final_norm `[rows, d_model]`
    let engine = Arc::new(Engine::new(model, Isa::detect(), Precision::Int8)?);

    let mut items: Vec<(String, PathBuf)> = Vec::new();
    for line in BufReader::new(File::open(&manifest_path)?).lines() {
        let line = line?;
        let mut sp = line.trim().split('\t');
        if let (Some(uid), Some(p)) = (sp.next(), sp.next()) {
            if !uid.is_empty() && !p.is_empty() {
                items.push((uid.to_string(), PathBuf::from(p)));
            }
        }
    }
    let total = items.len();
    eprintln!(
        "[dump_enc] loaded model d_model={d_model} tap_layer={tap_layer} items={total} threads={threads}"
    );

    let items = Arc::new(items);
    let next_idx = Arc::new(AtomicUsize::new(0));
    let done = Arc::new(AtomicUsize::new(0));
    let out_bin = Arc::new(Mutex::new((
        BufWriter::with_capacity(4 << 20, File::create(out_dir.join("enc_i16.bin"))?),
        BufWriter::new(File::create(out_dir.join("enc_index.tsv"))?),
        0u64, // frame offset
    )));

    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let eng = Arc::clone(&engine);
        let items = Arc::clone(&items);
        let next_idx = Arc::clone(&next_idx);
        let done = Arc::clone(&done);
        let out_bin = Arc::clone(&out_bin);
        handles.push(std::thread::spawn(move || -> Result<(), String> {
            let mut ws = Workspace::default();
            let mut enc_buf: Vec<f32> = Vec::with_capacity(1024 * d_model);
            let mut q_buf: Vec<u8> = Vec::with_capacity(1024 * d_model * 2);
            loop {
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= items.len() {
                    break;
                }
                let (uid, pcm_path) = &items[idx];
                let raw = fs::read(pcm_path).map_err(|e| format!("{pcm_path:?}: {e}"))?;
                let mut pcm = Vec::with_capacity(raw.len() / 2);
                for c in raw.chunks_exact(2) {
                    pcm.push(i16::from_le_bytes([c[0], c[1]]));
                }
                enc_buf.clear();
                let mut s = eng.create_stream();
                s.accept_i16(&pcm).map_err(|e| e.to_string())?;
                s.input_finished();
                let mut tap = |layer: usize, rows: &[f32], width: usize| {
                    if layer == tap_layer && width == d_model {
                        enc_buf.extend_from_slice(rows);
                    }
                };
                while eng
                    .decode_tapped(&mut [&mut s], &mut ws, Some(&mut tap))
                    .map_err(|e| e.to_string())?
                    > 0
                {}
                let n_frames = enc_buf.len() / d_model;
                if n_frames == 0 {
                    continue;
                }
                q_buf.clear();
                for &v in &enc_buf {
                    let q = (v * 1024.0).round().clamp(-32767.0, 32767.0) as i16;
                    q_buf.extend_from_slice(&q.to_le_bytes());
                }
                let bpe_text = eng.text(&s);
                {
                    let mut guard = out_bin.lock().map_err(|_| "lock poisoned".to_string())?;
                    let off = guard.2;
                    guard.0.write_all(&q_buf).map_err(|e| e.to_string())?;
                    writeln!(guard.1, "{uid}\t{off}\t{n_frames}\t{bpe_text}")
                        .map_err(|e| e.to_string())?;
                    guard.2 += n_frames as u64;
                }
                let c = done.fetch_add(1, Ordering::Relaxed) + 1;
                if c.is_multiple_of(1000) || c == items.len() {
                    eprintln!("[dump_enc] {c}/{total}");
                }
            }
            Ok(())
        }));
    }
    for h in handles {
        h.join().map_err(|_| "worker panicked")??;
    }
    let mut guard = out_bin.lock().map_err(|_| "lock poisoned")?;
    guard.0.flush()?;
    guard.1.flush()?;
    eprintln!("[dump_enc] DONE total_frames={} d_model={d_model}", guard.2);
    Ok(())
}
