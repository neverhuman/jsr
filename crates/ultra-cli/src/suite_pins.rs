//! Canonical candidate identity resolution (`S6`) and `CANDIDATES.lock` loaded-artifact pin
//! verification (`B4`, `FREEZE.md §2/§3`).
//!
//! Resolves every requested candidate upfront so:
//! - CLI aliases (`nemotron-560` vs `nemotron_en_q8_live_560`, `zipformer-int8` vs
//!   `zipformer_en_int8_320`, etc.) map to the exact same canonical loaded identity for `LOOKS.jsonl`;
//! - `--qualified` verifies that EVERY requested candidate has a pinned (non-training,
//!   non-research-unqualified) entry in `docs/ultra/CANDIDATES.lock` AND that the SHA-256 of the
//!   **actually loaded** runtime artifacts matches the pinned hashes.

use std::path::{Path, PathBuf};

use ultra_adapters::{NemotronChunkMode, NemotronConfig};
use ultra_engine::Precision;
use ultra_stream::OfflineModelKind;

use crate::runner::{resolve_bundle_or_zipformer, resolve_offline_config, resolve_r1_bundle};
use crate::suite_engine::resolve_r1_weights_dir;
use crate::suite_manifest::sha256_file;
use crate::{jsr_data_root, CliError};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CandidateKind {
    Nemotron {
        mode_ms: u32,
    },
    Engine {
        precision: String,
        prepared_int8: bool,
        /// Resolved encoder family from `arch.json` (`"dense"` vs `"multirate"`).
        family: String,
    },
    OrtR1 {
        precision: String,
    },
    Zipformer {
        precision: String,
    },
    Offline {
        candidate_id: String,
    },
}

#[derive(Debug, Clone)]
pub struct ResolvedCandidate {
    pub raw_arg: String,
    pub canonical_id: String,
    pub kind: CandidateKind,
    /// `(role_or_filename, path_on_disk, actual_sha256)` for every artifact loaded by this candidate.
    pub artifacts: Vec<(String, PathBuf, String)>,
}

pub fn is_nemotron_candidate(raw: &str) -> bool {
    matches!(
        raw,
        "nemotron-160" | "nemotron_en_q8_live_160" | "nemotron-560" | "nemotron_en_q8_live_560"
    )
}

fn base_name(p: &Path, fallback: &str) -> String {
    p.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(fallback)
        .to_owned()
}

fn peek_engine_family(arch_path: &Path) -> String {
    let Ok(bytes) = std::fs::read(arch_path) else {
        return "unknown".into();
    };
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return "unknown".into();
    };
    v.pointer("/model/family")
        .or_else(|| v.pointer("/model/encoder/family"))
        .and_then(|s| s.as_str())
        .unwrap_or("unknown")
        .to_ascii_lowercase()
}

/// Resolve a CLI candidate string into its canonical loaded-artifact identity (`S6` / `B4`).
pub fn resolve_candidate_identity(
    raw_cand: &str,
    precision_override: Option<&str>,
    threads: i32,
) -> Result<ResolvedCandidate, CliError> {
    if is_nemotron_candidate(raw_cand) {
        let (mode, mode_ms) = if raw_cand.contains("160") {
            (NemotronChunkMode::Live160, 160u32)
        } else {
            (NemotronChunkMode::Live560, 560u32)
        };
        let ncfg = NemotronConfig::default_h0(mode, PathBuf::new(), String::new());
        let (gguf_sha, bin_sha) = (
            sha256_file(&ncfg.model_path)?,
            sha256_file(&ncfg.binary_path)?,
        );
        let fname = base_name(&ncfg.model_path, "nemotron.gguf");
        let bname = base_name(&ncfg.binary_path, "nemo-speech");
        return Ok(ResolvedCandidate {
            raw_arg: raw_cand.to_owned(),
            canonical_id: format!(
                "nemotron-{mode_ms}:bin={}:gguf={}",
                &bin_sha[..16],
                &gguf_sha[..16]
            ),
            kind: CandidateKind::Nemotron { mode_ms },
            artifacts: vec![
                (fname, ncfg.model_path, gguf_sha),
                (bname, ncfg.binary_path, bin_sha),
            ],
        });
    }

    if let Some(eng_res) = resolve_r1_weights_dir(raw_cand, precision_override) {
        let (weights_dir, prec) = eng_res?;
        let arch_path = weights_dir.join("arch.json");
        let arch_sha = sha256_file(&arch_path)?;
        let int8_path = weights_dir.join("weights.int8.safetensors");
        let prepared_int8 = int8_path.exists();
        let (w_name, w_path) = if matches!(prec, Precision::Int8) && prepared_int8 {
            ("weights.int8.safetensors".to_owned(), int8_path)
        } else {
            (
                "weights.safetensors".to_owned(),
                weights_dir.join("weights.safetensors"),
            )
        };
        let w_sha = sha256_file(&w_path)?;
        let family = peek_engine_family(&arch_path);
        return Ok(ResolvedCandidate {
            raw_arg: raw_cand.to_owned(),
            canonical_id: format!(
                "engine:{}:{family}:arch={}:weights={}",
                prec.as_str(),
                &arch_sha[..16],
                &w_sha[..16]
            ),
            kind: CandidateKind::Engine {
                precision: prec.as_str().to_owned(),
                prepared_int8,
                family,
            },
            artifacts: vec![
                ("arch.json".into(), arch_path, arch_sha),
                (w_name, w_path, w_sha),
            ],
        });
    }

    if let Some(r1_res) = resolve_r1_bundle(raw_cand, precision_override) {
        let (bundle_dir, prec) = r1_res?;
        // Verify every declared file in manifest.json (ONNX models, tokenizer, mel_fbank) via R1Bundle.
        let _verified = ultra_gp::R1Bundle::load(&bundle_dir, prec, true)
            .map_err(|e| CliError::Config(format!("ORT R1 bundle verify failed: {e}")))?;
        let manifest_path = bundle_dir.join("manifest.json");
        let manifest_sha = sha256_file(&manifest_path)?;
        return Ok(ResolvedCandidate {
            raw_arg: raw_cand.to_owned(),
            canonical_id: format!("ort-r1:{}:manifest={}", prec.as_str(), &manifest_sha[..16]),
            kind: CandidateKind::OrtR1 {
                precision: prec.as_str().to_owned(),
            },
            artifacts: vec![("manifest.json".into(), manifest_path, manifest_sha)],
        });
    }

    if let Some(z_res) = resolve_bundle_or_zipformer(raw_cand, precision_override, threads, 0.8) {
        let (_bundle_id, zcfg) = z_res?;
        let sfx = if zcfg.precision == "fp32" {
            "onnx"
        } else {
            "int8.onnx"
        };
        let names = [
            format!("encoder-epoch-99-avg-1-chunk-16-left-128.{sfx}"),
            format!("decoder-epoch-99-avg-1-chunk-16-left-128.{sfx}"),
            format!("joiner-epoch-99-avg-1-chunk-16-left-128.{sfx}"),
            "tokens.txt".to_owned(),
        ];
        let mut artifacts = Vec::with_capacity(4);
        for name in names {
            let p = zcfg.model_dir.join(&name);
            let sha = sha256_file(&p)?;
            artifacts.push((name, p, sha));
        }
        let cid = format!(
            "sherpa-zipformer:{}:enc={}:dec={}:join={}:tok={}",
            zcfg.precision,
            &artifacts[0].2[..12],
            &artifacts[1].2[..12],
            &artifacts[2].2[..12],
            &artifacts[3].2[..12],
        );
        return Ok(ResolvedCandidate {
            raw_arg: raw_cand.to_owned(),
            canonical_id: cid,
            kind: CandidateKind::Zipformer {
                precision: zcfg.precision,
            },
            artifacts,
        });
    }

    let off = resolve_offline_config(
        raw_cand,
        &PathBuf::from(jsr_data_root()).join("models"),
        threads,
    )?;
    let paths: Vec<PathBuf> = match &off.kind {
        OfflineModelKind::MoonshineV2 {
            encoder: a,
            merged_decoder: b,
            tokens: c,
        }
        | OfflineModelKind::Whisper {
            encoder: a,
            decoder: b,
            tokens: c,
        } => {
            vec![a.clone(), b.clone(), c.clone()]
        }
        OfflineModelKind::MoonshineV1 {
            preprocessor: p,
            encoder: e,
            uncached_decoder: u,
            cached_decoder: c,
            tokens: t,
        } => {
            vec![p.clone(), e.clone(), u.clone(), c.clone(), t.clone()]
        }
    };
    let mut artifacts = Vec::with_capacity(paths.len());
    for p in paths {
        let sha = sha256_file(&p)?;
        artifacts.push((base_name(&p, "artifact"), p, sha));
    }
    let cid = format!(
        "sherpa-offline:{}:a0={}:a1={}:tok={}",
        off.candidate_id,
        &artifacts[0].2[..12],
        &artifacts[1].2[..12],
        &artifacts[2].2[..12],
    );
    Ok(ResolvedCandidate {
        raw_arg: raw_cand.to_owned(),
        canonical_id: cid,
        kind: CandidateKind::Offline {
            candidate_id: off.candidate_id,
        },
        artifacts,
    })
}

#[path = "suite_pins_lock.rs"]
mod lock;
pub use lock::verify_loaded_candidates_against_lock;
