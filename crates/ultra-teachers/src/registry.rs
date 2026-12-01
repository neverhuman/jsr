//! Curated November 30, 2026 Hugging Face Open ASR Leaderboard registry.
//! Pins repo IDs, license classifications, architecture families, and exact file allow-lists
//! so downloads grab only canonical SafeTensors + config/tokenizer files (skipping bloat).
#![forbid(unsafe_code)]

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::TeacherError;

/// Default Linux data-drive root. macOS uses the user's durable Application Support root.
pub const DEFAULT_MODELS_DIR: &str = "/mnt/xbabe3-external/jsr/teacher-models";

/// Open-weight model architecture family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArchFamily {
    Whisper,
    Qwen3Asr,
    ParakeetTdt,
    IshikiEnsemble,
    SovereignTranscribe,
    NemotronSpeechLm,
}

impl ArchFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Whisper => "whisper",
            Self::Qwen3Asr => "qwen3_asr",
            Self::ParakeetTdt => "parakeet_tdt",
            Self::IshikiEnsemble => "ishiki_asr",
            Self::SovereignTranscribe => "sovereignai_transcribe",
            Self::NemotronSpeechLm => "nemo_speechlm",
        }
    }

    /// True if native pure-Rust SafeTensors inference is implemented in this crate.
    pub fn rust_native_supported(self) -> bool {
        matches!(self, Self::Whisper)
    }
}

/// Metadata for one leaderboard open-weight ASR teacher model.
#[derive(Debug, Clone, Copy)]
pub struct TeacherModelSpec {
    pub alias: &'static str,
    pub repo_id: &'static str,
    pub leaderboard_rank: u8,
    pub leaderboard_avg_wer_pct: f32,
    pub license: &'static str,
    pub commercial_ok: bool,
    pub arch: ArchFamily,
    pub approx_gib: f32,
    /// Exact repo-relative files to download (if empty, downloads all root `.safetensors` + json).
    pub required_files: &'static [&'static str],
    pub notes: &'static str,
}

impl TeacherModelSpec {
    pub fn approx_bytes(&self) -> u64 {
        (f64::from(self.approx_gib) * 1024.0 * 1024.0 * 1024.0) as u64
    }

    pub fn dir_prefix(&self) -> String {
        self.repo_id.replace('/', "__")
    }
}

/// Curated Nov 30, 2026 Hugging Face Open ASR Leaderboard top-10 commercial + Oruk Fourier 2B.
pub const LEADERBOARD_MODELS: &[TeacherModelSpec] = &[
    TeacherModelSpec {
        alias: "thewhisper-large-v3-turbo",
        repo_id: "TheStageAI/thewhisper-large-v3-turbo",
        leaderboard_rank: 2,
        leaderboard_avg_wer_pct: 5.65,
        license: "CC-BY-4.0",
        commercial_ok: true,
        arch: ArchFamily::Whisper,
        approx_gib: 3.05,
        required_files: &[
            "config.json",
            "generation_config.json",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "added_tokens.json",
            "special_tokens_map.json",
            "merges.txt",
            "model.safetensors",
        ],
        notes:
            "Rank #2 overall; 32E/4D Whisper large-v3-turbo; native pure-Rust SafeTensors inference",
    },
    TeacherModelSpec {
        alias: "musci-qwen3-asr",
        repo_id: "Musci-research/Musci-ASR-qwen-1019-hf",
        leaderboard_rank: 3,
        leaderboard_avg_wer_pct: 5.70,
        license: "Apache-2.0",
        commercial_ok: true,
        arch: ArchFamily::Qwen3Asr,
        approx_gib: 3.85,
        required_files: &[
            "config.json",
            "generation_config.json",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "added_tokens.json",
            "special_tokens_map.json",
            "merges.txt",
            "model.safetensors",
        ],
        notes: "Rank #3 overall & #1 Apache-2.0 single model (Qwen3-ASR 1.7B fine-tune)",
    },
    TeacherModelSpec {
        alias: "orukqwen-asr-1.7b",
        repo_id: "oruk/orukqwen-asr-1.7b",
        leaderboard_rank: 5,
        leaderboard_avg_wer_pct: 5.97,
        license: "Apache-2.0",
        commercial_ok: true,
        arch: ArchFamily::Qwen3Asr,
        approx_gib: 3.85,
        required_files: &[
            "config.json",
            "generation_config.json",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "added_tokens.json",
            "special_tokens_map.json",
            "merges.txt",
            "model.safetensors",
        ],
        notes: "Rank #5 overall; Apache-2.0 Qwen3-ASR 1.7B family",
    },
    TeacherModelSpec {
        alias: "qwen3-asr-1.7b",
        repo_id: "Qwen/Qwen3-ASR-1.7B-hf",
        leaderboard_rank: 9,
        leaderboard_avg_wer_pct: 6.15,
        license: "Apache-2.0",
        commercial_ok: true,
        arch: ArchFamily::Qwen3Asr,
        approx_gib: 3.85,
        required_files: &[
            "config.json",
            "generation_config.json",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "added_tokens.json",
            "special_tokens_map.json",
            "merges.txt",
            "model.safetensors",
        ],
        notes: "Rank #9 overall; upstream Apache-2.0 Qwen3-ASR 1.7B base",
    },
    TeacherModelSpec {
        alias: "fluid-speech-pro",
        repo_id: "FluidVoice-Labs/fluid-speech-pro",
        leaderboard_rank: 6,
        leaderboard_avg_wer_pct: 6.06,
        license: "CC-BY-4.0",
        commercial_ok: true,
        arch: ArchFamily::ParakeetTdt,
        approx_gib: 2.38,
        required_files: &[
            "config.json",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors",
        ],
        notes: "Rank #6 overall; FastConformer + TDT transducer (vocab 8193)",
    },
    TeacherModelSpec {
        alias: "parakeet-ultra",
        repo_id: "moondream/parakeet-ultra",
        leaderboard_rank: 10,
        leaderboard_avg_wer_pct: 6.56,
        license: "CC-BY-4.0",
        commercial_ok: true,
        arch: ArchFamily::ParakeetTdt,
        approx_gib: 1.20,
        required_files: &[
            "config.json",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors",
        ],
        notes: "Rank #10 overall; compact 1.17 GiB FastConformer + TDT",
    },
    TeacherModelSpec {
        alias: "ishiki-asr-1.0",
        repo_id: "ishiki-labs/ishiki-asr-1.0",
        leaderboard_rank: 1,
        leaderboard_avg_wer_pct: 5.02,
        license: "CC-BY-4.0",
        commercial_ok: true,
        arch: ArchFamily::IshikiEnsemble,
        approx_gib: 24.90,
        required_files: &[
            "config.json",
            "generation_config.json",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "added_tokens.json",
            "special_tokens_map.json",
            "merges.txt",
            "model.safetensors",
        ],
        notes: "Rank #1 overall; 13.31B multi-model ensemble (24.79 GiB BF16)",
    },
    TeacherModelSpec {
        alias: "sov-transcribe-1",
        repo_id: "salesforce-sovereign-intelligence/SOV-Transcribe-1",
        leaderboard_rank: 4,
        leaderboard_avg_wer_pct: 5.96,
        license: "Apache-2.0",
        commercial_ok: true,
        arch: ArchFamily::SovereignTranscribe,
        approx_gib: 16.0,
        required_files: &[],
        notes: "Rank #4 overall; Apache-2.0 sharded 16-file SafeTensors",
    },
    TeacherModelSpec {
        alias: "nemotron-3.5-fp8",
        repo_id: "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8",
        leaderboard_rank: 7,
        leaderboard_avg_wer_pct: 6.12,
        license: "OpenMDW-1.1",
        commercial_ok: true,
        arch: ArchFamily::NemotronSpeechLm,
        approx_gib: 32.0,
        required_files: &[],
        notes: "Rank #7 overall; 30B-A4B MoE SpeechLM FP8 (7 shards)",
    },
    TeacherModelSpec {
        alias: "nemotron-3.5-bf16",
        repo_id: "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B",
        leaderboard_rank: 8,
        leaderboard_avg_wer_pct: 6.13,
        license: "OpenMDW-1.1",
        commercial_ok: true,
        arch: ArchFamily::NemotronSpeechLm,
        approx_gib: 60.0,
        required_files: &[],
        notes: "Rank #8 overall; 30B-A4B MoE SpeechLM BF16",
    },
    TeacherModelSpec {
        alias: "oruk-fourier-2b",
        repo_id: "oruk/oruk-fourier-2b",
        leaderboard_rank: 0,
        leaderboard_avg_wer_pct: 5.52,
        license: "CC-BY-NC-4.0",
        commercial_ok: false,
        arch: ArchFamily::Qwen3Asr,
        approx_gib: 4.30,
        required_files: &[],
        notes: "Non-commercial #1 single model (5.52% WER); requires --allow-noncommercial",
    },
];

/// Look up a leaderboard model by short alias or exact Hugging Face `repo_id`.
pub fn lookup_model(name: &str) -> Result<&'static TeacherModelSpec, TeacherError> {
    let q = name.trim();
    for spec in LEADERBOARD_MODELS {
        if spec.alias.eq_ignore_ascii_case(q) || spec.repo_id.eq_ignore_ascii_case(q) {
            return Ok(spec);
        }
    }
    let aliases: Vec<&str> = LEADERBOARD_MODELS.iter().map(|m| m.alias).collect();
    Err(TeacherError::Config(format!(
        "unknown teacher model '{name}'; known aliases: {}",
        aliases.join(", ")
    )))
}

/// Resolve weights outside the checkout: explicit option, environment, then host default.
/// macOS defaults to `~/Library/Application Support/isosyll/teacher-models`;
/// other hosts retain the data-drive default. A missing/relative macOS HOME fails
/// into `/var/empty`, rather than silently placing large weights in the checkout.
pub fn resolve_models_dir(override_dir: Option<&PathBuf>) -> PathBuf {
    models_dir_from_values(
        override_dir,
        std::env::var("JSR_TEACHER_MODELS_DIR").ok().as_deref(),
        std::env::var_os("HOME").as_deref(),
        cfg!(target_os = "macos"),
    )
}

fn models_dir_from_values(
    override_dir: Option<&PathBuf>,
    environment: Option<&str>,
    home: Option<&std::ffi::OsStr>,
    macos: bool,
) -> PathBuf {
    if let Some(p) = override_dir {
        return p.clone();
    }
    if let Some(env) = environment {
        let trimmed = env.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if macos {
        let home = home
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .unwrap_or_else(|| PathBuf::from("/var/empty"));
        return home.join("Library/Application Support/isosyll/teacher-models");
    }
    PathBuf::from(DEFAULT_MODELS_DIR)
}

#[cfg(test)]
mod directory_tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn overrides_keep_precedence_on_both_hosts() {
        let explicit = PathBuf::from("/private/explicit teachers");
        for macos in [false, true] {
            assert_eq!(
                models_dir_from_values(Some(&explicit), Some("/environment"), None, macos),
                explicit
            );
            assert_eq!(
                models_dir_from_values(None, Some(" /environment "), None, macos),
                PathBuf::from("/environment")
            );
        }
    }

    #[test]
    fn durable_defaults_preserve_linux_and_handle_missing_mac_home() {
        assert_eq!(
            models_dir_from_values(None, Some("  "), Some(OsStr::new("/Users/speaker")), true),
            PathBuf::from("/Users/speaker/Library/Application Support/isosyll/teacher-models")
        );
        assert_eq!(
            models_dir_from_values(None, None, None, false),
            PathBuf::from(DEFAULT_MODELS_DIR)
        );
        for home in [None, Some(OsStr::new("relative"))] {
            assert_eq!(
                models_dir_from_values(None, None, home, true),
                PathBuf::from("/var/empty/Library/Application Support/isosyll/teacher-models")
            );
        }
    }
}
