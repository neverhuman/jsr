//! `ultra.r1-weights/v1` loader: `arch.json` + `weights.safetensors` into packed weights.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use ultra_frontend::{GlobalCmvn, TrainerMelConfig, MEL_BINS};
use ultra_gp::TokenTable;

use crate::safetensors::LazyTensors;
use crate::EngineError;

mod arch_json;
mod layers;
pub use layers::QAT_STEM_KINDS;
pub mod prepared;
mod slim_int8;
use arch_json::{bounded, file, verify, RawArch};

pub const WEIGHTS_SCHEMA: &str = "ultra.r1-weights/v1";

mod types;
pub use types::*;

/// Everything the engine needs, loaded and packed once, shared read-only by all workers.
#[derive(Debug)]
pub struct Model {
    pub arch: Arch,
    pub root: PathBuf,
    /// Layer-1 stem conv: `[9][stem_ch]` taps (kh * 3 + kw, channel contiguous) and bias.
    pub c1_w: Vec<f32>,
    pub c1_b: Vec<f32>,
    /// Layer-2 stem conv as a GEMM with K ordered (kh, kw, c_in).
    pub c2: Linear,
    /// Stem projection with K ordered (f, c) to match the channel-last layer-2 output.
    pub stem_out: Linear,
    pub blocks: Vec<Block>,
    pub final_norm: Option<Norm>,
    /// Multirate: 25 Hz pair -> 12.5 Hz projection (`d x 2d`) and its restoration (`2d x d`).
    pub pair: Option<Linear>,
    pub restore: Option<Linear>,
    pub enc_proj: Linear,
    /// Predictor embedding table `[vocab][pred_emb]`.
    pub emb: Vec<f32>,
    pub pred_proj: Linear,
    /// Precomputed predictor halves for compact vocabularies (`vocab <= 1024`).
    pub pred_cache: Option<PredCache>,
    pub joiner_out: Linear,
    /// Optional auxiliary CTC linear projection `[ctc_vocab, d]` (fp32, loaded when present in
    /// `weights.safetensors`; zero overhead when unused).
    pub ctc_head: Option<Linear>,
    /// Optional drop-in sidecar acoustic CTC phoneme head (`phone_head.safetensors`).
    pub phone_head: Option<crate::phone_head::PhoneHead>,
    /// Exact Cauchy-Schwarz blank-first certificates for fp32 and int8 joiner paths.
    pub blank_cert_f32: Option<BlankCert>,
    pub blank_cert_i8: Option<BlankCert>,
    pub rope_inv: Vec<f32>,
    pub mel_cfg: Arc<TrainerMelConfig>,
    pub tokens: Arc<TokenTable>,
    /// Content SHA-256 digests of the actual `arch.json`-resolved asset files loaded from disk.
    pub assets: LoadedAssetsIdentity,
    /// Set when the int8 weights were read from a prepared `weights.int8.safetensors`
    /// (no weight quantisation at load); `None` for an fp32 directory.
    pub int8_prepared: Option<prepared::PreparedInt8>,
}

impl Model {
    /// Load and pack an `ultra.r1-weights/v1` directory. `verify_hashes` checks every file's
    /// SHA-256 against `arch.json` first.
    pub fn load(root: &Path, verify_hashes: bool) -> Result<Self, EngineError> {
        Self::load_with_mode(root, verify_hashes, false)
    }

    /// Load an `ultra.r1-weights/v1` directory for live streaming RNN-T decode, skipping auxiliary
    /// FP32 tensors that live decode never reads (`ctc_head`, plus `emb`/`pred_proj` when
    /// `pred_cache` is precomputed) so they never enter cold process `VmHWM`.
    /// Callers requiring CTC rescoring (`ctc_weight > 0`) must use [`Model::load`] instead.
    pub fn load_live(root: &Path, verify_hashes: bool) -> Result<Self, EngineError> {
        Self::load_with_mode(root, verify_hashes, true)
    }

    fn load_with_mode(
        root: &Path,
        verify_hashes: bool,
        live_only: bool,
    ) -> Result<Self, EngineError> {
        let text = std::fs::read_to_string(root.join("arch.json"))?;
        let raw: RawArch = serde_json::from_str(&text)
            .map_err(|e| EngineError::Format(format!("arch.json: {e}")))?;
        if raw.schema != WEIGHTS_SCHEMA {
            return Err(EngineError::Format(format!(
                "schema {} != {WEIGHTS_SCHEMA}",
                raw.schema
            )));
        }
        let e = &raw.model.encoder;
        let multirate = match (raw.model.family.as_str(), e.family.as_str()) {
            ("dense", "dense") => false,
            ("multirate", "multirate") => true,
            _ => {
                return Err(EngineError::Unsupported(format!(
                    "encoder family {} (the engine implements dense and multirate)",
                    e.family
                )))
            }
        };
        let (lower, mid, fin) = if multirate {
            (e.lower_blocks, e.middle_blocks, e.final_blocks)
        } else {
            (e.n_blocks, 0, 0)
        };
        if multirate
            && (lower == 0
                || mid == 0
                || !e.chunk.is_multiple_of(2)
                || !e.left_context.is_multiple_of(2))
        {
            return Err(EngineError::Shape(
                "multirate needs blocks at both rates and even chunk/left".into(),
            ));
        }
        bounded("total blocks", lower + mid + fin, 256)?;
        if raw.model.config.joiner_act != "tanh" {
            return Err(EngineError::Unsupported(format!(
                "joiner activation {}",
                raw.model.config.joiner_act
            )));
        }
        bounded("d_model", e.d_model, 4096)?;
        bounded("n_heads", e.n_heads, 64)?;
        bounded("n_blocks", e.n_blocks, 256)?;
        bounded("ffn_mult", e.ffn_mult, 16)?;
        bounded("conv_kernel", e.conv_kernel, 255)?;
        bounded("stem_channels", e.stem_channels, 1024)?;
        bounded("chunk", e.chunk, 64)?;
        bounded("left_context", e.left_context, 4096)?;
        bounded("vocab_rnnt", raw.model.config.vocab_rnnt, 1 << 20)?;
        bounded("pred_emb", raw.model.config.pred_emb, 4096)?;
        bounded("joiner", raw.model.config.joiner, 4096)?;
        bounded("max_symbols", raw.decoder.max_symbols, 64)?;
        if e.n_mels != MEL_BINS
            || !e.d_model.is_multiple_of(e.n_heads)
            || !(e.d_model / e.n_heads).is_multiple_of(2)
        {
            return Err(EngineError::Shape("n_mels/d_model/n_heads".into()));
        }
        let (fe, de) = (&raw.features, &raw.decoder);
        // The frontend (ultra-frontend TrainerLogMel) and greedy rule the engine implements.
        if (
            fe.sample_rate,
            fe.frame_length,
            fe.frame_shift,
            fe.n_fft,
            fe.n_mels,
        ) != (16_000, 400, 160, 512, MEL_BINS)
            || !(fe.log_floor > 0.0 && fe.log_floor.is_finite())
        {
            return Err(EngineError::Unsupported(
                "feature spec differs from TrainerLogMel".into(),
            ));
        }
        if de.kind != "stateless"
            || de.context == 0
            || de.context != de.ctx_init.len()
            || de.context.checked_mul(raw.model.config.pred_emb).is_none()
            || de.vocab_size != raw.model.config.vocab_rnnt
            || de.joiner_activation != "tanh"
        {
            return Err(EngineError::Unsupported(
                "decoder spec needs stateless tanh and a nonempty context matching ctx_init".into(),
            ));
        }
        if e.chunk == 0 || e.left_context == 0 || e.conv_kernel < 2 {
            return Err(EngineError::Shape("chunk/left_context/conv_kernel".into()));
        }
        let slim_int8 = raw.int8.as_ref().is_some_and(|i8| i8.self_contained);
        let weights_sha256 = if slim_int8 {
            raw.int8
                .as_ref()
                .map(|i8| i8.source_weights_sha256.clone())
                .unwrap_or_default()
        } else {
            file(&raw, "weights")?.sha256.clone()
        };
        let f1 = (e.n_mels - 3) / 2 + 1;
        let arch = Arch {
            n_mels: e.n_mels,
            d: e.d_model,
            n_blocks: lower + mid + fin,
            lower,
            mid,
            fin,
            heads: e.n_heads,
            dh: e.d_model / e.n_heads,
            ffn: e.d_model * e.ffn_mult,
            kernel: e.conv_kernel,
            stem_ch: e.stem_channels,
            f1,
            f2: (f1 - 3) / 2 + 1,
            chunk: e.chunk,
            left: e.left_context,
            post_block_norm: e.post_block_norm,
            vocab: raw.model.config.vocab_rnnt,
            pred_emb: raw.model.config.pred_emb,
            joiner: raw.model.config.joiner,
            blank: raw.decoder.blank_id,
            max_symbols: raw.decoder.max_symbols,
            ctx_init: de.ctx_init.clone(),
            log_floor: raw.features.log_floor,
            checkpoint_sha256: raw.source.checkpoint_sha256.clone(),
            weights_sha256,
            qat_stem_int8: layers::qat_stem_int8(raw.model.config.qat_stem.as_deref())?,
        };
        if arch.blank >= arch.vocab || arch.ctx_init.iter().any(|&c| c >= arch.vocab) {
            return Err(EngineError::Format(
                "blank_id / ctx_init out of vocabulary".into(),
            ));
        }
        // Every declared payload verified exactly once (no duplicate SHA-256 passes).
        let required_keys: &[&str] = if slim_int8 {
            &["weights_int8", "tokens", "mel_fbank", "bpe"]
        } else {
            &["weights", "tokens", "mel_fbank", "bpe"]
        };
        for &key in required_keys {
            file(&raw, key)?;
        }
        let mut verified = std::collections::BTreeMap::new();
        let mut verified_sha256 = std::collections::BTreeMap::new();
        for (key, f) in &raw.files {
            if slim_int8 && key == "weights" {
                continue;
            }
            verified.insert(key.as_str(), verify(root, f, verify_hashes)?);
            if verify_hashes {
                verified_sha256.insert(key.as_str(), f.sha256.clone());
            }
        }
        let asset_sha256 = |key: &str| -> Result<String, EngineError> {
            if let Some(hex) = verified_sha256.get(key) {
                return Ok(hex.clone());
            }
            arch_json::sha256_file(&verified[key])
        };
        let assets = LoadedAssetsIdentity {
            tokens_sha256: Some(asset_sha256("tokens")?),
            bpe_sha256: Some(asset_sha256("bpe")?),
            mel_fbank_sha256: Some(asset_sha256("mel_fbank")?),
        };
        let st_path = if slim_int8 {
            &verified["weights_int8"]
        } else {
            &verified["weights"]
        };
        let st = LazyTensors::open(st_path)?;
        if st.metadata.get("checkpoint_sha256") != Some(&arch.checkpoint_sha256) {
            return Err(EngineError::Integrity(
                "safetensors metadata checkpoint_sha256 differs from arch.json".into(),
            ));
        }
        let tokens = Arc::new(TokenTable::from_file(&verified["tokens"], arch.vocab)?);
        let cmvn = GlobalCmvn::new(&raw.features.cmvn.mean, &raw.features.cmvn.istd)?;
        let mel_cfg = Arc::new(TrainerMelConfig::from_fbank_file(
            &verified["mel_fbank"],
            arch.log_floor,
            cmvn,
        )?);
        let ckpt_mean = st.f32("cmvn.mean", &[arch.n_mels])?;
        let ckpt_istd = st.f32("cmvn.istd", &[arch.n_mels])?;
        if ckpt_mean != raw.features.cmvn.mean || ckpt_istd != raw.features.cmvn.istd {
            return Err(EngineError::Integrity(
                "arch.json cmvn (mean or istd) differs from weights".into(),
            ));
        }
        // Prepared int8: linear layers stored in the artifact never get fp32 weights in memory.
        let int8_only = |prefix: &str| -> bool {
            raw.int8.as_ref().is_some_and(|i8| {
                arch_json::kind_of(prefix).is_some_and(|k| !i8.fp32_kinds.iter().any(|f| f == k))
            })
        };
        let has_ctc_in_file = st.contains("ctc_head.weight") && st.contains("ctc_head.bias");
        let mut model =
            Self::from_tensors(arch, &st, root, mel_cfg, tokens, &int8_only, live_only)?;
        model.assets = assets;
        if let Some(i8) = &raw.int8 {
            let wf = file(&raw, "weights_int8")?;
            let path = verified
                .get("weights_int8")
                .ok_or_else(|| EngineError::Format("arch.json has no files.weights_int8".into()))?;
            let sha = if verify_hashes {
                wf.sha256.clone()
            } else {
                arch_json::sha256_file(path)?
            };
            if slim_int8 {
                let aux =
                    slim_int8::aux_fp32_names(&model.arch, &i8.fp32_kinds, has_ctc_in_file).len();
                model.load_prepared_int8_from(&st, sha, i8, aux)?;
            } else {
                let st_i8 = LazyTensors::open(path)?;
                model.load_prepared_int8_from(&st_i8, sha, i8, 0)?;
            }
        }
        drop(st);
        model.refresh_blank_cert_i8();
        model.apply_qat_stem()?;
        model.phone_head = crate::phone_head::PhoneHead::load_optional(root, model.arch.d)?;
        Ok(model)
    }
}

mod load;
