//! CLI argument parser for `engine_eval`.

use super::kinds;
use std::path::PathBuf;
use ultra_engine::{Isa, Precision};

pub(super) struct Args {
    pub(super) weights: PathBuf,
    pub(super) npz: PathBuf,
    pub(super) panel: Option<PathBuf>,
    pub(super) cache_dir: PathBuf,
    pub(super) qualifying: bool,
    pub(super) int8_fp32_kinds: Vec<String>,
    pub(super) int8_stem_kinds: Vec<String>,
    pub(super) sealed_read: Option<String>,
    pub(super) beam: usize,
    pub(super) beam_max_symbols: usize,
    pub(super) beam_margin: f32,
    pub(super) lm_path: Option<PathBuf>,
    pub(super) lm_weight: f32,
    pub(super) lodr_weight: f32,
    pub(super) blank_penalty: f32,
    pub(super) kv_int8: bool,
    pub(super) fold_prenorm: bool,
    pub(super) repo: Option<PathBuf>,
    pub(super) looks: Option<PathBuf>,
    pub(super) out: PathBuf,
    pub(super) reference: Option<PathBuf>,
    pub(super) limit: usize,
    pub(super) streams: usize,
    pub(super) packet_ms: usize,
    pub(super) precision: Precision,
    pub(super) chunk: Option<usize>,
    pub(super) max_chunks: usize,
    pub(super) int8_stem: bool,
    pub(super) act7: bool,
    pub(super) gemm_threads: usize,
    pub(super) isa: Isa,
    pub(super) profile: bool,
}

pub(super) fn parse() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let mut a = Args {
        weights: PathBuf::new(),
        npz: PathBuf::new(),
        panel: None,
        cache_dir: std::env::var_os("JSR_DATA")
            .map_or_else(|| PathBuf::from("/mnt/xbabe3-external/jsr"), PathBuf::from)
            .join("cache/librispeech_pcm"),
        qualifying: false,
        int8_fp32_kinds: Vec::new(),
        int8_stem_kinds: Vec::new(),
        sealed_read: None,
        beam: 1,
        beam_max_symbols: 1,
        beam_margin: 0.0,
        lm_path: None,
        lm_weight: 0.0,
        lodr_weight: 0.0,
        blank_penalty: 0.0,
        kv_int8: false,
        fold_prenorm: false,
        repo: None,
        looks: None,
        out: PathBuf::new(),
        reference: None,
        limit: 400,
        streams: 16,
        packet_ms: 20,
        precision: Precision::F32,
        chunk: None,
        max_chunks: 1,
        int8_stem: false,
        act7: false,
        gemm_threads: 1,
        isa: Isa::detect(),
        profile: false,
    };
    while let Some(k) = it.next() {
        let mut v = || it.next().ok_or_else(|| format!("{k} needs a value"));
        match k.as_str() {
            "--weights" => a.weights = v()?.into(),
            "--npz" => a.npz = v()?.into(),
            "--out" => a.out = v()?.into(),
            "--profile" => a.profile = true,
            "--int8-stem" => a.int8_stem = true,
            "--panel" => a.panel = Some(v()?.into()),
            "--cache-dir" => a.cache_dir = v()?.into(),
            "--qualifying" => a.qualifying = true,
            "--sealed-read" => a.sealed_read = Some(v()?),
            "--beam" => a.beam = v()?.parse().map_err(|e| format!("--beam: {e}"))?,
            "--beam-max-symbols" => {
                a.beam_max_symbols = v()?
                    .parse()
                    .map_err(|e| format!("--beam-max-symbols: {e}"))?
            }
            "--beam-margin" => {
                a.beam_margin = v()?.parse().map_err(|e| format!("--beam-margin: {e}"))?
            }
            "--lm" => a.lm_path = Some(v()?.into()),
            "--lm-weight" => a.lm_weight = v()?.parse().map_err(|e| format!("--lm-weight: {e}"))?,
            "--lodr-weight" => {
                a.lodr_weight = v()?.parse().map_err(|e| format!("--lodr-weight: {e}"))?
            }
            "--blank-penalty" => {
                a.blank_penalty = v()?.parse().map_err(|e| format!("--blank-penalty: {e}"))?
            }
            "--kv-int8" => a.kv_int8 = true,
            "--fold-prenorm" => a.fold_prenorm = true,
            "--repo" => a.repo = Some(v()?.into()),
            "--looks" => a.looks = Some(v()?.into()),
            "--int8-fp32-kinds" => a.int8_fp32_kinds = kinds(&v()?),
            "--int8-stem-kinds" => {
                a.int8_stem_kinds = kinds(&v()?);
                a.int8_stem = true;
            }
            "--act7" => a.act7 = true,
            "--gemm-threads" => {
                a.gemm_threads = v()?.parse().map_err(|e| format!("--gemm-threads: {e}"))?
            }
            "--chunk" => {
                a.chunk = Some(v()?.parse().map_err(|e| format!("--chunk: {e}"))?);
            }
            "--max-chunks" => {
                a.max_chunks = v()?.parse().map_err(|e| format!("--max-chunks: {e}"))?
            }
            "--reference" => a.reference = Some(v()?.into()),
            "--limit" => a.limit = v()?.parse().map_err(|e| format!("--limit: {e}"))?,
            "--streams" => a.streams = v()?.parse().map_err(|e| format!("--streams: {e}"))?,
            "--packet-ms" => a.packet_ms = v()?.parse().map_err(|e| format!("--packet-ms: {e}"))?,
            "--precision" => a.precision = Precision::parse(&v()?).map_err(|e| e.to_string())?,
            "--isa" => {
                a.isa = match v()?.as_str() {
                    "scalar" => Isa::Scalar,
                    "avx2fma" => Isa::Avx2Fma,
                    "avx512vnni" => Isa::Avx512Vnni,
                    "neon" => Isa::Neon,
                    o => return Err(format!("unknown isa {o}")),
                }
            }
            o => return Err(format!("unknown argument {o}")),
        }
    }
    if a.weights.as_os_str().is_empty()
        || (a.npz.as_os_str().is_empty() == a.panel.is_none())
        || a.out.as_os_str().is_empty()
    {
        return Err("--weights, --out and exactly one of --npz / --panel are required".into());
    }
    if a.qualifying && a.panel.is_none() {
        return Err("--qualifying requires --panel".into());
    }
    if a.int8_stem && a.int8_stem_kinds.is_empty() {
        a.int8_stem_kinds = vec!["stem_c2".into(), "stem_out".into()];
    }
    if a.streams == 0 || a.packet_ms == 0 {
        return Err("--streams and --packet-ms must be positive".into());
    }
    Ok(a)
}
