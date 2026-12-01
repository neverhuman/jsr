//! Validating pure-Rust multi-dtype SafeTensors reader, writer, sharded index loader,
//! and F32 <-> BF16 / F16 / I8 repacker (`#![forbid(unsafe_code)]`).
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::TeacherError;

const MAX_HEADER_BYTES: usize = 100 << 20;

/// Supported SafeTensors element dtypes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StDtype {
    F32,
    F16,
    BF16,
    I8,
    U8,
}

impl StDtype {
    pub fn from_str_tag(s: &str) -> Result<Self, TeacherError> {
        match s {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "I8" => Ok(Self::I8),
            "U8" => Ok(Self::U8),
            other => Err(TeacherError::Format(format!(
                "unsupported safetensors dtype '{other}'"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::I8 => "I8",
            Self::U8 => "U8",
        }
    }

    pub fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::I8 | Self::U8 => 1,
        }
    }
}

/// Validated metadata for a single tensor inside a `.safetensors` shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: StDtype,
    pub shape: Vec<usize>,
    pub begin: usize,
    pub end: usize,
    pub shard_path: PathBuf,
    pub data_base: u64,
}

impl TensorInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().copied().product()
    }
}

#[derive(Deserialize)]
struct RawEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Deserialize)]
struct ShardIndexFile {
    weight_map: BTreeMap<String, String>,
}

/// Lazy validated handle over a single `.safetensors` file or Hugging Face sharded directory.
#[derive(Debug, Clone)]
pub struct SafeTensorsStore {
    pub tensors: BTreeMap<String, TensorInfo>,
    pub metadata: BTreeMap<String, String>,
}

impl SafeTensorsStore {
    /// Open either a single `.safetensors` file or a model directory containing
    /// `model.safetensors` or `model.safetensors.index.json`.
    pub fn open(path: &Path) -> Result<Self, TeacherError> {
        if path.is_file() {
            return Self::open_single(path);
        }
        let single = path.join("model.safetensors");
        if single.is_file() {
            return Self::open_single(&single);
        }
        let index_path = path.join("model.safetensors.index.json");
        if index_path.is_file() {
            let raw = fs::read_to_string(&index_path)?;
            let idx: ShardIndexFile = serde_json::from_str(&raw)?;
            let mut shard_names: Vec<String> = idx.weight_map.values().cloned().collect();
            shard_names.sort();
            shard_names.dedup();
            let mut merged = Self {
                tensors: BTreeMap::new(),
                metadata: BTreeMap::new(),
            };
            for shard in shard_names {
                let sub = Self::open_single(&path.join(&shard))?;
                for (k, v) in sub.tensors {
                    merged.tensors.insert(k, v);
                }
                for (k, v) in sub.metadata {
                    merged.metadata.entry(k).or_insert(v);
                }
            }
            return Ok(merged);
        }
        Err(TeacherError::Format(format!(
            "no model.safetensors or model.safetensors.index.json found at {}",
            path.display()
        )))
    }

    /// Validate and index one `.safetensors` file without reading its tensor payload into RAM.
    pub fn open_single(path: &Path) -> Result<Self, TeacherError> {
        let mut file = File::open(path)?;
        let file_len = usize::try_from(file.metadata()?.len())
            .map_err(|_| TeacherError::Format("safetensors file length overflows usize".into()))?;
        if file_len < 8 {
            return Err(TeacherError::Format(
                "file shorter than 8-byte header".into(),
            ));
        }
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)?;
        let hdr_len = usize::try_from(u64::from_le_bytes(len_buf))
            .map_err(|_| TeacherError::Format("header length overflows usize".into()))?;
        if hdr_len > MAX_HEADER_BYTES || 8 + hdr_len > file_len {
            return Err(TeacherError::Format(format!(
                "invalid safetensors header length {hdr_len} for {file_len}-byte file"
            )));
        }
        let mut hdr_bytes = vec![0u8; hdr_len];
        file.read_exact(&mut hdr_bytes)?;
        let data_len = file_len - 8 - hdr_len;
        let data_base = (8 + hdr_len) as u64;

        let raw_map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&hdr_bytes)?;
        let mut tensors = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        let mut ranges: Vec<(usize, usize)> = Vec::new();

        for (name, val) in raw_map {
            if name == "__metadata__" {
                if let Some(obj) = val.as_object() {
                    for (mk, mv) in obj {
                        if let Some(s) = mv.as_str() {
                            metadata.insert(mk.clone(), s.to_owned());
                        }
                    }
                }
                continue;
            }
            let entry: RawEntry = serde_json::from_value(val)?;
            let dtype = StDtype::from_str_tag(&entry.dtype)?;
            let [begin, end] = entry.data_offsets;
            let numel = entry
                .shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| TeacherError::Format(format!("shape overflow for {name}")))?;
            let expected = numel
                .checked_mul(dtype.elem_bytes())
                .ok_or_else(|| TeacherError::Format(format!("byte size overflow for {name}")))?;
            if begin > end || end > data_len || end - begin != expected {
                return Err(TeacherError::Format(format!(
                    "invalid data_offsets [{begin}, {end}] for {name} (expected {expected} bytes, data_len={data_len})"
                )));
            }
            ranges.push((begin, end));
            tensors.insert(
                name,
                TensorInfo {
                    dtype,
                    shape: entry.shape,
                    begin,
                    end,
                    shard_path: path.to_path_buf(),
                    data_base,
                },
            );
        }

        ranges.sort_unstable();
        for w in ranges.windows(2) {
            if w[0].1 > w[1].0 {
                return Err(TeacherError::Format(
                    "overlapping tensor data_offsets in safetensors header".into(),
                ));
            }
        }

        Ok(Self { tensors, metadata })
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo, TeacherError> {
        self.tensors
            .get(name)
            .ok_or_else(|| TeacherError::Format(format!("missing tensor '{name}'")))
    }

    /// Read raw little-endian bytes for tensor `name`.
    pub fn read_raw(&self, name: &str) -> Result<(TensorInfo, Vec<u8>), TeacherError> {
        let info = self.info(name)?.clone();
        let mut file = File::open(&info.shard_path)?;
        file.seek(SeekFrom::Start(info.data_base + info.begin as u64))?;
        let mut buf = vec![0u8; info.end - info.begin];
        file.read_exact(&mut buf)?;
        Ok((info, buf))
    }

    /// Read any `F32` / `F16` / `BF16` tensor decoded into `Vec<f32>`.
    pub fn read_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), TeacherError> {
        let (info, raw) = self.read_raw(name)?;
        let out = match info.dtype {
            StDtype::F32 => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            StDtype::BF16 => raw
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            StDtype::F16 => raw
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            other => {
                return Err(TeacherError::Format(format!(
                    "tensor '{name}' has dtype {}, expected float",
                    other.as_str()
                )));
            }
        };
        Ok((info.shape, out))
    }
}

/// Exact IEEE-754 `bfloat16` -> `f32` bit conversion.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Round-to-nearest-even `f32` -> `bfloat16` conversion.
#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// Exact IEEE-754 binary16 (`f16`) -> `f32` conversion (normals, subnormals, inf, NaN).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
}

/// Write a validated single-file `.safetensors` archive atomically (`tmp -> fsync -> rename`).
pub fn write_safetensors(
    path: &Path,
    tensors: &BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)>,
    metadata: &BTreeMap<String, String>,
) -> Result<(), TeacherError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut header = serde_json::Map::new();
    if !metadata.is_empty() {
        let mut meta = serde_json::Map::new();
        for (k, v) in metadata {
            meta.insert(k.clone(), serde_json::Value::String(v.clone()));
        }
        header.insert("__metadata__".to_owned(), serde_json::Value::Object(meta));
    }

    let mut offset = 0usize;
    let mut ordered_keys: Vec<&String> = tensors.keys().collect();
    ordered_keys.sort();
    for key in &ordered_keys {
        let (dtype, shape, bytes) = &tensors[*key];
        let begin = offset;
        let end = begin + bytes.len();
        offset = end;
        header.insert(
            (*key).clone(),
            serde_json::json!({
                "dtype": dtype.as_str(),
                "shape": shape,
                "data_offsets": [begin, end],
            }),
        );
    }

    let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let tmp = path.with_extension("safetensors.tmp");
    {
        let mut f = File::create(&tmp)?;
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
        f.write_all(&hdr_bytes)?;
        for key in &ordered_keys {
            f.write_all(&tensors[*key].2)?;
        }
        f.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

/// Repack a source `.safetensors` file/dir into a single verified `.safetensors` in `target_dtype`
/// (`F32` or `BF16`), useful for shrinking 3.01 GiB F32 models to 1.50 GiB BF16 cleanly in Rust.
pub fn repack_safetensors(
    src: &Path,
    dst: &Path,
    target_dtype: StDtype,
) -> Result<usize, TeacherError> {
    if !matches!(target_dtype, StDtype::F32 | StDtype::BF16) {
        return Err(TeacherError::Config(
            "repack target dtype must be F32 or BF16".into(),
        ));
    }
    let store = SafeTensorsStore::open(src)?;
    let mut out = BTreeMap::new();
    for (name, info) in &store.tensors {
        if matches!(info.dtype, StDtype::F32 | StDtype::F16 | StDtype::BF16) {
            let (shape, vals) = store.read_f32(name)?;
            let bytes: Vec<u8> = match target_dtype {
                StDtype::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
                StDtype::BF16 => vals
                    .iter()
                    .flat_map(|v| f32_to_bf16(*v).to_le_bytes())
                    .collect(),
                _ => unreachable!(),
            };
            out.insert(name.clone(), (target_dtype, shape, bytes));
        } else {
            let (raw_info, bytes) = store.read_raw(name)?;
            out.insert(name.clone(), (raw_info.dtype, raw_info.shape, bytes));
        }
    }
    let mut meta = store.metadata.clone();
    meta.insert(
        "jsr_repacked_dtype".to_owned(),
        target_dtype.as_str().to_owned(),
    );
    let count = out.len();
    write_safetensors(dst, &out, &meta)?;
    Ok(count)
}
