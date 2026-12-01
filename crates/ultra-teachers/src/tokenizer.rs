//! Pure-Rust Hugging Face `tokenizer.json` byte-level BPE decoder & special-token resolver
//! (works identically for Whisper `large-v3-turbo` and Qwen3-ASR without C/onig dependencies).
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::Deserialize;
use ultra_personal::TeacherWordScore;

use crate::TeacherError;

#[derive(Deserialize)]
struct HfTokenizerFile {
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    model: HfTokenizerModel,
}

#[derive(Deserialize)]
struct HfAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Deserialize)]
struct HfTokenizerModel {
    vocab: BTreeMap<String, u32>,
}

/// Decoded token stream item paired with its calibrated softmax probability & log-probability.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredToken {
    pub id: u32,
    pub prob: f32,
    pub logprob: f32,
}

/// Pure-Rust byte-level BPE tokenizer loaded directly from Hugging Face `tokenizer.json`.
#[derive(Debug, Clone)]
pub struct HfBpeTokenizer {
    id_to_piece: Vec<Option<String>>,
    piece_to_id: BTreeMap<String, u32>,
    special_ids: BTreeMap<u32, String>,
    byte_decoder: BTreeMap<char, u8>,
}

#[derive(Deserialize)]
struct HfTokenizerConfigFile {
    #[serde(default)]
    added_tokens_decoder: BTreeMap<String, HfAddedTokenDecoderEntry>,
}

#[derive(Deserialize)]
struct HfAddedTokenDecoderEntry {
    content: String,
    #[serde(default)]
    special: bool,
}

impl HfBpeTokenizer {
    /// Load tokenizer from a Hugging Face model directory (supports both `tokenizer.json`
    /// and classic Whisper `vocab.json` + `added_tokens.json` / `tokenizer_config.json`).
    pub fn from_model_dir(model_dir: &Path) -> Result<Self, TeacherError> {
        let fast = model_dir.join("tokenizer.json");
        if fast.is_file() {
            return Self::from_file(&fast);
        }
        let vocab_path = model_dir.join("vocab.json");
        if !vocab_path.is_file() {
            return Err(TeacherError::Format(format!(
                "neither tokenizer.json nor vocab.json found in {}",
                model_dir.display()
            )));
        }
        let vocab: BTreeMap<String, u32> = serde_json::from_str(&fs::read_to_string(&vocab_path)?)?;
        let mut added = Vec::new();
        let cfg_path = model_dir.join("tokenizer_config.json");
        if cfg_path.is_file() {
            if let Ok(cfg) =
                serde_json::from_str::<HfTokenizerConfigFile>(&fs::read_to_string(&cfg_path)?)
            {
                for (id_str, entry) in cfg.added_tokens_decoder {
                    if let Ok(id) = id_str.parse::<u32>() {
                        added.push(HfAddedToken {
                            id,
                            content: entry.content,
                            special: entry.special,
                        });
                    }
                }
            }
        }
        let added_path = model_dir.join("added_tokens.json");
        if added_path.is_file() {
            if let Ok(map) =
                serde_json::from_str::<BTreeMap<String, u32>>(&fs::read_to_string(&added_path)?)
            {
                for (content, id) in map {
                    if !added.iter().any(|t| t.id == id) {
                        let special = content.starts_with("<|") && content.ends_with("|>");
                        added.push(HfAddedToken {
                            id,
                            content,
                            special,
                        });
                    }
                }
            }
        }
        Self::build(vocab, added)
    }

    pub fn from_file(path: &Path) -> Result<Self, TeacherError> {
        let raw = fs::read_to_string(path)?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(raw: &str) -> Result<Self, TeacherError> {
        let parsed: HfTokenizerFile = serde_json::from_str(raw)?;
        Self::build(parsed.model.vocab, parsed.added_tokens)
    }

    fn build(
        vocab: BTreeMap<String, u32>,
        added_tokens: Vec<HfAddedToken>,
    ) -> Result<Self, TeacherError> {
        let mut max_id = 0u32;
        for &id in vocab.values() {
            max_id = max_id.max(id);
        }
        for tok in &added_tokens {
            max_id = max_id.max(tok.id);
        }

        let mut id_to_piece = vec![None; max_id as usize + 1];
        let mut piece_to_id = BTreeMap::new();
        for (piece, id) in vocab {
            id_to_piece[id as usize] = Some(piece.clone());
            piece_to_id.insert(piece, id);
        }

        let mut special_ids = BTreeMap::new();
        for tok in added_tokens {
            id_to_piece[tok.id as usize] = Some(tok.content.clone());
            piece_to_id.insert(tok.content.clone(), tok.id);
            if tok.special {
                special_ids.insert(tok.id, tok.content);
            }
        }

        Ok(Self {
            id_to_piece,
            piece_to_id,
            special_ids,
            byte_decoder: gpt2_unicode_to_byte(),
        })
    }

    pub fn token_id(&self, piece: &str) -> Option<u32> {
        self.piece_to_id.get(piece).copied()
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special_ids.contains_key(&id)
    }

    /// Decode a token ID sequence (skipping special tokens) into clean UTF-8 text.
    pub fn decode_skip_special(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if self.is_special(id) {
                continue;
            }
            if let Some(piece) = self.id_to_piece.get(id as usize).and_then(|o| o.as_ref()) {
                self.push_piece_bytes(piece, &mut bytes);
            }
        }
        String::from_utf8_lossy(&bytes).trim().to_owned()
    }

    /// Group scored subword tokens into word-level calibrated probabilities (geometric mean
    /// across each word's constituent BPE tokens) for per-word spot-check highlighting.
    pub fn decode_with_word_scores(
        &self,
        tokens: &[ScoredToken],
    ) -> (String, Vec<TeacherWordScore>) {
        let mut all_bytes = Vec::new();
        let mut words = Vec::new();
        let mut cur_word_bytes = Vec::new();
        let mut cur_logprob_sum = 0.0_f64;
        let mut cur_tok_count = 0usize;

        let flush = |bytes: &mut Vec<u8>,
                     lp_sum: &mut f64,
                     cnt: &mut usize,
                     out: &mut Vec<TeacherWordScore>| {
            if *cnt == 0 {
                bytes.clear();
                return;
            }
            let text = String::from_utf8_lossy(bytes).trim().to_owned();
            if !text.is_empty() {
                let avg_lp = (*lp_sum / (*cnt as f64)) as f32;
                out.push(TeacherWordScore {
                    word: text,
                    prob: avg_lp.exp().clamp(0.0, 1.0),
                    logprob: avg_lp,
                });
            }
            bytes.clear();
            *lp_sum = 0.0;
            *cnt = 0;
        };

        for tok in tokens {
            if self.is_special(tok.id) {
                continue;
            }
            let Some(piece) = self
                .id_to_piece
                .get(tok.id as usize)
                .and_then(|o| o.as_ref())
            else {
                continue;
            };
            let mut piece_bytes = Vec::new();
            self.push_piece_bytes(piece, &mut piece_bytes);
            all_bytes.extend_from_slice(&piece_bytes);

            let starts_space = piece_bytes.first().is_some_and(|b| b.is_ascii_whitespace());
            if starts_space && !cur_word_bytes.is_empty() {
                flush(
                    &mut cur_word_bytes,
                    &mut cur_logprob_sum,
                    &mut cur_tok_count,
                    &mut words,
                );
            }
            cur_word_bytes.extend_from_slice(&piece_bytes);
            cur_logprob_sum += f64::from(tok.logprob);
            cur_tok_count += 1;
        }
        flush(
            &mut cur_word_bytes,
            &mut cur_logprob_sum,
            &mut cur_tok_count,
            &mut words,
        );

        let full_text = String::from_utf8_lossy(&all_bytes).trim().to_owned();
        (full_text, words)
    }

    fn push_piece_bytes(&self, piece: &str, out: &mut Vec<u8>) {
        for ch in piece.chars() {
            if let Some(&b) = self.byte_decoder.get(&ch) {
                out.push(b);
            } else {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
}

/// Exact GPT-2 / Whisper / Qwen byte-level BPE inverse unicode map (`bytes_to_unicode()`).
fn gpt2_unicode_to_byte() -> BTreeMap<char, u8> {
    let mut bs: Vec<u32> = Vec::new();
    bs.extend(u32::from(b'!')..=u32::from(b'~'));
    bs.extend(0xA1..=0xAC);
    bs.extend(0xAE..=0xFF);
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0..=255u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = BTreeMap::new();
    for (b, c) in bs.into_iter().zip(cs) {
        if let Some(ch) = char::from_u32(c) {
            map.insert(ch, b as u8);
        }
    }
    map
}
