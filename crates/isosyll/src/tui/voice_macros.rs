//! Zero-dependency pure-Rust `voice_macros.toml` loader for user-customizable voice paths,
//! timed tours, and spoken command aliases.
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// One user-defined multi-step instant voice path (`[[path]]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoicePathMacro {
    pub trigger: String,
    pub label: String,
    pub steps: Vec<String>,
}

/// One user-defined timed showcase tour (`[[tour]]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoiceTourMacro {
    pub trigger: String,
    pub label: String,
    pub beat_ms: u64,
    pub beats: Vec<Vec<String>>,
}

/// Loaded user-editable voice macro bank (aliases + custom multi-step paths + custom tours).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct VoiceMacroBank {
    pub source_path: Option<PathBuf>,
    pub aliases: BTreeMap<String, String>,
    pub paths: Vec<VoicePathMacro>,
    pub tours: Vec<VoiceTourMacro>,
}

impl VoiceMacroBank {
    /// OS-standard config path (`~/.config/isosyll/voice_macros.toml` on Linux,
    /// `~/Library/Application Support/isosyll/voice_macros.toml` on macOS).
    pub fn default_path() -> PathBuf {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            if !xdg.is_empty() {
                return PathBuf::from(xdg).join("isosyll").join("voice_macros.toml");
            }
        }
        let home = std::env::var_os("HOME").map_or_else(|| PathBuf::from("."), PathBuf::from);
        if cfg!(target_os = "macos") {
            home.join("Library")
                .join("Application Support")
                .join("isosyll")
                .join("voice_macros.toml")
        } else {
            home.join(".config")
                .join("isosyll")
                .join("voice_macros.toml")
        }
    }

    /// Load `voice_macros.toml` if present; missing file returns an empty bank cleanly.
    pub fn load_optional(path: Option<&Path>) -> Result<Self, String> {
        let resolved = match path {
            Some(p) => p.to_path_buf(),
            None => Self::default_path(),
        };
        if !resolved.is_file() {
            return Ok(Self {
                source_path: Some(resolved),
                ..Self::default()
            });
        }
        let raw = std::fs::read_to_string(&resolved)
            .map_err(|e| format!("read {}: {e}", resolved.display()))?;
        let mut bank = Self::parse_toml(&raw)?;
        bank.source_path = Some(resolved);
        Ok(bank)
    }

    /// Parse our clean TOML subset (`[aliases]`, `[[path]]`, `[[tour]]`) with cycle protection.
    pub fn parse_toml(input: &str) -> Result<Self, String> {
        enum Section {
            None,
            Aliases,
            Path,
            Tour,
        }
        let mut bank = Self::default();
        let mut sec = Section::None;
        let mut cur_path: Option<VoicePathMacro> = None;
        let mut cur_tour: Option<VoiceTourMacro> = None;

        let flush_path = |cur: &mut Option<VoicePathMacro>,
                          out: &mut Vec<VoicePathMacro>|
         -> Result<(), String> {
            if let Some(mut p) = cur.take() {
                p.trigger = normalize_phrase(&p.trigger);
                if p.trigger.is_empty() {
                    return Err("[[path]] entry missing non-empty trigger".into());
                }
                if p.steps.is_empty() {
                    return Err(format!("[[path]] '{}' has empty steps", p.trigger));
                }
                if p.label.is_empty() {
                    p.label = format!("Path: {}", p.trigger);
                }
                if p.steps.iter().any(|s| normalize_phrase(s) == p.trigger) {
                    return Err(format!("[[path]] '{}' cannot invoke itself", p.trigger));
                }
                out.push(p);
            }
            Ok(())
        };

        let flush_tour = |cur: &mut Option<VoiceTourMacro>,
                          out: &mut Vec<VoiceTourMacro>|
         -> Result<(), String> {
            if let Some(mut t) = cur.take() {
                t.trigger = normalize_phrase(&t.trigger);
                if t.trigger.is_empty() {
                    return Err("[[tour]] entry missing non-empty trigger".into());
                }
                if t.beats.is_empty() {
                    return Err(format!("[[tour]] '{}' has empty beats", t.trigger));
                }
                if t.label.is_empty() {
                    t.label = format!("Tour: {}", t.trigger);
                }
                t.beat_ms = t.beat_ms.clamp(800, 30_000);
                out.push(t);
            }
            Ok(())
        };

        for (line_no, raw_line) in input.lines().enumerate() {
            let line = strip_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line == "[aliases]" {
                flush_path(&mut cur_path, &mut bank.paths)?;
                flush_tour(&mut cur_tour, &mut bank.tours)?;
                sec = Section::Aliases;
                continue;
            }
            if line == "[[path]]" {
                flush_path(&mut cur_path, &mut bank.paths)?;
                flush_tour(&mut cur_tour, &mut bank.tours)?;
                cur_path = Some(VoicePathMacro {
                    trigger: String::new(),
                    label: String::new(),
                    steps: Vec::new(),
                });
                sec = Section::Path;
                continue;
            }
            if line == "[[tour]]" {
                flush_path(&mut cur_path, &mut bank.paths)?;
                flush_tour(&mut cur_tour, &mut bank.tours)?;
                cur_tour = Some(VoiceTourMacro {
                    trigger: String::new(),
                    label: String::new(),
                    beat_ms: 3_200,
                    beats: Vec::new(),
                });
                sec = Section::Tour;
                continue;
            }
            let Some((raw_k, raw_v)) = line.split_once('=') else {
                return Err(format!("line {}: expected key = value", line_no + 1));
            };
            let key = unquote(raw_k.trim())?;
            let val = raw_v.trim();
            match sec {
                Section::None => {
                    return Err(format!(
                        "line {}: key '{key}' outside [aliases] / [[path]] / [[tour]]",
                        line_no + 1
                    ));
                }
                Section::Aliases => {
                    let k = normalize_phrase(&key);
                    let v = normalize_phrase(&unquote(val)?);
                    if !k.is_empty() && !v.is_empty() && k != v {
                        bank.aliases.insert(k, v);
                    }
                }
                Section::Path => {
                    let Some(p) = cur_path.as_mut() else {
                        continue;
                    };
                    match key.as_str() {
                        "trigger" => p.trigger = unquote(val)?,
                        "label" => p.label = unquote(val)?,
                        "steps" => p.steps = parse_string_list(val, line_no + 1)?,
                        other => {
                            return Err(format!(
                                "line {}: unknown [[path]] key '{other}'",
                                line_no + 1
                            ));
                        }
                    }
                }
                Section::Tour => {
                    let Some(t) = cur_tour.as_mut() else {
                        continue;
                    };
                    match key.as_str() {
                        "trigger" => t.trigger = unquote(val)?,
                        "label" => t.label = unquote(val)?,
                        "beat_ms" => {
                            t.beat_ms = val.parse::<u64>().map_err(|_| {
                                format!("line {}: invalid beat_ms '{val}'", line_no + 1)
                            })?;
                        }
                        "beats" => {
                            let items = parse_string_list(val, line_no + 1)?;
                            t.beats = items
                                .into_iter()
                                .map(|b| {
                                    b.split('+')
                                        .map(normalize_phrase)
                                        .filter(|s| !s.is_empty())
                                        .collect::<Vec<_>>()
                                })
                                .filter(|b| !b.is_empty())
                                .collect();
                        }
                        other => {
                            return Err(format!(
                                "line {}: unknown [[tour]] key '{other}'",
                                line_no + 1
                            ));
                        }
                    }
                }
            }
        }
        flush_path(&mut cur_path, &mut bank.paths)?;
        flush_tour(&mut cur_tour, &mut bank.tours)?;
        Ok(bank)
    }

    /// Write a commented starter `voice_macros.toml` template if the file does not yet exist.
    pub fn write_starter_template(path: &Path) -> Result<bool, String> {
        if path.exists() {
            return Ok(false);
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
        std::fs::write(path, STARTER_TEMPLATE)
            .map_err(|e| format!("write {}: {e}", path.display()))?;
        Ok(true)
    }

    /// All custom trigger words for Command Deck display & optional Voice Lexical Boost.
    pub fn trigger_names(&self) -> Vec<String> {
        let mut out = Vec::new();
        for p in &self.paths {
            out.push(p.trigger.clone());
        }
        for t in &self.tours {
            out.push(t.trigger.clone());
        }
        for k in self.aliases.keys() {
            out.push(k.clone());
        }
        out
    }

    pub fn is_empty(&self) -> bool {
        self.aliases.is_empty() && self.paths.is_empty() && self.tours.is_empty()
    }

    /// Stable FNV-1a 64-bit fingerprint of all active trigger names so same-count macro reloads
    /// immediately invalidate the opt-in voice lexical boost memory.
    pub fn lexical_fingerprint(&self) -> u64 {
        let mut names = self.trigger_names();
        names.sort();
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for name in names {
            for b in name.as_bytes() {
                h ^= u64::from(*b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            h ^= 0xff;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    /// Match a 2-word or 1-word custom path, tour, or alias at `words[idx..]`.
    pub fn match_at(&self, words: &[String], idx: usize) -> Option<(CustomMatch, usize)> {
        if self.is_empty() || idx >= words.len() {
            return None;
        }
        if idx + 1 < words.len() {
            let pair = format!("{} {}", words[idx], words[idx + 1]);
            if let Some(m) = self.match_phrase(&pair) {
                return Some((m, 2));
            }
        }
        self.match_phrase(&words[idx]).map(|m| (m, 1))
    }

    fn match_phrase(&self, phrase: &str) -> Option<CustomMatch> {
        if let Some(pos) = self.paths.iter().position(|p| p.trigger == phrase) {
            return Some(CustomMatch::Path(pos));
        }
        if let Some(pos) = self.tours.iter().position(|t| t.trigger == phrase) {
            return Some(CustomMatch::Tour(pos));
        }
        self.aliases
            .get(phrase)
            .map(|target| CustomMatch::Alias(target.clone()))
    }

    /// Build opt-in `SessionLexicalMemory` seeded with rare domain voice command tokens
    /// + custom macro triggers. ONLY active while `VoiceMode != Off`.
    pub fn build_voice_lexical_memory(&self) -> ultra_engine::commit::SessionLexicalMemory {
        use ultra_engine::commit::{SessionLexicalConfig, SessionLexicalMemory};
        let cfg = SessionLexicalConfig {
            enabled: true,
            min_occurrences: 1,
            max_entries: 128,
            bias_bonus: 0.65,
            min_word_chars: 4,
            min_bpe_pieces: 1,
        };
        let mut mem = SessionLexicalMemory::new(cfg).expect("valid voice lexical config");
        const BUILTIN_LEXICON: &str = "isosyll overdrive viridis phosphor inferno icefire braille \
            xray spotlight heatmap confidence telemetry governor volcano daylight obsidian \
            teleprompter bookmark snapshot showcase autopilot slowmo hangover";
        mem.observe_committed_segment(BUILTIN_LEXICON, None, true);
        let custom = self.trigger_names().join(" ");
        if !custom.is_empty() {
            mem.observe_committed_segment(&custom, None, true);
        }
        mem
    }
}

/// Resolution result from `VoiceMacroBank::match_at`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CustomMatch {
    Path(usize),
    Tour(usize),
    Alias(String),
}

/// Rerank live 12-beam candidates with opt-in `SessionLexicalMemory` ONLY when voice is armed.
/// Picks the highest `score + sum(word_bonus)` hypothesis so technical command words (`viridis`,
/// `phosphor`, `isosyll`, `overdrive`, etc.) recover cleanly from runner-up beam slots.
pub fn rerank_beam_for_voice(
    mem: &ultra_engine::commit::SessionLexicalMemory,
    candidates: &[(String, f32)],
    fallback: &str,
) -> String {
    if candidates.is_empty() {
        return fallback.to_owned();
    }
    let mut best_text = fallback;
    let mut best_score = f32::NEG_INFINITY;
    for (text, score) in candidates {
        if !score.is_finite() {
            continue;
        }
        let bonus: f32 = text
            .split_whitespace()
            .rev()
            .take(4)
            .map(|w| mem.word_bonus(w))
            .sum();
        let total = *score + bonus;
        if total > best_score {
            best_score = total;
            best_text = text.as_str();
        }
    }
    best_text.to_owned()
}

pub const STARTER_TEMPLATE: &str = r#"# Isosyll Voice Pilot — Custom Voice Paths, Tours & Aliases
# Press [R] or say "reload macros" (when Voice Pilot is armed via [V]) to hot-reload live!

[aliases]
"warp" = "overdrive"
"xray vision" = "cyber"
"quiet mode" = "focus"

[[path]]
trigger = "pitch"
label = "Investor Pitch Sequence"
steps = ["overdrive", "spotlight", "bookmark"]

[[path]]
trigger = "deep dive"
label = "Neural Deep Dive"
steps = ["cinema", "xray", "novelty", "slow mo"]

[[path]]
trigger = "kaleidoscope"
label = "Acoustic Kaleidoscope"
steps = ["volcano", "braille", "sweep", "cycle"]

[[tour]]
trigger = "keynote"
label = "Keynote Showcase Tour"
beat_ms = 3400
beats = ["overdrive + cockpit", "cyber + slow mo", "arctic + head two + zoom", "beam + plasma", "spotlight + ember"]
"#;

pub(super) fn normalize_phrase(raw: &str) -> String {
    let mut cleaned = String::with_capacity(raw.len());
    for c in raw.chars() {
        if c.is_ascii_alphanumeric() {
            cleaned.push(c.to_ascii_lowercase());
        } else {
            cleaned.push(' ');
        }
    }
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn strip_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let mut quote_char = '"';
    for (i, ch) in line.char_indices() {
        if in_quotes {
            if ch == quote_char {
                in_quotes = false;
            }
        } else if ch == '"' || ch == '\'' {
            in_quotes = true;
            quote_char = ch;
        } else if ch == '#' {
            return &line[..i];
        }
    }
    line
}

fn unquote(raw: &str) -> Result<String, String> {
    let t = raw.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        Ok(t[1..t.len() - 1].to_owned())
    } else {
        Ok(t.to_owned())
    }
}

fn parse_string_list(raw: &str, line_no: usize) -> Result<Vec<String>, String> {
    let t = raw.trim();
    let Some(inner) = t.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
        return Err(format!("line {line_no}: expected [...] array"));
    };
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut quote_char = '"';
    for ch in inner.chars() {
        if in_quotes {
            if ch == quote_char {
                in_quotes = false;
            } else {
                cur.push(ch);
            }
        } else if ch == '"' || ch == '\'' {
            in_quotes = true;
            quote_char = ch;
        } else if ch == ',' {
            let item = cur.trim().to_owned();
            if !item.is_empty() {
                out.push(item);
            }
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    if in_quotes {
        return Err(format!("line {line_no}: unterminated quote in array"));
    }
    let last = cur.trim().to_owned();
    if !last.is_empty() {
        out.push(last);
    }
    Ok(out)
}

#[cfg(test)]
#[path = "voice_macros_tests.rs"]
mod tests;
