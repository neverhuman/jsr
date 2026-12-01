//! Mindless, private Hugging Face token discovery, masked TTY prompt, and `0600` persistence
//! alongside Isosyll's local model store (`~/.local/share/isosyll/hf_token`).
//! Tokens are never logged, printed, or passed on command-line arguments.
#![forbid(unsafe_code)]

use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::TeacherError;

/// Non-secret Hugging Face authentication & local models directory status snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfAuthStatus {
    pub configured: bool,
    pub source: String,
    pub token_path: String,
    pub models_dir: String,
}

/// Default private token path right beside `~/.local/share/isosyll/model` & `teacher-models`.
pub fn default_hf_token_path() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("isosyll").join("hf_token");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed)
                .join(".local")
                .join("share")
                .join("isosyll")
                .join("hf_token");
        }
    }
    PathBuf::from(".isosyll-hf-token")
}

/// Locate a Hugging Face token and its human-readable source label without logging the secret.
pub fn resolve_hf_token_with_source(token_file: Option<&Path>) -> Option<(String, String)> {
    if let Some(p) = token_file {
        if let Some(tok) = read_token_file(p) {
            return Some((tok, format!("file ({})", p.display())));
        }
    }
    for var in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(val) = std::env::var(var) {
            if let Ok(tok) = validate_hf_token(&val) {
                return Some((tok, format!("env ({var})")));
            }
        }
    }
    let isosyll_tok = default_hf_token_path();
    if let Some(tok) = read_token_file(&isosyll_tok) {
        return Some((tok, format!("saved ({})", isosyll_tok.display())));
    }
    if let Ok(home) = std::env::var("HOME") {
        let hf_cli_tok = PathBuf::from(home)
            .join(".cache")
            .join("huggingface")
            .join("token");
        if let Some(tok) = read_token_file(&hf_cli_tok) {
            return Some((tok, format!("hf-cache ({})", hf_cli_tok.display())));
        }
    }
    None
}

/// Convenience wrapper returning only the token string when configured.
pub fn resolve_hf_token(token_file: Option<&Path>) -> Option<String> {
    resolve_hf_token_with_source(token_file).map(|(tok, _)| tok)
}

/// Inspect non-secret auth status + resolved models directory for CLI and TUI display.
pub fn hf_auth_status(token_file: Option<&Path>, models_dir: &Path) -> HfAuthStatus {
    let token_path = default_hf_token_path().display().to_string();
    let models_dir = models_dir.display().to_string();
    match resolve_hf_token_with_source(token_file) {
        Some((_, source)) => HfAuthStatus {
            configured: true,
            source,
            token_path,
            models_dir,
        },
        None => HfAuthStatus {
            configured: false,
            source: "not set".to_owned(),
            token_path,
            models_dir,
        },
    }
}

/// Validate a Hugging Face token string before saving or passing via `curl -K -` stdin.
pub fn validate_hf_token(raw: &str) -> Result<String, TeacherError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(TeacherError::Config("HF token cannot be empty".into()));
    }
    if trimmed.len() > 512 {
        return Err(TeacherError::Config(
            "HF token exceeds maximum length (512 chars)".into(),
        ));
    }
    if trimmed
        .chars()
        .any(|c| c.is_control() || c.is_whitespace() || matches!(c, '"' | '\\'))
    {
        return Err(TeacherError::Config(
            "HF token contains invalid whitespace, quotes, or control characters".into(),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Persist an HF token atomically with strict `0600` owner-only permissions on Unix.
pub fn save_hf_token_to(path: &Path, raw: &str) -> Result<PathBuf, TeacherError> {
    let token = validate_hf_token(raw)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
        }
    }
    let tmp = path.with_extension("tmp");
    let mut opts = OpenOptions::new();
    opts.create(true).write(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    {
        let mut f = opts.open(&tmp)?;
        f.write_all(token.as_bytes())?;
        f.write_all(b"\n")?;
        f.sync_all()?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600))?;
    }
    fs::rename(&tmp, path)?;
    Ok(path.to_path_buf())
}

/// Persist an HF token to the canonical Isosyll path (`~/.local/share/isosyll/hf_token`).
pub fn save_hf_token(raw: &str) -> Result<PathBuf, TeacherError> {
    save_hf_token_to(&default_hf_token_path(), raw)
}

/// Remove the saved Isosyll HF token file if present.
pub fn clear_hf_token_at(path: &Path) -> Result<bool, TeacherError> {
    if path.exists() {
        fs::remove_file(path)?;
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Read an HF token from stdin (used by TUI `[D]` -> `[h]` so the secret never enters argv).
pub fn read_token_from_stdin() -> Result<String, TeacherError> {
    let mut raw = String::new();
    io::stdin().read_to_string(&mut raw)?;
    validate_hf_token(&raw)
}

/// Resolve an HF token, or prompt once interactively on a TTY (masked) and save (`0600`).
pub fn ensure_or_prompt_hf_token(
    token_file: Option<&Path>,
    allow_prompt: bool,
) -> Result<Option<String>, TeacherError> {
    if let Some((tok, _)) = resolve_hf_token_with_source(token_file) {
        return Ok(Some(tok));
    }
    if !allow_prompt || !io::stdin().is_terminal() || !io::stderr().is_terminal() {
        return Ok(None);
    }
    prompt_and_save_hf_token()
}

/// Prompt interactively on a TTY with hidden echo and save (`0600`) if the user enters a token.
pub fn prompt_and_save_hf_token() -> Result<Option<String>, TeacherError> {
    let dst = default_hf_token_path();
    let mut stderr = io::stderr();
    writeln!(
        stderr,
        "[ultra-teacher] No Hugging Face token found (optional for public models; recommended for faster downloads & gated repos)."
    )?;
    write!(
        stderr,
        "Paste HF token (saved 0600 to {}), or press Enter to continue anonymously: ",
        dst.display()
    )?;
    stderr.flush()?;

    let line = read_line_hidden()?;
    writeln!(stderr)?;
    let trimmed = line.trim();
    if trimmed.is_empty() {
        writeln!(
            stderr,
            "[ultra-teacher] Continuing anonymously (run `ultra-teacher auth` anytime to save a token)."
        )?;
        return Ok(None);
    }
    let valid = validate_hf_token(trimmed)?;
    save_hf_token_to(&dst, &valid)?;
    writeln!(
        stderr,
        "[ultra-teacher] Saved Hugging Face token privately (0600) to {}.",
        dst.display()
    )?;
    Ok(Some(valid))
}

fn read_token_file(path: &Path) -> Option<String> {
    let raw = fs::read_to_string(path).ok()?;
    validate_hf_token(&raw).ok()
}

struct EchoGuard {
    active: bool,
}

impl Drop for EchoGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = Command::new("stty").arg("echo").status();
        }
    }
}

fn read_line_hidden() -> Result<String, TeacherError> {
    #[cfg(unix)]
    let _guard = EchoGuard {
        active: Command::new("stty")
            .arg("-echo")
            .status()
            .is_ok_and(|s| s.success()),
    };
    let mut line = String::new();
    io::stdin().lock().read_line(&mut line)?;
    Ok(line)
}

#[cfg(test)]
#[path = "hf_auth_tests.rs"]
mod tests;
