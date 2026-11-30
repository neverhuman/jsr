//! Release-mode workloads and transcript-only parity with the preserved portable baseline.

use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::Command;

use super::config::Config;
use super::process::{execute, Measurement};
use super::{err, hash_file, string, Result, MODES};

fn transcript(mode: &str, bytes: &[u8]) -> Result<Vec<u8>> {
    if mode == "stream" {
        return Ok(bytes.to_vec());
    }
    let value: Value = serde_json::from_slice(bytes).map_err(err)?;
    Ok(string(&value, "text")?.as_bytes().to_vec())
}

#[allow(clippy::too_many_arguments)] // One fully recorded child workload; no implicit global settings.
pub(super) fn workload(
    c: &Config,
    binary: &Path,
    mode: &str,
    audio: &Path,
    stem: &Path,
    expected: Option<&[u8]>,
    profile: Option<&Path>,
    realtime: bool,
) -> Result<(Measurement, Vec<u8>)> {
    let mut command = Command::new(binary);
    command.current_dir(&c.repo).env_remove("LLVM_PROFILE_FILE");
    if mode == "stream" {
        command
            .arg("stream")
            .arg(audio)
            .args(["--speed", if realtime { "1" } else { "0" }]);
    } else {
        command
            .arg("transcribe")
            .arg(audio)
            .args(["--mode", mode, "--json", "--threads", "1"]);
    }
    command.arg("--model").arg(&c.model);
    if let Some(profile) = profile {
        command.env("LLVM_PROFILE_FILE", profile.join("%m-%p.profraw"));
    }
    let measurement = execute(c, &mut command, stem, realtime)?;
    let output = fs::read(stem.with_extension("stdout")).map_err(err)?;
    let text = transcript(mode, &output)?;
    if expected.is_some_and(|expected| expected != text) {
        fs::write(
            stem.with_extension("DRIFT"),
            "Transcript drift: stop; preserve outputs and rerun command.\n",
        )
        .map_err(err)?;
        return Err(format!(
            "STOP transcript drift mode={mode}; {}",
            stem.display()
        ));
    }
    Ok((measurement, text))
}

pub(super) fn baseline(c: &Config) -> Result<BTreeMap<String, Vec<u8>>> {
    let sums = fs::read_to_string(c.baseline.join("SHA256SUMS")).map_err(err)?;
    let binary_hash = hash_file(&c.baseline.join("isosyll"))?;
    if !sums
        .lines()
        .any(|line| line.split_whitespace().next() == Some(&binary_hash))
    {
        return Err("preserved baseline executable hash differs from SHA256SUMS".into());
    }
    let mut result = BTreeMap::new();
    for mode in MODES {
        let path = c.baseline.join(if mode == "stream" {
            "stream.txt".into()
        } else {
            format!("{mode}.json")
        });
        result.insert(
            mode.into(),
            transcript(mode, &fs::read(path).map_err(err)?)?,
        );
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parity_excludes_measurement_fields_but_preserves_stream_bytes() {
        assert_eq!(
            transcript("live", br#"{"text":"A","wall_s":1}"#).expect("test fixture"),
            transcript("live", br#"{"text":"A","wall_s":2}"#).expect("test fixture")
        );
        assert_ne!(
            transcript("stream", b"A\n").expect("test fixture"),
            transcript("stream", b"A").expect("test fixture")
        );
        assert!(transcript("final", br#"{"wall_s":1}"#).is_err());
    }
}
