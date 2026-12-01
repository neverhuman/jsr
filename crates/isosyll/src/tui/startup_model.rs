//! Select a microphone-bound generation before either acoustic engine loads.

use crate::args::{AutoOff, TuiArgs};
use crate::audio::{probe, AudioFormat};
use crate::model::ModelDir;
use crate::personal::models::{self, Selection};
use std::path::PathBuf;
use ultra_personal::{DeviceIdentity, ProfileStore};

pub(super) struct Choice {
    pub path: Option<PathBuf>,
    pub expected_input: Option<AudioFormat>,
    pub selected: Option<Selection>,
}

pub(super) fn choose(args: &TuiArgs) -> Result<Choice, String> {
    choose_with(args, probe::input, |device| {
        let store = ProfileStore::new(
            args.personal_dir
                .clone()
                .unwrap_or_else(ProfileStore::default_root),
        );
        models::select(&store, args.profile.as_deref(), device, args.rate)
    })
}

fn choose_with(
    args: &TuiArgs,
    probe: impl FnOnce(Option<&str>) -> Result<Option<AudioFormat>, String>,
    select: impl FnOnce(&DeviceIdentity) -> Result<Option<Selection>, String>,
) -> Result<Choice, String> {
    if args.file.is_some() || args.model.is_some() || args.personal_model == AutoOff::Off {
        return Ok(Choice {
            path: args.model.clone().or_else(|| args.baseline_model.clone()),
            expected_input: None,
            selected: None,
        });
    }
    let expected_input = probe(args.device.as_deref())?;
    let selected = expected_input
        .as_ref()
        .map(|format| select(&format.device_identity()))
        .transpose()?
        .flatten();
    if let (Some(format), Some(selected)) = (&expected_input, &selected) {
        if selected.device != format.device_identity() {
            return Err(
                "selected personal model does not match the probed microphone capture chain".into(),
            );
        }
    }
    let path = selected
        .as_ref()
        .map(|selection| selection.model_dir.clone())
        .or_else(|| args.baseline_model.clone());
    Ok(Choice {
        path,
        expected_input,
        selected,
    })
}

impl Choice {
    /// Run before and after loading both resident engines. Changed assets are an
    /// error, never an excuse to silently select a different model mid-startup.
    pub(super) fn verify(&self, dir: &ModelDir) -> Result<(), String> {
        if let Some(selected) = &self.selected {
            let identity = crate::personal_eval::inputs::model(&dir.root)?;
            if dir.root != selected.model_dir
                || identity.root != selected.model_dir
                || identity.manifest_sha256 != selected.manifest_sha256
            {
                return Err("personal model generation changed during startup".into());
            }
        }
        Ok(())
    }

    pub(super) fn status(&self, dir: &ModelDir, args: &TuiArgs) -> String {
        match &self.selected {
            Some(selected) => format!(
                "Personal · {} · {}",
                selected.profile_id,
                dir.root.display()
            ),
            None if args.model.is_some() => format!("Pinned · {}", dir.root.display()),
            None => format!("Baseline · {}", dir.root.display()),
        }
    }
}

#[cfg(test)]
#[path = "startup_model_tests.rs"]
mod tests;
