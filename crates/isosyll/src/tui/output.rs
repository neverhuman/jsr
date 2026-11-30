//! Explicit output and diagnostic files; automatic metrics saving is independent.

use std::fs::{File, OpenOptions};
use std::io::Write;

pub(super) fn create(path: Option<&std::path::Path>) -> Result<Option<File>, String> {
    path.map(|p| {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(p)
            .map_err(|e| format!("{}: {e}; choose a new output path", p.display()))
    })
    .transpose()
}

pub(super) fn diagnostic(file: &mut Option<File>, value: serde_json::Value) -> Result<(), String> {
    if let Some(file) = file {
        writeln!(file, "{value}")
            .and_then(|()| file.flush())
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Preserve actionable startup failures even when terminal/model setup never completes.
pub(super) fn startup<T>(
    file: &mut Option<File>,
    monitor: &crate::monitor::Monitor,
    stage: &'static str,
    result: Result<T, String>,
) -> Result<T, String> {
    match result {
        Ok(value) => Ok(value),
        Err(reason) => {
            monitor.set_activity(crate::monitor::Activity {
                model_state: crate::monitor::ModelState::Failed,
                ..Default::default()
            });
            diagnostic(
                file,
                serde_json::json!({"kind":"startup_failure","stage":stage,
                "reason":reason,"build":ultra_engine::run_info::build_identity()}),
            )?;
            Err(reason)
        }
    }
}
