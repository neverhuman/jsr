//! Pure-read durable path admission for model bindings.
use super::*;

pub(super) fn durable(path: &Path) -> Result<PathBuf, String> {
    let raw = path.to_string_lossy();
    if raw.contains("://")
        || !path.is_absolute()
        || path
            .components()
            .any(|part| matches!(part, std::path::Component::ParentDir))
    {
        return Err(
            "Model bindings require absolute local durable paths; cloud destinations are forbidden"
                .into(),
        );
    }
    if path.components().any(|part| {
        matches!(
            part.as_os_str().to_str(),
            Some(".agent" | ".git" | "target")
        )
    }) || [
        "/tmp",
        "/private/tmp",
        "/var/tmp",
        "/private/var/tmp",
        "/dev/shm",
        "/var/folders",
        "/private/var/folders",
    ]
    .iter()
    .any(|root| path.starts_with(root))
        || path.starts_with(std::env::temp_dir())
        || path.ancestors().any(|parent| parent.join(".git").exists())
    {
        return Err("Model bindings refuse source checkouts and temporary/artifact roots".into());
    }
    ultra_personal::storage::confined_path(path, Path::new("binding-path-check"))
        .map_err(|e| e.to_string())?;
    Ok(path.to_path_buf())
}
