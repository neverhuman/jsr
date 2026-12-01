use std::fs;

use super::*;
use crate::download::locate_downloaded_model_in_dirs;
use crate::registry::{lookup_model, search_models_dirs};

#[test]
fn validate_and_save_hf_token_enforces_hygiene_and_private_permissions() {
    assert!(validate_hf_token("").is_err());
    assert!(validate_hf_token("   \n\t ").is_err());
    assert!(validate_hf_token("hf_abc\"quoted").is_err());
    assert!(validate_hf_token("hf_abc\ndef").is_err());
    assert!(validate_hf_token("hf_abc def").is_err());
    assert_eq!(
        validate_hf_token("  hf_test_12345 \n").unwrap(),
        "hf_test_12345"
    );

    let tmp = tempfile::tempdir().unwrap();
    let dst = tmp.path().join("isosyll").join("hf_token");
    save_hf_token_to(&dst, "hf_saved_token_999").unwrap();
    assert!(dst.is_file());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&dst).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "token file must be owner-only 0600");
    }
    let (tok, src) = resolve_hf_token_with_source(Some(&dst)).unwrap();
    assert_eq!(tok, "hf_saved_token_999");
    assert!(src.contains("file"));

    assert!(clear_hf_token_at(&dst).unwrap());
    assert!(!dst.exists());
    assert!(!clear_hf_token_at(&dst).unwrap());
}

#[test]
fn search_models_dirs_respects_override_and_discovers_across_local_roots() {
    let tmp1 = tempfile::tempdir().unwrap();
    let tmp2 = tempfile::tempdir().unwrap();

    // Explicit override isolates search strictly to that directory.
    let explicit = tmp1.path().to_path_buf();
    assert_eq!(search_models_dirs(Some(&explicit)), vec![explicit.clone()]);

    // Place a downloaded model only in tmp2 and verify multi-root discovery finds it!
    let spec = lookup_model("musci-qwen3-asr").unwrap();
    let model_dir = tmp2
        .path()
        .join(format!("{}@abc123456789", spec.dir_prefix()));
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(model_dir.join("model_meta.json"), b"{}").unwrap();

    let found = locate_downloaded_model_in_dirs(
        spec,
        &[tmp1.path().to_path_buf(), tmp2.path().to_path_buf()],
    );
    assert_eq!(found, Some(model_dir));
}
