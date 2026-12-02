//! Legacy local snapshot rendering; portable interchange lives in snapshot.rs.
use super::*;

impl ProfileLedger {
    /// Export a sealed, leak-proof training snapshot under `snapshots/<snapshot_id>/`
    /// containing `meta.jsonl`, `train.tsv`, `dev_normal.tsv`, `dev_fast.tsv`, `dev_turbo.tsv`,
    /// `dev_all.tsv`, `seal.tsv`, and `summary.json` ready for `python/ultra/personal/`.
    pub fn export_snapshot(&self, snapshot_id: &str) -> Result<SnapshotSummary, LedgerError> {
        if !storage::safe_name(snapshot_id) {
            return Err(LedgerError::Integrity("invalid snapshot identifier".into()));
        }
        let mat = self.materialize()?;
        let snap_dir = storage::confined_path(
            &self.profile_dir,
            Path::new(&format!("snapshots/{snapshot_id}")),
        )?;
        fs::create_dir(&snap_dir)?;
        storage::private_dir(&snap_dir)?;

        let mut meta_lines = String::new();
        let mut train_tsv = String::new();
        let mut dev_all_tsv = String::new();
        let mut dev_normal_tsv = String::new();
        let mut dev_fast_tsv = String::new();
        let mut dev_turbo_tsv = String::new();
        let mut seal_tsv = String::new();

        let mut counts_by_split: BTreeMap<DataSplit, usize> = BTreeMap::new();
        let mut counts_by_rate: BTreeMap<RateBucket, usize> = BTreeMap::new();

        for rec in &mat.captures {
            // Exclude acoustic_drift captures from strict locked-mic training snapshots by default.
            if rec.acoustic_drift {
                continue;
            }
            let abs_wav = self.profile_dir.join(&rec.audio_relpath);
            let row = serde_json::json!({
                "utt_id": rec.utt_id,
                "session_id": rec.session_id,
                "profile_id": rec.profile_id,
                "prompt_id": rec.prompt_id,
                "family_id": rec.family_id,
                "split": rec.split,
                "audio_path": abs_wav,
                "audio_sha256": rec.audio_sha256,
                "text": rec.spoken_text,
                "display_text": rec.display_text,
                "live_hyp": rec.live_hyp,
                "final_hyp": rec.final_hyp,
                "high_value_error": rec.high_value_error,
                "label_weight": if rec.high_value_error { 1.75 } else { 1.0 },
                "target_rate": rec.target_rate,
                "measured_rate": rec.rate.measured_bucket,
                "wpm": rec.rate.wpm,
                "syllables_per_sec": rec.rate.syllables_per_sec,
                "bpe_tokens_per_sec": rec.rate.bpe_tokens_per_sec,
                "voiced_sec": rec.rate.voiced_sec,
                "total_sec": rec.rate.total_sec,
                "ctc_feasible_25hz": rec.rate.ctc_feasible_25hz,
            });
            meta_lines.push_str(&serde_json::to_string(&row)?);
            meta_lines.push('\n');

            let tsv_line = format!(
                "{}\t{}\t{}\t{}\n",
                rec.utt_id,
                abs_wav.display(),
                rec.spoken_text.replace(['\t', '\n'], " "),
                rec.rate.measured_bucket.as_str()
            );

            *counts_by_split.entry(rec.split).or_insert(0) += 1;
            *counts_by_rate.entry(rec.rate.measured_bucket).or_insert(0) += 1;

            match rec.split {
                DataSplit::Train => train_tsv.push_str(&tsv_line),
                DataSplit::Dev => {
                    dev_all_tsv.push_str(&tsv_line);
                    match rec.rate.measured_bucket {
                        RateBucket::Normal | RateBucket::All => dev_normal_tsv.push_str(&tsv_line),
                        RateBucket::Fast => dev_fast_tsv.push_str(&tsv_line),
                        RateBucket::Turbo => dev_turbo_tsv.push_str(&tsv_line),
                    }
                }
                DataSplit::Seal => seal_tsv.push_str(&tsv_line),
            }
        }

        storage::private_write_new(&snap_dir.join("meta.jsonl"), meta_lines.as_bytes())?;
        storage::private_write_new(&snap_dir.join("train.tsv"), train_tsv.as_bytes())?;
        storage::private_write_new(&snap_dir.join("dev_all.tsv"), dev_all_tsv.as_bytes())?;
        storage::private_write_new(&snap_dir.join("dev_normal.tsv"), dev_normal_tsv.as_bytes())?;
        storage::private_write_new(&snap_dir.join("dev_fast.tsv"), dev_fast_tsv.as_bytes())?;
        storage::private_write_new(&snap_dir.join("dev_turbo.tsv"), dev_turbo_tsv.as_bytes())?;
        storage::private_write_new(&snap_dir.join("seal.tsv"), seal_tsv.as_bytes())?;

        let summary = SnapshotSummary {
            snapshot_id: snapshot_id.to_owned(),
            snapshot_dir: snap_dir.clone(),
            total_captures: counts_by_split.values().sum(),
            total_voiced_sec: mat.total_voiced_sec,
            counts_by_split,
            counts_by_rate,
        };
        storage::private_write_new(
            &snap_dir.join("summary.json"),
            &serde_json::to_vec_pretty(&summary)?,
        )?;
        storage::sync_dir(&snap_dir)?;
        storage::sync_dir(snap_dir.parent().expect("snapshot parent"))?;
        Ok(summary)
    }
}
