//! Durable profile pointers to immutable, independently verified model generations.
use super::*;
#[path = "model_binding_io.rs"]
mod publication;

/// Pointer durability is acknowledged independently from cleanup of its intent guard.
#[derive(Debug, Clone)]
pub struct ModelUpdateOutcome<T> {
    pub value: T,
    pub cleanup_uncertain: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelIntent {
    schema: String,
    profile_id: String,
    rate: RateBucket,
    receipt_file: String,
    receipt_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelRateEvidence {
    pub utterances: u64,
    pub baseline_wer: f64,
    pub candidate_wer: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelEvaluationProof {
    pub profile_id: String,
    pub chain_revision_id: String,
    pub model_manifest_sha256: String,
    pub baseline_manifest_sha256: String,
    pub snapshot_manifest_sha256: String,
    pub protocol_sha256: String,
    pub report_sha256: String,
    pub executable_sha256: String,
    pub evaluation_dir: PathBuf,
    pub snapshot_dir: PathBuf,
    pub baseline_dir: PathBuf,
    pub baseline_wer: f64,
    pub candidate_wer: f64,
    pub limited_clusters: bool,
    pub rates: BTreeMap<RateBucket, ModelRateEvidence>,
}

impl ModelEvaluationProof {
    pub fn validate(&self, profile: &ProfileRecord) -> Result<(), ProfileError> {
        let hashes = [
            &self.model_manifest_sha256,
            &self.baseline_manifest_sha256,
            &self.snapshot_manifest_sha256,
            &self.protocol_sha256,
            &self.report_sha256,
            &self.executable_sha256,
        ];
        if self.profile_id != profile.profile_id
            || self.chain_revision_id != profile.chain_revision_id
            || profile
                .device
                .device_id
                .as_deref()
                .is_none_or(|id| id.trim().is_empty())
            || hashes
                .iter()
                .any(|hash| hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()))
            || !self.baseline_wer.is_finite()
            || !self.candidate_wer.is_finite()
            || self.baseline_wer < 0.0
            || self.candidate_wer < 0.0
            || self.candidate_wer > self.baseline_wer
            || self.rates.values().any(|rate| {
                rate.utterances == 0
                    || !rate.baseline_wer.is_finite()
                    || !rate.candidate_wer.is_finite()
                    || rate.baseline_wer < 0.0
                    || rate.candidate_wer < 0.0
            })
            || [&self.evaluation_dir, &self.snapshot_dir, &self.baseline_dir]
                .iter()
                .any(|path| !path.is_absolute())
        {
            return Err(
                storage::invalid("invalid or worse-than-baseline microphone model proof").into(),
            );
        }
        Ok(())
    }

    pub fn validate_rate(&self, rate: RateBucket) -> Result<(), ProfileError> {
        let required = if rate == RateBucket::All {
            vec![RateBucket::Normal, RateBucket::Fast, RateBucket::Turbo]
        } else {
            vec![rate]
        };
        for bucket in required {
            let evidence = self.rates.get(&bucket).ok_or_else(|| {
                storage::invalid(format!(
                    "no eligible held-out DEV support for {}; collect DEV clips before auto-use",
                    bucket.as_str()
                ))
            })?;
            if evidence.utterances == 0
                || !evidence.baseline_wer.is_finite()
                || !evidence.candidate_wer.is_finite()
                || evidence.baseline_wer < 0.0
                || evidence.candidate_wer < 0.0
                || evidence.candidate_wer > evidence.baseline_wer
            {
                return Err(storage::invalid(format!(
                    "candidate lacks finite no-worse Intended-prompt DEV WER for {}",
                    bucket.as_str()
                ))
                .into());
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelBinding {
    pub version: u32,
    pub proof: ModelEvaluationProof,
    pub receipt_file: String,
    pub receipt_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Candidate {
    generation: String,
    model_dir: PathBuf,
    updated_at_ms: u64,
    proof: ModelEvaluationProof,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    schema: String,
    profile_id: String,
    rate: RateBucket,
    previous: Option<ActiveModelSlot>,
    next: Option<Candidate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pending_update: Option<ModelIntent>,
}

impl ProfileStore {
    /// The caller has verified the evaluation and complete candidate inventory.
    /// Receipt publication precedes the atomic pointer update; failed updates retain both.
    pub fn activate_model(
        &self,
        profile_id: &str,
        rate: RateBucket,
        model_dir: PathBuf,
        proof: ModelEvaluationProof,
    ) -> Result<ModelUpdateOutcome<ActiveModelSlot>, ProfileError> {
        let dir = self.profile_dir(profile_id)?;
        self.load_profile(profile_id)?; // A typo must never create a new profile.
        let _lease = storage::WriterLease::acquire(&dir)?;
        let mut profile = self.load_profile(profile_id)?;
        self.ensure_model_update_certain(profile_id)?;
        proof.validate(&profile)?;
        proof.validate_rate(rate)?;
        if !model_dir.is_absolute() {
            return Err(storage::invalid("model generation requires an absolute path").into());
        }
        let generation = format!("sha256_{}", proof.model_manifest_sha256);
        let updated_at_ms = storage::unix_ms()?;
        let next = Candidate {
            generation: generation.clone(),
            model_dir: model_dir.clone(),
            updated_at_ms,
            proof: proof.clone(),
        };
        let receipt = Receipt {
            schema: "isosyll.personal-model-activation/v1".into(),
            profile_id: profile_id.into(),
            rate,
            previous: profile.active_models.get(&rate).cloned(),
            next: Some(next),
            pending_update: None,
        };
        let (receipt_file, receipt_sha256) = Self::model_receipt(&dir, &receipt)?;
        let intent = ModelIntent {
            schema: "isosyll.personal-model-intent/v1".into(),
            profile_id: profile_id.into(),
            rate,
            receipt_file: receipt_file.clone(),
            receipt_sha256: receipt_sha256.clone(),
        };
        publication::begin(&dir, &intent, false)?;
        let slot = ActiveModelSlot {
            generation,
            model_dir,
            dev_wer: Some(proof.candidate_wer),
            updated_at_ms,
            binding: Some(ModelBinding {
                version: 1,
                proof,
                receipt_file,
                receipt_sha256,
            }),
        };
        profile.active_models.insert(rate, slot.clone());
        let cleanup_uncertain = publication::publish(&dir, &profile, &intent)?;
        Ok(ModelUpdateOutcome {
            value: slot,
            cleanup_uncertain,
        })
    }

    /// Remove only the pointer; prior pointer and every generation remain in retained receipts.
    pub fn deactivate_model(
        &self,
        profile_id: &str,
        rate: RateBucket,
    ) -> Result<ModelUpdateOutcome<bool>, ProfileError> {
        let dir = self.profile_dir(profile_id)?;
        self.load_profile(profile_id)?;
        let _lease = storage::WriterLease::acquire(&dir)?;
        let mut profile = self.load_profile(profile_id)?;
        let pending_update = publication::pending(&dir)?;
        if pending_update
            .as_ref()
            .is_some_and(|intent| intent.profile_id != profile_id || intent.rate != rate)
        {
            return Err(storage::invalid("pending model update has a different profile/rate; deactivate that exact rate to recover").into());
        }
        let previous = profile.active_models.remove(&rate);
        let changed = previous.is_some();
        if !changed && pending_update.is_none() {
            return Ok(ModelUpdateOutcome {
                value: false,
                cleanup_uncertain: false,
            });
        }
        let receipt = Receipt {
            schema: "isosyll.personal-model-activation/v1".into(),
            profile_id: profile_id.into(),
            rate,
            previous,
            next: None,
            pending_update: pending_update.clone(),
        };
        let (receipt_file, receipt_sha256) = Self::model_receipt(&dir, &receipt)?;
        let intent = ModelIntent {
            schema: "isosyll.personal-model-intent/v1".into(),
            profile_id: profile_id.into(),
            rate,
            receipt_file,
            receipt_sha256,
        };
        publication::begin(&dir, &intent, pending_update.is_some())?;
        let cleanup_uncertain = publication::publish(&dir, &profile, &intent)?;
        Ok(ModelUpdateOutcome {
            value: changed,
            cleanup_uncertain,
        })
    }

    /// A pending/uncertain publication forbids all automatic slot fallback until explicit recovery.
    pub fn ensure_model_update_certain(&self, profile_id: &str) -> Result<(), ProfileError> {
        let dir = self.profile_dir(profile_id)?;
        let path = storage::confined_path(&dir, Path::new(publication::INTENT_FILE))?;
        if path.try_exists()? {
            return Err(storage::invalid("pending or uncertain model publication; explicitly model-deactivate the pending profile/rate to recover").into());
        }
        Ok(())
    }

    fn model_receipt(dir: &Path, receipt: &Receipt) -> Result<(String, String), ProfileError> {
        let receipts = storage::confined_path(dir, Path::new("model-activations"))?;
        storage::private_dir(&receipts)?;
        let name = format!("{}.json", storage::random_id("activation_")?);
        let file = format!("model-activations/{name}");
        let bytes = serde_json::to_vec_pretty(receipt)?;
        storage::atomic_write_new(&storage::confined_path(dir, Path::new(&file))?, &bytes)?;
        Ok((file, sha256_hex(&bytes)))
    }

    /// Verify the append-only receipt matches the current pointer, without taking a writer lease.
    pub fn verify_model_binding(
        &self,
        profile: &ProfileRecord,
        rate: RateBucket,
        slot: &ActiveModelSlot,
    ) -> Result<(), ProfileError> {
        self.ensure_model_update_certain(&profile.profile_id)?;
        let binding = slot
            .binding
            .as_ref()
            .ok_or_else(|| storage::invalid("legacy model slot has no verified binding"))?;
        binding.proof.validate(profile)?;
        binding.proof.validate_rate(rate)?;
        if binding.version != 1 || !binding.receipt_file.starts_with("model-activations/") {
            return Err(storage::invalid("unsupported model binding or receipt path").into());
        }
        let path = storage::confined_path(
            &self.profile_dir(&profile.profile_id)?,
            Path::new(&binding.receipt_file),
        )?;
        let bytes = fs::read(path)?;
        if sha256_hex(&bytes) != binding.receipt_sha256 {
            return Err(storage::invalid("model activation receipt hash changed").into());
        }
        let receipt: Receipt = serde_json::from_slice(&bytes)?;
        let expected = Candidate {
            generation: slot.generation.clone(),
            model_dir: slot.model_dir.clone(),
            updated_at_ms: slot.updated_at_ms,
            proof: binding.proof.clone(),
        };
        if receipt.schema != "isosyll.personal-model-activation/v1"
            || receipt.profile_id != profile.profile_id
            || receipt.rate != rate
            || receipt.next.as_ref() != Some(&expected)
            || slot.dev_wer != Some(binding.proof.candidate_wer)
        {
            return Err(storage::invalid(
                "model activation receipt does not match profile pointer",
            )
            .into());
        }
        Ok(())
    }
}

impl ProfileRecord {
    /// Only versioned bindings participate in automatic rate lookup.
    pub fn bound_model_for_rate(&self, rate: RateBucket) -> Option<(RateBucket, &ActiveModelSlot)> {
        [rate, RateBucket::All].into_iter().find_map(|bucket| {
            self.active_models
                .get(&bucket)
                .filter(|slot| slot.binding.is_some())
                .map(|slot| (bucket, slot))
        })
    }
}

#[cfg(test)]
#[path = "model_binding_tests.rs"]
mod tests;
