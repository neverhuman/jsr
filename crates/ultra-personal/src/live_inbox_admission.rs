//! Supervised inbox admission retains ledger split, tombstone and decoded-PCM authority.
use super::resolve_clip_wav;
use crate::bank::{DataSplit, PromptItem, PromptTier};
use crate::ledger::{CaptureRecord, ProfileLedger};
use crate::live_inbox::LiveClipCapture;
use crate::matcher::PendingSave;
use crate::rate::{measure_rate, RateBucket};
use crate::text::{
    align_words, char_similarity, normalise_text, normalise_words, sha256_hex, word_six_grams,
};
use std::collections::BTreeSet;
use std::path::Path;

pub(crate) fn collect_held_out_six_grams(
    ledger: &ProfileLedger,
) -> Result<BTreeSet<String>, String> {
    let history = ledger.capture_history().map_err(|e| e.to_string())?;
    let mut grams = BTreeSet::new();
    for rec in &history {
        if matches!(rec.split, DataSplit::Dev | DataSplit::Seal) {
            grams.extend(word_six_grams(&rec.spoken_text));
            grams.insert(format!("exact:{}", normalise_text(&rec.spoken_text)));
        }
    }
    Ok(grams)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn commit_clip_to_ledger(
    profile_dir: &Path,
    ledger: &mut ProfileLedger,
    cap: &LiveClipCapture,
    prev_admitted_utt_id: Option<&str>,
    admitted_text: &str,
    source: &str,
    high_value_error: bool,
    held_out_grams: &BTreeSet<String>,
    session_id: &str,
    profile_id: &str,
    chain_revision_id: &str,
    now_ms: u64,
) -> Result<Option<CaptureRecord>, String> {
    let grams = word_six_grams(admitted_text);
    if grams.iter().any(|g| held_out_grams.contains(g))
        || held_out_grams.contains(&format!("exact:{}", normalise_text(admitted_text)))
    {
        return Ok(None);
    }
    let pcm = verified_clip_pcm(profile_dir, cap, prev_admitted_utt_id)?;
    let prompt = train_prompt(&cap.clip_id, source, admitted_text)?;
    if prev_admitted_utt_id.is_none() {
        if let Some(committed) = ledger
            .materialize()
            .map_err(|error| error.to_string())?
            .captures
            .into_iter()
            .find(|record| {
                record.family_id == prompt.family_id
                    && record.audio_sha256 == cap.audio_sha256
                    && normalise_text(&record.spoken_text) == normalise_text(admitted_text)
                    && record.profile_id == profile_id
                    && record.chain_revision_id == chain_revision_id
            })
        {
            return Ok(Some(committed)); // Recover a ledger commit whose inbox decision acknowledgment failed.
        }
    }
    let history = ledger.capture_history().map_err(|e| e.to_string())?;
    let attempt_id = if history
        .iter()
        .any(|row| row.session_id == session_id && row.attempt_id == cap.segment_id)
    {
        history
            .iter()
            .filter(|row| row.session_id == session_id)
            .map(|row| row.attempt_id)
            .max()
            .and_then(|value| value.checked_add(1))
            .ok_or("live admission attempt identity exhausted")?
    } else {
        cap.segment_id
    };
    if let Some(old_utt_id) = prev_admitted_utt_id {
        let prompt_id = stored_prompt_id(ledger, old_utt_id)?;
        ledger
            .append_undo(old_utt_id, &prompt_id, "live_snippet_reedit", now_ms)
            .map_err(|e| e.to_string())?;
    }
    let rate = measure_rate(admitted_text, &pcm);
    let ref_w = normalise_words(admitted_text);
    let hyp_w = normalise_words(&cap.fast_text);
    let word_sim = align_words(&ref_w, &hyp_w).edits.similarity();
    let char_sim = char_similarity(admitted_text, &cap.fast_text);
    let pending = PendingSave {
        attempt_id,
        prompt,
        live_hyp: cap.fast_text.clone(),
        final_hyp: Some(cap.fast_text.clone()),
        pcm_16k: pcm,
        word_sim,
        char_sim,
        rate,
        target_rate: RateBucket::All,
        high_value_error,
        acoustic_drift: false,
        note: source.to_owned(),
        captured_at_ms: cap.captured_at_ms,
        commit_deadline_ms: now_ms,
    };
    let rec = ledger
        .commit_pending(&pending, session_id, profile_id, chain_revision_id, now_ms)
        .map_err(|e| e.to_string())?;
    Ok(Some(rec))
}

pub(crate) fn stored_prompt_id(ledger: &ProfileLedger, utt_id: &str) -> Result<String, String> {
    ledger
        .capture_history()
        .map_err(|e| e.to_string())?
        .into_iter()
        .find(|row| row.utt_id == utt_id)
        .map(|row| row.prompt_id)
        .ok_or_else(|| "live admission tombstone target is missing".into())
}

fn train_prompt(clip_id: &str, source: &str, text: &str) -> Result<PromptItem, String> {
    for nonce in 0..1024 {
        let family = if nonce == 0 {
            format!("live_{clip_id}")
        } else {
            format!("live_{clip_id}_train_{nonce}")
        };
        let prompt = PromptItem::new(
            PromptTier::PersonalDomain,
            source,
            text,
            text,
            Some(&family),
        );
        if prompt.split == DataSplit::Train {
            return Ok(prompt);
        }
    }
    Err("cannot allocate deterministic training-only live prompt family".into())
}

pub(crate) fn verified_clip_pcm(
    profile_dir: &Path,
    cap: &LiveClipCapture,
    admitted_utt_id: Option<&str>,
) -> Result<Vec<i16>, String> {
    if !crate::storage::safe_name(&cap.clip_id)
        || cap.audio_relpath != format!("live_audio/{}.wav", cap.clip_id)
        || admitted_utt_id.is_some_and(|id| !crate::storage::safe_name(id))
    {
        return Err("invalid live clip identity or audio path".into());
    }
    let path = resolve_clip_wav(profile_dir, &cap.audio_relpath, admitted_utt_id)
        .ok_or("live clip WAV is missing")?;
    let relative = path
        .strip_prefix(profile_dir)
        .map_err(|_| "live clip path escapes its profile")?;
    let path = crate::storage::confined_path(profile_dir, relative).map_err(|e| e.to_string())?;
    let wav = std::fs::read(path).map_err(|e| e.to_string())?;
    let bytes = crate::ledger::strict_wav_pcm(&wav).map_err(|e| e.to_string())?;
    if sha256_hex(&bytes) != cap.audio_sha256 {
        return Err("live clip decoded PCM hash mismatch".into());
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|bytes| i16::from_le_bytes([bytes[0], bytes[1]]))
        .collect())
}
