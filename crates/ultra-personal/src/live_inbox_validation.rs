//! Fail-closed schema and path admission for incoming inbox/teacher JSONL.
use super::*;
use crate::live_inbox::LIVE_SCORE_SCHEMA;

pub(crate) fn read_validated_inbox(path: &Path) -> io::Result<Vec<LiveInboxRow>> {
    let rows: Vec<LiveInboxRow> = read_jsonl(path)?;
    let mut seen = std::collections::BTreeMap::new();
    for row in &rows {
        if row.schema != LIVE_INBOX_SCHEMA {
            return Err(invalid("unsupported live inbox schema"));
        }
        match &row.event {
            LiveInboxEvent::Captured(cap)
                if !crate::storage::safe_name(&cap.clip_id)
                    || seen
                        .insert(cap.clip_id.clone(), cap.audio_sha256.clone())
                        .is_some()
                    || cap.audio_relpath != format!("live_audio/{}.wav", cap.clip_id)
                    || !hash(&cap.audio_sha256) =>
            {
                return Err(invalid(
                    "invalid or duplicate live capture identity/path/hash",
                ));
            }
            LiveInboxEvent::Decision {
                clip_id,
                audio_sha256,
                admitted_utt_id,
                ..
            } if seen.get(clip_id) != Some(audio_sha256)
                || !hash(audio_sha256)
                || admitted_utt_id
                    .as_deref()
                    .is_some_and(|id| !crate::storage::safe_name(id)) =>
            {
                return Err(invalid("invalid live decision identity/hash"));
            }
            LiveInboxEvent::Reopened { clip_id, .. } if !seen.contains_key(clip_id) => {
                return Err(invalid("live reopen refers to an unknown clip"));
            }
            _ => {}
        }
    }
    Ok(rows)
}

pub(crate) fn read_validated_scores(path: &Path) -> io::Result<Vec<LiveTeacherScore>> {
    let rows: Vec<LiveTeacherScore> = read_jsonl(path)?;
    for row in &rows {
        if row.schema != LIVE_SCORE_SCHEMA {
            return Err(invalid("unsupported live score schema"));
        }
        if !crate::storage::safe_name(&row.clip_id)
            || !hash(&row.audio_sha256)
            || row.model_id.trim().is_empty()
            || row.model_rev.trim().is_empty()
            || row.precision.trim().is_empty()
            || !row.teacher_mean_prob.is_finite()
            || !row.teacher_min_prob.is_finite()
            || !row.word_sim.is_finite()
            || !row.wer_vs_fast.is_finite()
            || !row.compression_ratio.is_finite()
            || row.no_speech_prob.is_some_and(|prob| !prob.is_finite())
        {
            return Err(invalid(
                "invalid live teacher schema, identity or numeric evidence",
            ));
        }
    }
    Ok(rows)
}

fn hash(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}
