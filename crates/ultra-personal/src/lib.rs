//! Personal rapid-read ASR self-training core for Isosyll / JSR.
//!
//! Provides microphone-locked profile isolation (`profile`), objective speaking-rate telemetry
//! and `normal` / `fast` / `turbo` / `all` rate bucketing (`rate`), pinned `ultra-en-wer-norm/v1`
//! text normalization & Levenshtein alignment (`text`), 4-tier active prompt scheduling (`bank`),
//! 3-zone forgiving fuzzy acceptance with default-save Undo Grace Queue (`matcher`), event-sourced
//! WAV + hash-chained JSONL ledger (`ledger`), and the high-level `TrainSession` (`session`).
#![forbid(unsafe_code)]

pub mod bank;
pub mod bank_gen;
pub mod catalog;
pub use catalog::{load_verified_pcm, read_profile_catalog, CatalogClip, ProfileCatalog};
pub mod inventory;
pub mod ledger;
pub mod live_inbox;
pub mod matcher;
pub mod profile;
pub mod rate;
pub mod session;
pub mod snapshot;
pub mod storage;
pub mod teacher_cache;
pub use snapshot::{
    import_portable_snapshot, verify_portable_snapshot, SnapshotFile, SnapshotManifest,
};
pub mod text;

pub use bank::{
    assign_split, builtin_starter_prompts, extract_personal_prompts, import_text_file,
    load_personal_bank_jsonl_verified, valid_prompt_split, DataSplit, PromptItem, PromptScheduler,
    PromptTier, SamplingKind,
};
pub use bank_gen::{PromptCategory, PromptGenerator};
pub use ledger::{
    CaptureRecord, LedgerEntry, LedgerError, LedgerPayload, MaterializedDataset, ProfileLedger,
    SnapshotSummary,
};
pub use live_inbox::{
    clip_quality_score, evaluate_agreement, representative_teacher_score, AgreementConfig,
    AgreementOutcome, DecidedBy, LiveClipCapture, LiveClipDecision, LiveClipState, LiveClipSummary,
    LiveInboxCounts, LiveInboxEvent, LiveInboxRow, LiveInboxStore, LiveTeacherScore,
    LiveWorkerStatus, LIVE_INBOX_SCHEMA, LIVE_SCORE_SCHEMA,
};
pub use matcher::{
    acceptance_score, clipping_fraction, evaluate_attempt, MatchDecision, MatcherConfig,
    PendingSave, PendingSaveQueue, StablePrefixTracker, AUTO_ACCEPT_MIN_SCORE,
    MIN_CAPTURE_VOICED_SEC,
};
pub use profile::{
    AcousticSignature, ActiveModelSlot, DeviceIdentity, ModelBinding, ModelEvaluationProof,
    ModelRateEvidence, ModelUpdateOutcome, ProfileError, ProfileMatchState, ProfileRecord,
    ProfileStore,
};
pub use rate::{
    estimate_voiced_duration_sec, measure_rate, RateBucket, RateMetrics, RatePolicy,
    ENCODER_FRAME_HZ, SAMPLE_RATE_HZ,
};
pub use session::{RecentSavedItem, TrainNotice, TrainSession, TrainingContext, TrainingPhase};
pub use teacher_cache::{
    classify_single, RecordingReviewRow, SanityVerdict, TeacherCheckCache, TeacherCheckKey,
    TeacherCheckRecord, TeacherWordScore, TeacherWorkerStatus, TEACHER_CHECK_SCHEMA,
};
pub use text::{
    align_words, char_edit_distance, char_similarity, estimate_bpe500_tokens, estimate_syllables,
    estimate_word_syllables, normalise_text, normalise_words, sha256_hex, WordAlignment, WordEdits,
    WordMatchState,
};

#[cfg(test)]
mod safety_tests;
