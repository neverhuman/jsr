//! Fault, stale-context and portable-data regression witnesses.
use super::*;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

fn temporary() -> (tempfile::TempDir, PathBuf) {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    (temp, root)
}
fn device() -> DeviceIdentity {
    DeviceIdentity {
        os: "test".into(),
        backend: "fixture".into(),
        device_id: Some("stable-fixture-id".into()),
        device_name: "Fixture".into(),
        sample_rate_hz: 48000,
        channels: 1,
        sample_format: "i16".into(),
        channel_policy: "mono".into(),
    }
}
fn speech() -> Vec<i16> {
    (0..40000)
        .map(|i| ((2.0 * std::f32::consts::PI * 300.0 * i as f32 / 16000.0).sin() * 9000.0) as i16)
        .collect()
}
fn session(root: &Path) -> TrainSession {
    TrainSession::open(
        ProfileStore::new(root),
        "fixture",
        device(),
        None,
        RateBucket::Normal,
        Some(4000),
        1,
    )
    .unwrap()
}
fn arm(session: &mut TrainSession) -> TrainingContext {
    session.mark_presented();
    session.mark_source_ready(100);
    session.capture_context(100).unwrap()
}
fn complete(session: &mut TrainSession, context: &TrainingContext, now: u64) {
    session
        .on_context_segment_complete(
            context,
            100,
            40100,
            0,
            false,
            false,
            &context.prompts[0].spoken_text,
            speech(),
            now,
        )
        .unwrap();
}

fn saved_ledger(root: &Path) -> ProfileLedger {
    let mut sess = session(root);
    let context = arm(&mut sess);
    complete(&mut sess, &context, 100);
    sess.flush_pending(5000).unwrap();
    let dir = ProfileStore::new(root)
        .profile_dir(&sess.profile().profile_id)
        .unwrap();
    drop(sess);
    ProfileLedger::open(dir).unwrap()
}

mod capture;
mod persistence;
mod portable;
