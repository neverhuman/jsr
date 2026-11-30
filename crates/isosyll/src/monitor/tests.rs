use super::accounting::Accounting;
use super::persistence::Persistence;
use super::*;

fn raw(cpu_ns: u64, energy_nj: Option<u64>) -> RawCounters {
    RawCounters {
        cpu_ns,
        energy_nj,
        rss_bytes: Some(42_000),
        threads: Some(3),
        logical_cpus: Some(8),
        source: "fixture".into(),
        ..RawCounters::default()
    }
}

fn sample(accounting: &mut Accounting, ns: u64, cpu: u64, energy: Option<u64>) -> ResourceSnapshot {
    accounting.sample(ns, 0, Some(raw(cpu, energy)), Activity::default())
}

#[test]
fn integer_energy_units_and_actual_irregular_intervals() {
    let mut accounting = Accounting::default();
    sample(&mut accounting, 0, 1_000_000_000, Some(4_000_000_000));
    let value = sample(
        &mut accounting,
        2_000_000_000,
        1_500_000_000,
        Some(7_000_000_000),
    );
    assert_eq!(value.watts, Some(1.5));
    assert_eq!(value.joules, Some(3.0));
    assert_eq!(value.cpu_percent, Some(25.0));
    assert_eq!(value.core_equivalents, Some(0.25));
    assert_eq!(value.interval_s, Some(2.0));
    assert_eq!(accounting.view.totals.cpu_s, 0.5);
}

#[test]
fn missing_reads_preserve_counter_baselines_and_display_covered_interval() {
    let mut accounting = Accounting::default();
    sample(&mut accounting, 0, 100, Some(1_000_000_000));
    let missing = accounting.sample(1_000_000_000, 0, None, Activity::default());
    assert_eq!(missing.age_s, 1.0);
    assert!(missing.gap && missing.watts.is_none() && missing.cpu_percent.is_none());
    let recovered = sample(
        &mut accounting,
        3_000_000_000,
        600_000_100,
        Some(4_000_000_000),
    );
    assert_eq!(recovered.interval_s, Some(3.0));
    assert_eq!(recovered.cpu_interval_s, Some(3.0));
    assert_eq!(recovered.watts, Some(1.0));
    assert_eq!(recovered.cpu_percent, Some(20.0));
    assert_eq!(recovered.joules, Some(3.0));
    assert_eq!(recovered.epoch, 0);
    assert_eq!(accounting.view.totals.gaps, 1);
}

#[test]
fn unsupported_and_unconfirmed_zero_energy_remain_unavailable() {
    let mut accounting = Accounting::default();
    sample(&mut accounting, 0, 0, Some(0));
    let zero = sample(&mut accounting, 1_000_000_000, 1, Some(0));
    assert!(!zero.energy_available);
    assert_eq!(zero.raw.expect("raw zero").energy_nj, Some(0));
    assert!(zero.watts.is_none() && zero.joules.is_none());
    let unsupported = sample(&mut accounting, 2_000_000_000, 2, None);
    assert!(unsupported.watts.is_none() && unsupported.joules.is_none());
    let confirmed = sample(&mut accounting, 3_000_000_000, 3, Some(2_000_000_000));
    assert_eq!(confirmed.interval_s, Some(2.0));
    assert_eq!(confirmed.watts, Some(1.0));
    assert_eq!(confirmed.joules, Some(2.0));
    let idle = sample(&mut accounting, 4_000_000_000, 4, Some(2_000_000_000));
    assert_eq!(idle.watts, Some(0.0));
    assert!(idle.energy_available);
}

#[test]
fn regressions_start_epoch_without_negative_rates_or_losing_prior_totals() {
    let mut accounting = Accounting::default();
    sample(&mut accounting, 0, 100, Some(100));
    sample(
        &mut accounting,
        1_000_000_000,
        1_000_000_100,
        Some(1_000_000_100),
    );
    let reset = sample(&mut accounting, 2_000_000_000, 10, Some(10));
    assert!(reset.gap && reset.watts.is_none() && reset.cpu_percent.is_none());
    assert_eq!(reset.epoch, 1);
    assert_eq!(reset.joules, Some(1.0));
    let later = sample(
        &mut accounting,
        3_000_000_000,
        1_000_000_010,
        Some(1_000_000_010),
    );
    assert_eq!(later.joules, Some(2.0));
    assert_eq!(later.watts, Some(1.0));
    assert_eq!(accounting.view.totals.cpu_s, 2.0);
}

#[test]
fn totals_and_peaks_survive_sample_eviction() {
    let mut accounting = Accounting::default();
    for n in 0..4_000_u64 {
        let mut counters = raw(n * 1_000_000_000, Some(n * 1_000_000_000 + 1));
        counters.rss_bytes = Some(if n == 0 { 9_000_000 } else { 42_000 });
        accounting.sample(n * 1_000_000_000, 0, Some(counters), Activity::default());
    }
    assert_eq!(accounting.view.samples.len(), HISTORY_LIMIT);
    assert_eq!(accounting.view.totals.samples, 4_000);
    assert_eq!(accounting.view.totals.joules, Some(3_999.0));
    assert_eq!(accounting.view.totals.cpu_s, 3_999.0);
    assert_eq!(accounting.view.totals.peak_rss_bytes, Some(9_000_000));
    assert_eq!(accounting.view.totals.peak_watts, Some(1.0));
}

#[test]
fn collector_continues_without_ui_and_notifications_are_coalesced() {
    use std::sync::atomic::{AtomicU64, Ordering};
    let calls = Arc::new(AtomicU64::new(0));
    let counter = Arc::clone(&calls);
    let mut monitor = Monitor::with_collector(false, None, Duration::from_millis(5), move || {
        let n = counter.fetch_add(1, Ordering::AcqRel);
        Some(raw(n * 1_000_000, Some(n * 1_000_000 + 1)))
    });
    // Model phases and paused/frozen/EOF presentation are independent of this collector.
    for state in [
        ModelState::Sleeping,
        ModelState::Active,
        ModelState::Draining,
    ] {
        monitor.set_activity(Activity {
            model_state: state,
            ..Activity::default()
        });
        let before = calls.load(Ordering::Acquire);
        let deadline = Instant::now() + Duration::from_secs(1);
        while calls.load(Ordering::Acquire) <= before && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(calls.load(Ordering::Acquire) > before);
    }
    assert_eq!(monitor.notifications.len(), 1);
    let before = calls.load(Ordering::Acquire);
    let view = monitor.finish();
    assert_eq!(calls.load(Ordering::Acquire), before + 1);
    assert_eq!(view.totals.samples, calls.load(Ordering::Acquire));
    assert!(view
        .samples
        .iter()
        .any(|s| s.activity.model_state == ModelState::Sleeping));
}

#[test]
fn persistence_rotates_groups_sessions_and_excludes_audio_and_transcript() {
    let directory = tempfile::tempdir().expect("tempdir");
    let mut writer = Persistence::create(directory.path().to_owned()).expect("writer");
    writer.set_rotation_limit(2_000);
    let mut accounting = Accounting::default();
    for n in 0..12_u64 {
        let row = sample(&mut accounting, n * 1_000_000_000, n, Some(n + 1));
        writer.sample(row).expect("sample");
    }
    writer
        .finish(accounting.view.totals.clone(), true)
        .expect("summary");
    let files: Vec<_> = std::fs::read_dir(directory.path())
        .expect("files")
        .map(|e| e.expect("entry").path())
        .collect();
    assert!(files.len() > 1);
    for path in &files {
        let text = std::fs::read_to_string(path).expect("read");
        assert!(
            !text.contains("\"audio\"")
                && !text.contains("\"transcript\"")
                && !text.contains("\"text\"")
                && !text.contains("\"pcm\"")
        );
        assert!(text.contains("App CPU energy"));
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(path)
                .expect("metadata")
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
    }
    let sessions = history::list_for_test(directory.path()).expect("list");
    assert_eq!(sessions.len(), 1);
    let view = history::load_for_test(directory.path(), &sessions[0]).expect("load");
    assert_eq!(view.totals.samples, 12);
    assert_eq!(view.samples.len(), 12);
    assert!(view.warning.is_none());
}

#[test]
fn pruning_preserves_locked_foreign_and_symlink_files() {
    let directory = tempfile::tempdir().expect("tempdir");
    let mut writer = Persistence::create(directory.path().to_owned()).expect("writer");
    writer
        .finish(ResourceTotals::default(), true)
        .expect("flush");
    let managed = writer.path.clone();
    let foreign = directory.path().join("isosyll-1-2-3-0000.jsonl");
    std::fs::write(&foreign, "user data\n").expect("foreign");
    let symlink = directory.path().join("isosyll-1-2-4-0000.jsonl");
    std::os::unix::fs::symlink(&managed, &symlink).expect("symlink");
    let future = persistence::unix_ms() + 31 * 24 * 60 * 60 * 1_000;
    persistence::prune(directory.path(), future).expect("prune");
    assert!(managed.exists() && foreign.exists() && symlink.exists());
    drop(writer);
    persistence::prune(directory.path(), future).expect("prune unlocked");
    assert!(!managed.exists());
    assert!(foreign.exists());
    assert!(std::fs::symlink_metadata(symlink).is_ok());
}

#[test]
fn disk_failure_warns_without_stopping_collection() {
    let directory = tempfile::tempdir().expect("tempdir");
    let path = directory.path().join("a-file");
    std::fs::write(&path, []).expect("file");
    let mut monitor = Monitor::with_collector(true, Some(path), Duration::from_secs(1), || {
        Some(raw(1, None))
    });
    assert!(monitor.snapshot().warning.is_some());
    let view = monitor.finish();
    assert!(view.totals.samples >= 2);
    assert!(!view.persistence_enabled);
}

#[test]
fn saved_summary_records_actual_session_outcome() {
    for complete in [false, true] {
        let directory = tempfile::tempdir().expect("directory");
        let mut monitor = Monitor::with_collector(
            true,
            Some(directory.path().to_owned()),
            Duration::from_secs(60),
            || Some(RawCounters::default()),
        );
        monitor.set_complete(complete);
        let view = monitor.finish();
        let records =
            std::fs::read_to_string(view.log_path.expect("metrics path")).expect("metrics");
        let last: serde_json::Value =
            serde_json::from_str(records.lines().last().expect("summary")).expect("json");
        assert_eq!(last["kind"], "summary");
        assert_eq!(last["complete"], complete);
    }
}

#[test]
fn closed_rotations_are_prunable_while_current_session_stays_locked() {
    let directory = tempfile::tempdir().expect("directory");
    let mut writer = persistence::Persistence::create(directory.path().to_owned()).expect("writer");
    let first = writer.path.clone();
    writer.set_rotation_limit(2_048);
    for i in 0..12 {
        writer
            .sample(ResourceSnapshot {
                elapsed_ns: i * 1_000_000_000,
                ..Default::default()
            })
            .expect("sample");
    }
    assert_ne!(writer.path, first);
    persistence::prune(
        directory.path(),
        persistence::unix_ms() + 31 * 24 * 60 * 60 * 1_000,
    )
    .expect("prune");
    assert!(
        !first.exists(),
        "closed rotations must not stay locked for an entire long session"
    );
    assert!(
        writer.path.exists(),
        "active log must remain locked and intact"
    );
    writer
        .finish(ResourceTotals::default(), true)
        .expect("finish");
}
