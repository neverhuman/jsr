"""Mac workflow failure boundaries use synthetic local artifacts only."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from personal import mac_adapt as mac  # noqa: E402


@pytest.fixture
def local_run(tmp_path, monkeypatch):
    repo = tmp_path / "source"
    repo.mkdir()
    root = tmp_path / "personal"
    root.mkdir(mode=0o700)
    baseline = tmp_path / "baseline"
    baseline.mkdir(mode=0o700)
    checkpoint = tmp_path / "master.pt"
    checkpoint.write_bytes(b"synthetic checkpoint identity")
    args = mac.parser().parse_args([
        "--profile", "fixture-mic", "--personal-dir", str(root), "--baseline", str(baseline),
        "--base-checkpoint", str(checkpoint), "--base-sha256", mac.workflow.sha256(checkpoint),
        "--isosyll-bin", sys.executable, "--prepare-bin", sys.executable, "--run-id", "fixture-run"])
    monkeypatch.setattr(mac, "REPO", repo)
    monkeypatch.setattr(mac.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(mac.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(mac, "durable_path", mac.workflow.absolute)
    monkeypatch.setattr(mac.shutil, "disk_usage", lambda _: SimpleNamespace(free=40 * 2**30))
    profile = {"profile_id": "fixture-mic", "status": "verified", "chain_revision_id": "fixture-chain"}
    monkeypatch.setattr(mac.subprocess, "run", lambda *_, **__: SimpleNamespace(stdout=json.dumps([profile])))
    return args, root


@pytest.mark.parametrize("field,value", [
    ("personal_dir", "s3://private-audio"), ("baseline", "s3://weights"),
    ("base_checkpoint", "https://example.com/master.pt"), ("steps", 0),
    ("snapshot", "s3://private-audio/snapshot"),
    ("threads", 20), ("runtime_sec", 0), ("max_rss_gib", float("nan")),
])
def test_admission_refuses_cloud_or_unbounded_local_requests(local_run, field, value):
    args, root = local_run
    setattr(args, field, value)
    with pytest.raises(ValueError):
        mac.admit(args)
    assert not (root / "adaptations").exists()


def test_changed_master_and_run_collision_never_replace_inputs(local_run):
    args, root = local_run
    original = Path(args.base_checkpoint).read_bytes()
    args.base_sha256 = "0" * 64
    with pytest.raises(ValueError, match="SHA256"):
        mac.admit(args)
    args.base_sha256 = mac.workflow.sha256(Path(args.base_checkpoint))
    output = root / "adaptations/fixture-mic/fixture-run"
    output.mkdir(mode=0o700, parents=True)
    receipt = output / "RESULT.json"
    receipt.write_bytes(b"previous retained result")
    with pytest.raises(FileExistsError):
        mac.admit(args)
    assert receipt.read_bytes() == b"previous retained result"
    assert Path(args.base_checkpoint).read_bytes() == original


def test_local_trainer_lease_refuses_second_owner_without_changing_recordings(local_run):
    _, root = local_run
    recording = root / "retained.wav"
    recording.write_bytes(b"synthetic retained audio")
    with mac.lease(root):
        with pytest.raises(BlockingIOError):
            with mac.lease(root):
                pytest.fail("concurrent local trainer acquired the lease")
    assert recording.read_bytes() == b"synthetic retained audio"


@pytest.mark.parametrize("path", ["s3://private-data", "/tmp/private-data", "/private/tmp/private-data",
                                  "/var/folders/private-data", str(mac.REPO / ".agent/private-data")])
def test_durable_training_paths_refuse_cloud_checkout_and_temporary_storage(path):
    with pytest.raises(ValueError):
        mac.durable_path(path)


def test_reused_snapshot_must_belong_to_the_requested_microphone(local_run, monkeypatch):
    args, root = local_run
    args.snapshot = str(root / "snapshot")
    monkeypatch.setattr(mac.workflow, "identity", lambda _: {"profile_id": "other-microphone"})
    with pytest.raises(ValueError, match="different microphone"):
        mac.frozen_snapshot(args)


@pytest.mark.parametrize("fault", ["timeout", "memory", "monitor"])
def test_watchdog_stops_only_owned_process_and_retains_diagnostics(tmp_path, monkeypatch, fault):
    monkeypatch.setattr(mac.shutil, "disk_usage", lambda _: SimpleNamespace(free=40 * 2**30))
    def rss(_):
        if fault == "monitor":
            raise RuntimeError("synthetic monitor failed")
        return 100
    monkeypatch.setattr(mac, "group_rss", rss)
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        kind = {"timeout": TimeoutError, "memory": MemoryError, "monitor": RuntimeError}[fault]
        with pytest.raises(kind):
            mac.supervised([sys.executable, "-c", "import time; time.sleep(60)"], tmp_path, "owned",
                           seconds=-1 if fault == "timeout" else 60,
                           rss_limit=1 if fault == "memory" else 1000, environment=os.environ.copy())
        owned = json.loads((tmp_path / "owned-process.json").read_text())["pid"]
        with pytest.raises(ProcessLookupError):
            os.kill(owned, 0)
        assert unrelated.poll() is None
        assert (tmp_path / "owned.log").is_file()
        assert not (tmp_path / "owned-result.json").exists()
    finally:
        os.killpg(unrelated.pid, signal.SIGTERM)
        unrelated.wait(timeout=5)


def test_failed_process_receipt_stops_new_child_before_leaving_supervision(tmp_path, monkeypatch):
    real_popen = subprocess.Popen
    spawned = []
    def spawn(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        spawned.append(proc)
        return proc
    def fail_receipt(*_, **__):
        raise OSError("synthetic receipt disk failure")
    monkeypatch.setattr(mac.subprocess, "Popen", spawn)
    monkeypatch.setattr(mac.workflow, "write_json", fail_receipt)
    with pytest.raises(OSError, match="receipt disk failure"):
        mac.supervised([sys.executable, "-c", "import time; time.sleep(60)"], tmp_path, "owned",
                       seconds=60, rss_limit=2**30, environment=os.environ.copy())
    assert len(spawned) == 1 and spawned[0].poll() is not None
    assert (tmp_path / "owned.log").is_file()
    assert not (tmp_path / "owned-result.json").exists()


@pytest.mark.parametrize("cancel_signal", [signal.SIGTERM, signal.SIGHUP])
def test_host_cancellation_unwinds_supervisor_and_stops_only_owned_child(tmp_path, cancel_signal):
    fixture = Path(__file__).parents[1] / "fixtures/personal_workflow/mac_supervisor.py"
    environment = {**os.environ, "PYTHONPATH": str(Path(mac.__file__).parents[1])}
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    with (tmp_path / "supervisor.log").open("w") as stream:
        supervisor = subprocess.Popen([sys.executable, str(fixture), str(tmp_path)],
                                      env=environment, stdout=stream, stderr=subprocess.STDOUT,
                                      start_new_session=True)
        try:
            receipt = tmp_path / "owned-process.json"
            deadline = time.monotonic() + 5
            while not receipt.exists() and time.monotonic() < deadline:
                assert supervisor.poll() is None
                time.sleep(0.05)
            assert receipt.exists()
            owned = json.loads(receipt.read_text())["pid"]
            os.kill(supervisor.pid, cancel_signal)
            assert supervisor.wait(timeout=10) == 128 + cancel_signal
            with pytest.raises(ProcessLookupError):
                os.kill(owned, 0)
            assert unrelated.poll() is None
            assert not (tmp_path / "owned-result.json").exists()
        finally:
            if supervisor.poll() is None:
                mac.stop_owned(supervisor)
            os.killpg(unrelated.pid, signal.SIGTERM)
            unrelated.wait(timeout=5)


def test_signal_during_child_creation_is_delivered_only_after_custody_is_held(tmp_path, monkeypatch):
    real_popen = subprocess.Popen
    children = []
    def spawn(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        children.append(proc)
        os.kill(os.getpid(), signal.SIGTERM)
        return proc
    monkeypatch.setattr(mac.subprocess, "Popen", spawn)
    with mac.cancellation_signals():
        with pytest.raises(mac.Cancelled):
            mac.supervised([sys.executable, "-c", "import time; time.sleep(60)"], tmp_path, "owned",
                           seconds=60, rss_limit=2**30, environment=os.environ.copy())
    assert len(children) == 1 and children[0].poll() is not None
    assert not (tmp_path / "owned-result.json").exists()


def test_first_cancellation_during_cleanup_cannot_interrupt_owned_child_reaping(monkeypatch):
    real_signal = os.killpg
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    delivered = []
    def send(group, sig):
        if sig == signal.SIGCONT and not delivered:
            delivered.append(True)
            os.kill(os.getpid(), signal.SIGTERM)
        return real_signal(group, sig)
    monkeypatch.setattr(mac.os, "killpg", send)
    with mac.cancellation_signals():
        mac.stop_owned(proc)
        assert proc.poll() is not None
        with pytest.raises(mac.Cancelled):
            mac.check_cancelled()
    assert delivered == [True]


def fake_stages(monkeypatch, output: Path, fail: str | None = None):
    seen = []
    def export(*_):
        if fail == "snapshot":
            raise subprocess.CalledProcessError(1, ["synthetic locked snapshot"])
        return {"snapshot_dir": str(output.parent / "snapshot")}
    def execute(command, _, stage, **__):
        seen.append((stage, command))
        if stage == fail:
            raise subprocess.CalledProcessError(1, command)
        if stage == "training":
            (output / "training").mkdir(mode=0o700)
            (output / "training/RESULT.json").write_text(json.dumps({
                "bundle": {"generation_dir": str(output / "candidate")}}))
        if stage == "paired-evaluation":
            (output / "paired-eval").mkdir(mode=0o700)
            (output / "paired-eval/REPORT.json").write_text(json.dumps({
                "score": {"synthetic": True}, "rate_slices": {},
                "reference_basis": "intended_prompt_not_verified_verbatim"}))
        return {"exit_code": 0}
    monkeypatch.setattr(mac.workflow, "export", export)
    monkeypatch.setattr(mac, "supervised", execute)
    return seen


def test_workflow_freezes_then_preflights_and_compares_before_explicit_activation(local_run, monkeypatch):
    args, root = local_run
    args.activate = True
    output = root / "adaptations/fixture-mic/fixture-run"
    seen = fake_stages(monkeypatch, output)
    result = mac.run(args)
    assert [name for name, _ in seen] == ["preflight", "baseline-evaluation", "training",
                                         "paired-evaluation", "activation"]
    assert "--preflight-only" in seen[0][1]
    training = seen[2][1]
    assert training[training.index("--device") + 1] == "cpu"
    assert training[training.index("--rate-profile") + 1] == "all"
    assert "--no-replay" in training
    assert "--candidate" in seen[3][1]
    assert result["activated"] and result["outputs_retained"]
    assert json.loads((output / "STATUS.json").read_text())["state"] == "completed"


@pytest.mark.parametrize("stage", ["snapshot", "preflight", "baseline-evaluation", "training",
                                  "paired-evaluation", "activation"])
def test_each_failed_stage_retains_run_and_never_reports_success(local_run, monkeypatch, stage):
    args, root = local_run
    args.activate = True
    output = root / "adaptations/fixture-mic/fixture-run"
    seen = fake_stages(monkeypatch, output, stage)
    with pytest.raises(subprocess.CalledProcessError):
        mac.run(args)
    assert not (output / "RESULT.json").exists()
    failure = json.loads((output / "FAILURE.json").read_text())
    assert failure["stage"] == stage and failure["outputs_retained"]
    assert json.loads((output / "STATUS.json").read_text())["state"] == "failed"
    assert all(name != "activation" for name, _ in seen) or stage == "activation"
