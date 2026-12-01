"""Private synthetic receipts survive failed runs without changing admitted inputs."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
import wave

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from personal import checkpoint, finetune, pipeline  # noqa: E402
from personal.config import PersonalTrainConfig  # noqa: E402
from personal.dataset import DurationReplaySampler, PersonalUtterance  # noqa: E402
from personal.snapshot import sha256_file  # noqa: E402
from train.asr import ASRModel, PRESETS  # noqa: E402


def test_private_json_publication_refuses_existing_final_and_preserves_status_on_failure(tmp_path, monkeypatch):
    receipt = tmp_path / "RESULT.json"
    checkpoint.write_json({"complete": True}, receipt)
    original = receipt.read_bytes()
    assert receipt.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        checkpoint.write_json({"complete": False}, receipt)
    assert receipt.read_bytes() == original

    def fail(*_):
        raise OSError("synthetic publication failure")

    monkeypatch.setattr(checkpoint.os, "replace", fail)
    with pytest.raises(OSError, match="synthetic publication"):
        checkpoint.write_json({"changed": True}, receipt, replace=True)
    assert receipt.read_bytes() == original
    staging, = tmp_path.glob(".personal-json-*")
    assert json.loads(staging.read_text()) == {"changed": True}
    assert staging.stat().st_mode & 0o777 == 0o600


def test_existing_checkpoint_summary_prevents_serialization_or_overwrite(tmp_path, monkeypatch):
    output = tmp_path / "candidate.pt"
    summary = tmp_path / "candidate.pt.summary.json"
    summary.write_bytes(b"retained sidecar")
    monkeypatch.setattr(checkpoint.torch, "save", lambda *_: pytest.fail("collision reached serialization"))
    with pytest.raises(FileExistsError):
        checkpoint.save_checkpoint({"model": {}}, str(output))
    assert summary.read_bytes() == b"retained sidecar"
    assert not output.exists()


def test_failed_checkpoint_publication_retains_private_staging_and_original(tmp_path, monkeypatch):
    output = tmp_path / "candidate.pt"

    def collision(*_):
        output.write_bytes(b"concurrent qualified candidate")
        raise FileExistsError(output)

    monkeypatch.setattr(checkpoint.os, "link", collision)
    with pytest.raises(FileExistsError):
        checkpoint.save_checkpoint({"model": {"weight": torch.tensor([3.0])}}, str(output))
    assert output.read_bytes() == b"concurrent qualified candidate"
    staged, = tmp_path.glob(".personal-*.pt")
    assert staged.stat().st_mode & 0o777 == 0o600
    assert torch.load(staged, weights_only=False)["model"]["weight"].item() == 3


@pytest.mark.parametrize("destination", ("main", "summary", "wise", "wise-summary"))
def test_all_checkpoint_collisions_stop_before_optimizer(tmp_path, monkeypatch, destination):
    model = ASRModel(PRESETS["TINY"])
    base = tmp_path / "base.pt"
    torch.save({"model": model.state_dict(), "model_config": model.cfg.to_dict()}, base)
    audio = tmp_path / "synthetic.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\0\0" * 6400)
    sampler = DurationReplaySampler([
        PersonalUtterance("fixture", str(audio), "short synthetic read", "train", "normal", 0.4, 0.4)
    ])
    output = tmp_path / "candidate.pt"
    name = {"main": "candidate.pt", "summary": "candidate.pt.summary.json",
            "wise": "candidate.wise_a050.pt", "wise-summary": "candidate.wise_a050.pt.summary.json"}[destination]
    collision = tmp_path / name
    collision.write_bytes(b"previous qualified artifact")
    monkeypatch.setattr(torch.optim, "AdamW", lambda *_args, **_kwargs: pytest.fail("collision reached optimizer"))
    with pytest.raises(FileExistsError):
        finetune.finetune_personal(str(base), sampler, lambda _: [1, 2], lambda _: [1, 2],
                                  str(output), PersonalTrainConfig(steps=1), wise_alphas=(0.5,))
    assert collision.read_bytes() == b"previous qualified artifact"
    assert base.is_file() and audio.is_file()
    assert not list(tmp_path.glob(".personal-*.pt"))


def admitted_run(tmp_path, monkeypatch):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "MANIFEST.json").write_bytes(b"synthetic immutable manifest")
    (snapshot / "ledger.jsonl").write_bytes(b"synthetic immutable ledger\n")
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    (baseline / "MANIFEST").write_bytes(b"synthetic immutable baseline manifest")
    base = tmp_path / "master.pt"
    base.write_bytes(b"synthetic immutable checkpoint")
    output = tmp_path / "run"
    arguments = ["--snapshot", str(snapshot), "--baseline", str(baseline), "--base-ckpt", str(base),
                 "--base-sha256", sha256_file(base), "--out-dir", str(output), "--device", "cpu",
                 "--no-replay", "--steps", "1", "--wise-alphas", "", "--max-batch", "1"]
    admission = {"inputs": {"personal": pipeline._snapshot_identity(str(snapshot))},
                 "baseline_manifest_sha256": sha256_file(baseline / "MANIFEST"),
                 "checkpoint_sha256": sha256_file(base), "evaluated": False, "activated": False}
    cfg = PersonalTrainConfig(steps=1, device="cpu")
    encoder = SimpleNamespace(encode=lambda _: [1, 2])
    monkeypatch.setattr(pipeline, "preflight", lambda _: (None, encoder, encoder, cfg, admission))

    def train(*args, **kwargs):
        path = args[4]
        checkpoint.save_checkpoint({"model": {"weight": torch.tensor([2.0])}}, path)
        summary = {"out_checkpoint": path, "wise_checkpoints": {}, "evaluated": False}
        checkpoint.write_json(summary, path + ".summary.json")
        return summary

    def export(_checkpoint, destination, **_):
        path = Path(destination)
        path.mkdir()
        (path / "weights.safetensors").write_bytes(b"qualified synthetic weights")

    def generation(_fp32, _baseline, destination, **_):
        path = Path(destination)
        path.mkdir()
        (path / "MANIFEST").write_bytes(b"qualified synthetic generation")
        return {"generation_dir": str(path), "evaluated": False, "activated": False}

    monkeypatch.setattr(pipeline, "finetune_personal", train)
    monkeypatch.setattr(pipeline, "export_safetensors", export)
    monkeypatch.setattr(pipeline, "assemble_generation_bundle", generation)
    inputs = [snapshot / "MANIFEST.json", snapshot / "ledger.jsonl", baseline / "MANIFEST", base]
    return arguments, output, {path: path.read_bytes() for path in inputs}


@pytest.mark.parametrize("stage", ("training", "fp32-export", "generation-assembly"))
def test_pipeline_retains_inputs_qualified_outputs_and_failed_stage_receipts(tmp_path, monkeypatch, stage):
    arguments, output, inputs = admitted_run(tmp_path, monkeypatch)

    def fail(*_args, **_kwargs):
        raise RuntimeError("synthetic stage failure")

    name = {"training": "finetune_personal", "fp32-export": "export_safetensors",
            "generation-assembly": "assemble_generation_bundle"}[stage]
    monkeypatch.setattr(pipeline, name, fail)
    with pytest.raises(RuntimeError, match="synthetic stage failure"):
        pipeline.main(arguments)
    assert all(path.read_bytes() == before for path, before in inputs.items())
    run = json.loads((output / "RUN.json").read_text())
    assert run["admission"]["inputs"]["personal"]["manifest_sha256"]
    assert run["admission"]["baseline_manifest_sha256"]
    assert run["configuration"]["steps"] == 1
    assert run["source"]["executed_personal_files_sha256"]["python/ultra/personal/pipeline.py"] == sha256_file(pipeline.__file__)
    assert run["retention"]["periodic_checkpointing"] is False
    status = json.loads((output / "STATUS.json").read_text())
    failure = json.loads((output / "FAILURE.json").read_text())
    assert status["state"] == "failed" and status["stage"] == stage
    assert failure["error_type"] == "RuntimeError" and failure["stage"] == stage
    assert not (output / "RESULT.json").exists()
    if stage != "training":
        assert (output / "personal_normal.pt").is_file()
        assert (output / "personal_normal.pt.summary.json").is_file()
    if stage == "generation-assembly":
        assert (output / "fp32_normal" / "weights.safetensors").is_file()
    assert output.stat().st_mode & 0o777 == 0o700
    assert all(path.stat().st_mode & 0o777 == 0o600 for path in output.glob("*.json"))


def test_success_binds_result_to_synced_run_manifest_without_activation(tmp_path, monkeypatch, capsys):
    arguments, output, inputs = admitted_run(tmp_path, monkeypatch)
    pipeline.main(arguments)
    result = json.loads(capsys.readouterr().out)
    assert result == json.loads((output / "RESULT.json").read_text())
    assert result["run_manifest"]["sha256"] == sha256_file(output / "RUN.json")
    assert result["checkpoint_sha256"][str(output / "personal_normal.pt")] == sha256_file(output / "personal_normal.pt")
    assert result["bundle"]["evaluated"] is False
    assert result["bundle"]["activated"] is False
    assert json.loads((output / "STATUS.json").read_text())["state"] == "completed"
    assert all(path.read_bytes() == before for path, before in inputs.items())
    previous = (output / "RESULT.json").read_bytes()
    with pytest.raises(FileExistsError):
        checkpoint.write_json({"replaced": True}, output / "RESULT.json")
    assert (output / "RESULT.json").read_bytes() == previous


def test_preflight_only_creates_no_receipts_or_training_outputs(tmp_path, monkeypatch, capsys):
    arguments, output, inputs = admitted_run(tmp_path, monkeypatch)
    monkeypatch.setattr(pipeline, "train_and_export", lambda *_: pytest.fail("preflight started training"))
    monkeypatch.setattr(pipeline, "_source_identity", lambda: pytest.fail("preflight started a run receipt"))
    pipeline.main([*arguments, "--preflight-only"])
    assert json.loads(capsys.readouterr().out)["optimizer_created"] is False
    assert not output.exists()
    assert all(path.read_bytes() == before for path, before in inputs.items())


def test_existing_final_report_blocks_training_without_overwriting_it(tmp_path, monkeypatch):
    arguments, output, _ = admitted_run(tmp_path, monkeypatch)
    output.mkdir()
    report = output / "RESULT.json"
    report.write_bytes(b"previous qualified report")
    args = pipeline.parser().parse_args(arguments)
    monkeypatch.setattr(pipeline, "finetune_personal", lambda *_args, **_kwargs: pytest.fail("report collision reached training"))
    with pytest.raises(FileExistsError):
        pipeline.train_and_export(args, None, None, None, None, {}, output)
    assert report.read_bytes() == b"previous qualified report"
    assert not (output / "personal_normal.pt").exists()


def test_final_report_failure_retains_qualified_outputs_and_records_no_success(tmp_path, monkeypatch):
    arguments, output, inputs = admitted_run(tmp_path, monkeypatch)
    publish = pipeline.write_json

    def fail_result(payload, path, **kwargs):
        if Path(path).name == "RESULT.json":
            raise OSError("synthetic result publication failure")
        return publish(payload, path, **kwargs)

    monkeypatch.setattr(pipeline, "write_json", fail_result)
    with pytest.raises(OSError, match="synthetic result publication failure"):
        pipeline.main(arguments)
    assert (output / "personal_normal.pt").is_file()
    assert (output / "gen_normal" / "MANIFEST").is_file()
    assert not (output / "RESULT.json").exists()
    status = json.loads((output / "STATUS.json").read_text())
    assert status["state"] == "failed" and status["stage"] == "final-report"
    assert all(path.read_bytes() == before for path, before in inputs.items())


@pytest.mark.parametrize("primary_kind", [RuntimeError, KeyboardInterrupt])
@pytest.mark.parametrize("receipt_failure", ["io", "json"])
def test_expected_failure_receipt_error_preserves_original_exception_and_retained_run(
    tmp_path, monkeypatch, primary_kind, receipt_failure,
):
    arguments, output, inputs = admitted_run(tmp_path, monkeypatch)
    original = primary_kind("synthetic original training failure")
    publish = pipeline.write_json

    def fail_training(*_args, **_kwargs):
        if receipt_failure == "json":
            (output / "STATUS.json").write_text("{incomplete synthetic receipt", encoding="utf-8")
        raise original

    def fail_receipt(payload, path, **kwargs):
        if Path(path).name == "FAILURE.json":
            raise OSError("synthetic receipt disk failure")
        return publish(payload, path, **kwargs)

    monkeypatch.setattr(pipeline, "finetune_personal", fail_training)
    if receipt_failure == "io":
        monkeypatch.setattr(pipeline, "write_json", fail_receipt)
    with pytest.raises(primary_kind) as caught:
        pipeline.main(arguments)
    assert caught.value is original
    assert any("Run retained at" in note and "failure receipt write failed" in note
               for note in original.__notes__)
    assert output.is_dir() and (output / "RUN.json").is_file()
    assert all(path.read_bytes() == before for path, before in inputs.items())
    assert not (output / "RESULT.json").exists()
    assert not (output / "FAILURE.json").exists()


@pytest.mark.parametrize("workflow", ["pipeline", "generation"])
def test_unexpected_receipt_program_bug_exits_nonzero_without_faking_a_failure_receipt(tmp_path, workflow):
    import subprocess
    import textwrap

    script = textwrap.dedent('''
        from pathlib import Path
        import sys
        import pytest
        sys.path.insert(0, sys.argv[1])
        from test_personal_run_retention import admitted_run
        from test_personal_generation import baseline
        from personal import pipeline, generation
        root = Path(sys.argv[2])
        monkeypatch = pytest.MonkeyPatch()
        original = RuntimeError("original training/preparation failure")
        def fail(*args, **kwargs):
            raise original
        def receipt_bug(payload, path, **kwargs):
            if payload.get("state") == "failed" or Path(path).name == "FAILURE.json":
                raise TypeError("unexpected receipt program bug")
            return publish(payload, path, **kwargs)
        if sys.argv[3] == "pipeline":
            arguments, output, inputs = admitted_run(root, monkeypatch)
            publish = pipeline.write_json
            monkeypatch.setattr(pipeline, "finetune_personal", fail)
            monkeypatch.setattr(pipeline, "write_json", receipt_bug)
            pipeline.main(arguments)
        else:
            base = baseline(root / "base")
            publish = generation.write_json
            monkeypatch.setattr(generation, "_run", fail)
            monkeypatch.setattr(generation, "write_json", receipt_bug)
            generation.assemble_generation_bundle(str(root / "fp32"), str(base), str(root / "generation"),
                rate_profile="normal", prepare_bin="never", isosyll_bin="never")
    ''')
    child = subprocess.run([sys.executable, "-c", script, str(Path(__file__).parent), str(tmp_path), workflow],
                           capture_output=True, text=True, timeout=30)
    assert child.returncode != 0
    assert "TypeError: unexpected receipt program bug" in child.stderr
    assert "RuntimeError: original training/preparation failure" in child.stderr
    assert not list(tmp_path.rglob("RESULT.json"))
    assert not list(tmp_path.rglob("FAILURE.json"))
    status, = tmp_path.rglob("STATUS.json")
    assert json.loads(status.read_text())["state"] == "running"
    if workflow == "pipeline":
        assert (tmp_path / "run" / "RUN.json").is_file()
    else:
        assert (tmp_path / "base" / "MANIFEST").is_file()
        assert not (tmp_path / "generation").exists()
