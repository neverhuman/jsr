"""Candidate assembly preserves the complete verified baseline around root acoustics."""
from __future__ import annotations

from pathlib import Path
import json
import shutil
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from personal.generation import assemble_generation_bundle, verify_model_inventory, write_manifest  # noqa: E402
from personal.snapshot import sha256_file  # noqa: E402


def baseline(root: Path) -> Path:
    root.mkdir()
    for name in ("arch.json", "weights.safetensors", "tokens.txt", "bpe.model", "mel_fbank.f32",
                 "final/arch.json", "final/weights.bin", "final/content-fit.json", "final/content-lexicon.json",
                 "lm/live.ulm", "lm/final.ulm", "lm/t2.utfr"):
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(f"untouched {name}".encode())
    (root / "arch.json").write_text(json.dumps({"files": {"weights": {"path": "weights.safetensors"}}}))
    write_manifest(str(root))
    return root


def prepared_fixture(prepared: Path, fp32: Path, base: Path) -> None:
    prepared.mkdir()
    fp32.mkdir(exist_ok=True)
    for name in ("tokens.txt", "bpe.model", "mel_fbank.f32"):
        shutil.copyfile(base / name, prepared / name)
    (prepared / "weights.int8.safetensors").write_bytes(b"new quantized acoustics")
    source = {"checkpoint_sha256": "f" * 64, "tokenizer_sha256": sha256_file(base / "bpe.model")}
    arch = {"schema": "ultra.r1-weights/v1", "source": source, "int8": {"self_contained": True},
            "files": {key: {"path": name, "sha256": sha256_file(prepared / name)}
                      for key, name in (("weights_int8", "weights.int8.safetensors"), ("tokens", "tokens.txt"),
                                        ("bpe", "bpe.model"), ("mel_fbank", "mel_fbank.f32"))}}
    (prepared / "arch.json").write_text(json.dumps(arch))
    (fp32 / "arch.json").write_text(json.dumps({"source": source}))


def test_complete_generation_keeps_final_lm_tokenizer_and_runs_product_loads(tmp_path, monkeypatch):
    base = baseline(tmp_path / "base")
    original = verify_model_inventory(str(base))
    manifest_hash = sha256_file(base / "MANIFEST")
    calls = []
    fp32 = tmp_path / "fp32"

    def run(command, **kwargs):
        calls.append(command)
        if command[0] == "prepare":
            prepared = Path(command[command.index("--out") + 1])
            prepared_fixture(prepared, fp32, base)

    monkeypatch.setattr("subprocess.run", run)
    out = tmp_path / "generation"
    result = assemble_generation_bundle(str(fp32), str(base), str(out), rate_profile="normal",
                                        prepare_bin="prepare", isosyll_bin="isosyll-test")
    actual = verify_model_inventory(str(out))
    protected = [name for name in original if name.startswith(("final/", "lm/"))
                 or name in ("tokens.txt", "bpe.model", "mel_fbank.f32")]
    assert all(actual[name] == original[name] for name in protected)
    assert actual["arch.json"] != original["arch.json"]
    assert "weights.safetensors" not in actual
    assert "weights.int8.safetensors" in actual
    assert sha256_file(base / "MANIFEST") == manifest_hash
    assert result["evaluated"] is False and result["activated"] is False
    assert result["model_load_smoke"] == ["live", "final"]
    assert result["manifest_sha256"] == sha256_file(out / "MANIFEST")
    work = Path(result["work_dir"])
    assert (work / "prepared" / "weights.int8.safetensors").is_file()
    assert (work / "load-smoke.wav").is_file()
    assert json.loads((work / "STATUS.json").read_text())["state"] == "completed"
    assert work.stat().st_mode & 0o777 == 0o700
    assert all(path.stat().st_mode & 0o777 == 0o600 for path in work.glob("*.json"))
    assert len([call for call in calls if "transcribe" in call]) == 2
    assert all((out / name).stat().st_mode & 0o777 == 0o600 for name in actual)
    with pytest.raises(FileExistsError):
        assemble_generation_bundle("fp32", str(base), str(out), rate_profile="normal",
                                   prepare_bin="prepare", isosyll_bin="isosyll-test")


def test_generation_refuses_changed_tokenizer_and_does_not_publish(tmp_path, monkeypatch):
    base = baseline(tmp_path / "base")
    out = tmp_path / "generation"
    fp32 = tmp_path / "fp32"

    def run(command, **kwargs):
        if command[0] == "prepare":
            prepared = Path(command[command.index("--out") + 1])
            prepared_fixture(prepared, fp32, base)
            (prepared / "bpe.model").write_bytes(b"different tokenizer")
            arch = json.loads((prepared / "arch.json").read_text())
            arch["files"]["bpe"]["sha256"] = sha256_file(prepared / "bpe.model")
            (prepared / "arch.json").write_text(json.dumps(arch))

    monkeypatch.setattr("subprocess.run", run)
    with pytest.raises(ValueError, match="protected asset"):
        assemble_generation_bundle(str(fp32), str(base), str(out), rate_profile="normal",
                                   prepare_bin="prepare", isosyll_bin="isosyll-test")
    assert not out.exists()
    work, = tmp_path.glob(".generation-*")
    assert (work / "prepared" / "bpe.model").read_bytes() == b"different tokenizer"
    status = json.loads((work / "STATUS.json").read_text())
    assert status["state"] == "failed" and status["stage"] == "preparation"


def test_incomplete_baseline_is_refused_before_running_exporter(tmp_path, monkeypatch):
    base = baseline(tmp_path / "base")
    (base / "final" / "arch.json").unlink()
    write_manifest(str(base))
    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: pytest.fail("incomplete baseline passed admission"))
    with pytest.raises(ValueError, match="required live/final"):
        assemble_generation_bundle("fp32", str(base), str(tmp_path / "generation"), rate_profile="normal",
                                   prepare_bin="prepare", isosyll_bin="isosyll-test")


@pytest.mark.parametrize("stage", ("prepare", "candidate-verify", "load-live", "load-final"))
def test_generation_failure_retains_work_diagnostics_and_original_assets(tmp_path, monkeypatch, stage):
    import subprocess

    base = baseline(tmp_path / "base")
    original = verify_model_inventory(str(base))
    fp32 = tmp_path / "fp32"
    output = tmp_path / "generation"

    def run(command, **kwargs):
        selected = "baseline-verify"
        if command[0] == "prepare":
            prepared = Path(command[command.index("--out") + 1])
            prepared_fixture(prepared, fp32, base)
            selected = "prepare"
        elif "transcribe" in command:
            selected = "load-" + command[command.index("--mode") + 1]
        elif "candidate" in command[-1]:
            selected = "candidate-verify"
        if selected == stage:
            raise subprocess.CalledProcessError(7, command, output="retained stdout",
                                                stderr="synthetic failure")

    monkeypatch.setattr("subprocess.run", run)
    with pytest.raises(subprocess.CalledProcessError):
        assemble_generation_bundle(str(fp32), str(base), str(output), rate_profile="normal",
                                   prepare_bin="prepare", isosyll_bin="isosyll-test")
    assert not output.exists()
    assert verify_model_inventory(str(base)) == original
    assert (fp32 / "arch.json").is_file()
    work, = tmp_path.glob(".generation-*")
    assert (work / "prepared" / "weights.int8.safetensors").is_file()
    status = json.loads((work / "STATUS.json").read_text())
    assert status["state"] == "failed" and status["published"] is False
    diagnostic = json.loads((work / f"{stage}.json").read_text())
    assert diagnostic["stdout"] == "retained stdout"
    assert diagnostic["stderr"] == "synthetic failure"


@pytest.mark.parametrize("primary_kind", [RuntimeError, KeyboardInterrupt])
@pytest.mark.parametrize("receipt_kind", [OSError, ValueError])
def test_generation_expected_status_failure_keeps_original_exception_and_work(
    tmp_path, monkeypatch, primary_kind, receipt_kind,
):
    from personal import generation

    base = baseline(tmp_path / "base")
    before = verify_model_inventory(str(base))
    original = primary_kind("synthetic original preparation failure")
    publish = generation.write_json

    def fail(*_args, **_kwargs):
        raise original

    def fail_status(payload, path, **kwargs):
        if payload["state"] == "failed":
            raise receipt_kind("synthetic receipt I/O or JSON validation failure")
        return publish(payload, path, **kwargs)

    monkeypatch.setattr(generation, "_run", fail)
    monkeypatch.setattr(generation, "write_json", fail_status)
    with pytest.raises(primary_kind) as caught:
        assemble_generation_bundle(str(tmp_path / "fp32"), str(base), str(tmp_path / "generation"),
                                   rate_profile="normal", prepare_bin="never", isosyll_bin="never")
    assert caught.value is original
    work, = tmp_path.glob(".generation-*")
    assert any(str(work) in note and "status write failed" in note for note in original.__notes__)
    assert json.loads((work / "STATUS.json").read_text())["state"] == "running"
    assert verify_model_inventory(str(base)) == before
    assert not (tmp_path / "generation").exists()
