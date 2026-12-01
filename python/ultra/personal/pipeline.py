"""Verified snapshot -> explicit adaptation -> verified native candidate.

Never activates a model. POLICY.json is informational; select a returned
candidate explicitly with isosyll --model DIR.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

_ULTRA_DIR = str(Path(__file__).resolve().parent.parent)
if _ULTRA_DIR not in sys.path:
    sys.path.insert(0, _ULTRA_DIR)

import torch  # noqa: E402
from personal.dataset import (  # noqa: E402
    DurationReplaySampler, RATE_POLICIES, load_snapshot_utterances,
    read_wav_pcm16_mono, select_utterances_for_rate,
)
from personal.finetune import PersonalTrainConfig, finetune_personal  # noqa: E402
from personal.generation import (  # noqa: E402, F401
    assemble_generation_bundle, rust_verify, verify_model_inventory, write_manifest,
)
from personal.preflight import (  # noqa: E402
    H247_MASTER, H247_SHA256, load_tokenizers, load_training_checkpoint,
    lora_target_matches, seed_everything, validate_device, validate_encodings,
    validate_train_config,
)
from tools.r1_to_safetensors import convert as export_safetensors  # noqa: E402
from personal.resources import CudaBudget  # noqa: E402
from personal.checkpoint import (  # noqa: E402
    checked_output_path, ensure_checkpoint_outputs_fresh, sync_directory, write_json,
)
from personal.snapshot import sha256_file  # noqa: E402


def _load_sp_encoder(bpe_model_path: str):
    """Canonical case-aware blank-shifted encoder (compatibility wrapper)."""
    from train.tokenizer import Tokenizer

    return Tokenizer(bpe_model_path).encode


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshot", required=True, help="Verified portable snapshot root")
    ap.add_argument("--base-ckpt", default=H247_MASTER)
    ap.add_argument("--base-sha256", default=H247_SHA256)
    ap.add_argument("--native-base-dir", "--baseline", dest="native_base_dir", required=True)
    ap.add_argument("--out-dir", required=True, help="Fresh private output directory")
    ap.add_argument("--rate-profile", default="normal", choices=sorted(RATE_POLICIES))
    ap.add_argument("--mode", default="lora", choices=("light", "lora", "full"))
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--device", default="cuda", help="Explicit cpu or cuda[:INDEX]; no fallback")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--batch-sec", type=float, default=30.0)
    ap.add_argument("--max-utterance-sec", type=float, default=30.0)
    ap.add_argument("--max-runtime-sec", type=float, default=0.0)
    ap.add_argument("--max-vram-gib", type=float, default=20.0)
    ap.add_argument("--ctc-tokenizer")
    ap.add_argument("--ctc-tokenizer-sha256")
    replay = ap.add_mutually_exclusive_group(required=True)
    replay.add_argument("--no-replay", action="store_true")
    replay.add_argument("--replay-snapshot")
    ap.add_argument("--personal-share", type=float, help="Required with --replay-snapshot")
    ap.add_argument("--base-weights", choices=("model", "ema"), default="ema")
    ap.add_argument("--export-weights", choices=("model", "ema"), default="ema")
    ap.add_argument("--wise-alphas", default="0.75,1.0", help="Unevaluated interpolation candidates")
    ap.add_argument("--export-wise-alpha", type=float, default=1.0)
    ap.add_argument("--prepare-bin", default="ultra-engine-prepare")
    ap.add_argument("--isosyll-bin", default="isosyll")
    ap.add_argument("--preflight-only", action="store_true")
    return ap


def preflight(args) -> tuple[DurationReplaySampler, object, object, PersonalTrainConfig, dict]:
    """All admission checks finish without creating an optimizer or output files."""
    cfg = PersonalTrainConfig(mode=args.mode, rate_profile=args.rate_profile, steps=args.steps,
                              device=args.device, seed=args.seed, max_batch=args.max_batch,
                              batch_sec=args.batch_sec, max_utterance_sec=args.max_utterance_sec,
                              max_runtime_sec=args.max_runtime_sec, base_weights=args.base_weights,
                              base_checkpoint_sha256=args.base_sha256)
    validate_train_config(cfg)
    device = validate_device(args.device)
    seed_everything(args.seed)
    if device.type == "cuda":
        if not 1.0 < args.max_vram_gib <= 20.0:
            raise ValueError("max-vram-gib must be greater than 1 and at most 20")
        # Reserve 1 GiB for context/kernels outside torch's caching allocator.
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, (args.max_vram_gib - 1) * 2**30 / total), device)
    output = checked_output_path(args.out_dir)
    if output.exists():
        raise FileExistsError("--out-dir must be a fresh path")
    inputs = {"personal": _snapshot_identity(args.snapshot)}
    if args.replay_snapshot:
        inputs["replay"] = _snapshot_identity(args.replay_snapshot)
    baseline_manifest = sha256_file(Path(args.native_base_dir) / "MANIFEST")
    for snapshot in filter(None, (args.snapshot, args.replay_snapshot)):
        subprocess.run([args.isosyll_bin, "personal", "snapshot-verify", snapshot], check=True,
                       capture_output=True, text=True, timeout=120)
    baseline = verify_model_inventory(args.native_base_dir)
    rust_verify(args.isosyll_bin, args.native_base_dir)
    checkpoint, model, admission = load_training_checkpoint(
        args.base_ckpt, expected_sha256=args.base_sha256, weights_source=args.base_weights,
    )
    rnnt, ctc = load_tokenizers(checkpoint, model, args.native_base_dir,
                               ctc_tokenizer_path=args.ctc_tokenizer,
                               ctc_tokenizer_sha256=args.ctc_tokenizer_sha256)
    matches = lora_target_matches(model) if args.mode == "lora" else {}
    utterances = load_snapshot_utterances(args.snapshot, split="train")
    primary, bridge = select_utterances_for_rate(utterances, args.rate_profile)
    replay = []
    if args.replay_snapshot:
        if args.personal_share is None or not 0.0 < args.personal_share < 1.0:
            raise ValueError("replay requires explicit --personal-share in (0,1)")
        replay = [replace(utt, is_replay=True) for utt in load_snapshot_utterances(args.replay_snapshot)]
        if not replay:
            raise ValueError("verified replay snapshot has no split=train utterances")
        personal_ids = {utt.utt_id for utt in utterances}
        personal_pcm = {utt.audio_sha256 for utt in utterances}
        if any(utt.utt_id in personal_ids or utt.audio_sha256 in personal_pcm for utt in replay):
            raise ValueError("personal and replay snapshots overlap utterance identities")
    elif args.personal_share not in (None, 1.0):
        raise ValueError("--no-replay has personal_share=1; cannot claim a replay mixture")
    sampler = DurationReplaySampler(primary, bridge, replay, rate_profile=args.rate_profile,
                                     personal_share=args.personal_share or 1.0,
                                     batch_sec=args.batch_sec, max_batch=args.max_batch, seed=args.seed)
    training = sampler.primary + sampler.bridge + sampler.replay
    validate_encodings(training, rnnt.encode, ctc.encode, model)
    for utt in training:
        if read_wav_pcm16_mono(utt.audio_path).size / 16000.0 > args.max_utterance_sec:
            raise ValueError(f"utterance {utt.utt_id} exceeds --max-utterance-sec")
    alphas = parse_alphas(args)
    for name, snapshot in (("personal", args.snapshot), ("replay", args.replay_snapshot)):
        if snapshot and _snapshot_identity(snapshot) != inputs[name]:
            raise ValueError("snapshot identity changed during preflight")
    if sha256_file(Path(args.native_base_dir) / "MANIFEST") != baseline_manifest:
        raise ValueError("baseline identity changed during preflight")
    summary = {**admission, "tokenizer_sha256": rnnt.sha256, "ctc_tokenizer_sha256": ctc.sha256,
               "baseline_assets": len(baseline), "train_utterances": len(training),
               "replay_utterances": len(replay), "personal_share": sampler.personal_share,
               "lora_targets": {key: len(value) for key, value in matches.items()},
               "seed": args.seed, "device": str(device), "export_weights": args.export_weights,
               "export_wise_alpha": args.export_wise_alpha, "saved_wise_alphas": alphas,
               "inputs": inputs, "baseline_manifest_sha256": baseline_manifest,
               "evaluated": False, "activated": False}
    return sampler, rnnt, ctc, cfg, summary


def parse_alphas(args) -> tuple[float, ...]:
    alphas = tuple(float(value.strip()) for value in args.wise_alphas.split(",") if value.strip())
    if any(not 0 <= alpha <= 1 for alpha in (*alphas, args.export_wise_alpha)):
        raise ValueError("WiSE alphas must be finite values in [0,1]")
    if args.export_wise_alpha != 1.0 and args.export_wise_alpha not in alphas:
        raise ValueError("selected export alpha must be in --wise-alphas or exactly 1.0")
    if len({round(alpha * 100) for alpha in alphas}) != len(alphas):
        raise ValueError("WiSE alpha output names collide")
    return alphas


def _snapshot_identity(snapshot: str) -> dict:
    root = Path(snapshot).absolute()
    return {"path": str(root), "manifest_sha256": sha256_file(root / "MANIFEST.json"),
            "ledger_sha256": sha256_file(root / "ledger.jsonl")}


def _source_identity() -> dict:
    personal = Path(__file__).resolve().parent
    repo = personal.parents[2]
    files = sorted(personal.glob("*.py"))
    files.append(personal.parent / "tools" / "r1_to_safetensors.py")
    hashes = {path.relative_to(repo).as_posix(): sha256_file(path) for path in files}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True,
                                capture_output=True, text=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--",
                                *hashes], cwd=repo, check=True, capture_output=True,
                               text=True, timeout=5).stdout.strip()
        source = {"commit": commit, "sources_dirty": bool(dirty), "dirty_paths": dirty}
    except (OSError, subprocess.SubprocessError, AttributeError):
        source = {"commit": "unknown", "sources_dirty": None}
    return {**source, "executed_personal_files_sha256": hashes,
            "python": sys.version, "torch": torch.__version__}


def _run_manifest(args, cfg, admission: dict) -> dict:
    for name, snapshot in (("personal", args.snapshot), ("replay", args.replay_snapshot)):
        if snapshot and _snapshot_identity(snapshot) != admission["inputs"][name]:
            raise ValueError("snapshot identity changed after preflight")
    baseline = sha256_file(Path(args.native_base_dir) / "MANIFEST")
    if baseline != admission["baseline_manifest_sha256"]:
        raise ValueError("baseline identity changed after preflight")
    return {"schema": "isosyll.personal-run.v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "arguments": vars(args), "configuration": asdict(cfg), "admission": admission,
            "source": _source_identity(), "evaluated": False, "activated": False,
            "retention": {"inputs_retained": True, "generation_work_retained": True,
                          "periodic_checkpointing": False}}


def _status(output: Path, state: str, stage: str, **detail) -> None:
    run = output / "RUN.json"
    write_json({"schema": "isosyll.personal-run-status.v1", "state": state, "stage": stage,
                "run_manifest_sha256": sha256_file(run) if run.exists() else None,
                "evaluated": False, "activated": False, **detail},
               output / "STATUS.json", replace=True)


def _admit_outputs(args, output: Path) -> None:
    ensure_checkpoint_outputs_fresh(str(output / f"personal_{args.rate_profile}.pt"),
                                    parse_alphas(args))
    for name in ("RESULT.json", "FAILURE.json", f"fp32_{args.rate_profile}",
                 f"gen_{args.rate_profile}"):
        path = checked_output_path(output / name)
        if path.exists():
            raise FileExistsError(path)


def main(argv=None) -> None:
    args = parser().parse_args(argv)
    sampler, rnnt, ctc, cfg, admission = preflight(args)
    if args.preflight_only:
        print(json.dumps({"preflight": admission, "optimizer_created": False}, indent=2))
        return
    output = checked_output_path(args.out_dir)
    output.mkdir(mode=0o700, parents=True)
    sync_directory(output.parent)
    try:
        _admit_outputs(args, output)
        write_json(_run_manifest(args, cfg, admission), output / "RUN.json")
        _status(output, "running", "admitted")
        budget = (CudaBudget(str(output / "CUDA_BUDGET.json"), args.max_vram_gib)
                  if torch.device(args.device).type == "cuda" else nullcontext())
        with budget as monitor:
            result = train_and_export(args, sampler, rnnt, ctc, cfg, admission, output)
            if monitor is not None:
                monitor.check()
        result["cuda_budget"] = monitor.summary() if monitor is not None else None
        result["run_manifest"] = {"path": str(output / "RUN.json"),
                                  "sha256": sha256_file(output / "RUN.json")}
        _status(output, "running", "final-report")
        write_json(result, output / "RESULT.json")
        _status(output, "completed", "completed")
    except BaseException as error:
        try:
            status_path = output / "STATUS.json"
            prior = json.loads(status_path.read_text()) if status_path.exists() else {}
            failure = {"error_type": type(error).__name__, "message": str(error),
                       "stage": prior.get("stage", "admission"), "inputs_retained": True}
            write_json({"schema": "isosyll.personal-run-failure.v1", **failure},
                       output / "FAILURE.json")
            _status(output, "failed", **failure)
        except (OSError, ValueError) as receipt_error:
            error.add_note(f"Run retained at {output}; failure receipt write failed: {receipt_error}")
        raise
    print(json.dumps(result, indent=2))


def train_and_export(args, sampler, rnnt, ctc, cfg, admission, output: Path) -> dict:
    _admit_outputs(args, output)
    _status(output, "running", "training")
    checkpoint = str(output / f"personal_{args.rate_profile}.pt")
    summary = finetune_personal(args.base_ckpt, sampler, rnnt.encode, ctc.encode,
                               checkpoint, cfg, wise_alphas=parse_alphas(args),
                               progress=lambda detail: _status(output, "running", "training",
                                                               progress=detail))
    if torch.device(args.device).type == "cuda":
        torch.cuda.empty_cache()
    if args.export_wise_alpha != 1.0:
        tag = f"a{int(round(args.export_wise_alpha * 100)):03d}"
        checkpoint = summary["wise_checkpoints"][tag]
    _status(output, "running", "fp32-export", checkpoint_path=checkpoint,
            checkpoint_sha256=sha256_file(checkpoint))
    fp32 = str(output / f"fp32_{args.rate_profile}")
    export_safetensors(checkpoint, fp32, bundle=None, assets_from_native=args.native_base_dir,
                       use_ema=args.export_weights == "ema")
    _status(output, "running", "generation-assembly", checkpoint_path=checkpoint,
            checkpoint_sha256=sha256_file(checkpoint), fp32_dir=fp32)
    bundle = assemble_generation_bundle(fp32, args.native_base_dir,
                                         str(output / f"gen_{args.rate_profile}"),
                                         rate_profile=args.rate_profile, prepare_bin=args.prepare_bin,
                                         isosyll_bin=args.isosyll_bin)
    paths = [summary["out_checkpoint"], *summary["wise_checkpoints"].values()]
    return {"preflight": admission, "train": summary, "fp32_dir": fp32, "bundle": bundle,
            "checkpoint_sha256": {str(Path(path).absolute()): sha256_file(path) for path in paths}}


if __name__ == "__main__":
    main()
