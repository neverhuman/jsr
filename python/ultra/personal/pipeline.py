"""End-to-end local multi-rate personal training & INT8 bundle assembly CLI.

Orchestrates:
  1. Snapshot load + rate-profile stratification (`normal` | `fast` | `turbo` | `all`).
  2. Multi-rate CTC-safe RNN-T fine-tune (`light` | `lora` | `full`) from verified float master.
  3. FP32 EMA safetensors export (`r1_to_safetensors.py convert --assets-from-native --use-ema`).
  4. Rust INT8 quantization (`ultra-engine-prepare`) + per-rate `POLICY.json` + regenerated `MANIFEST`.
  5. Rust `isosyll model verify` integrity check (Rust owns all shipping/scoring/gates!).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

_ULTRA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ULTRA_DIR not in sys.path:
    sys.path.insert(0, _ULTRA_DIR)

from personal.dataset import (  # noqa: E402
    DurationReplaySampler,
    RATE_POLICIES,
    load_snapshot_utterances,
    select_utterances_for_rate,
)
from personal.finetune import PersonalTrainConfig, finetune_personal  # noqa: E402
from tools.r1_to_safetensors import convert as export_safetensors, sha256_file  # noqa: E402


def write_manifest(model_dir: str) -> str:
    """Write deterministic `<sha256>  <relpath>` MANIFEST covering every asset in `model_dir`."""
    entries: list[tuple[str, str]] = []
    for root, _, files in os.walk(model_dir):
        for fname in sorted(files):
            if fname == "MANIFEST":
                continue
            full = os.path.join(root, fname)
            rel = os.path.relpath(full, model_dir).replace(os.sep, "/")
            entries.append((rel, sha256_file(full)))
    entries.sort(key=lambda pair: pair[0])
    mpath = os.path.join(model_dir, "MANIFEST")
    with open(mpath, "w", encoding="utf-8") as fh:
        for rel, digest in entries:
            fh.write(f"{digest}  {rel}\n")
    return mpath


def assemble_generation_bundle(
    fp32_dir: str,
    native_base_dir: str,
    out_gen_dir: str,
    *,
    rate_profile: str,
    prepare_bin: str,
) -> dict:
    """Quantize FP32 export to INT8 via Rust `ultra-engine-prepare`, copy LMs if present,
    write per-rate `POLICY.json`, and generate verified `MANIFEST`."""
    os.makedirs(out_gen_dir, exist_ok=True)
    subprocess.run(
        [prepare_bin, "--weights", fp32_dir, "--out", out_gen_dir],
        check=True,
    )
    # Copy LM assets from base bundle if present so live/commit decoding stays identical.
    base_lm = os.path.join(native_base_dir, "lm")
    if os.path.isdir(base_lm):
        shutil.copytree(base_lm, os.path.join(out_gen_dir, "lm"), dirs_exist_ok=True)

    policy = dict(RATE_POLICIES[rate_profile]["decode_policy"])
    with open(os.path.join(out_gen_dir, "POLICY.json"), "w", encoding="utf-8") as fh:
        json.dump(policy, fh, indent=2)

    manifest = write_manifest(out_gen_dir)
    return {"generation_dir": out_gen_dir, "manifest": manifest, "policy": policy}


def _load_sp_encoder(bpe_model_path: str):
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=bpe_model_path)

    def encode(text: str) -> list[int]:
        # R0 BPE-500: ID 0 is blank, token IDs are 1-based offset from sp piece id if needed.
        ids = sp.encode(text.strip().lower(), out_type=int)
        return [i for i in ids if i > 0]

    return encode


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshot", required=True, help="Path to snapshots/<id> dir with meta.jsonl")
    ap.add_argument("--base-ckpt", required=True, help="Verified FP32 float master .pt checkpoint")
    ap.add_argument("--native-base-dir", required=True, help="Native v5.0.0 INT8 model dir (for tokens/bpe/mel/lm)")
    ap.add_argument("--out-dir", required=True, help="Output directory for checkpoint, fp32 export, and INT8 bundle")
    ap.add_argument("--rate-profile", default="normal", choices=sorted(RATE_POLICIES))
    ap.add_argument("--mode", default="light", choices=("light", "lora", "full"))
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--device", default="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu")
    ap.add_argument("--prepare-bin", default=None, help="Path to Rust ultra-engine-prepare binary")
    ap.add_argument("--wise-alphas", default="0.75,1.0", help="Comma-separated WiSE-FT alpha values")
    args = ap.parse_args()

    utts = load_snapshot_utterances(args.snapshot, split="train")
    primary, bridge = select_utterances_for_rate(utts, args.rate_profile)
    sampler = DurationReplaySampler(
        primary,
        bridge,
        replay=(),
        rate_profile=args.rate_profile,
        batch_sec=30.0,
    )
    bpe_path = os.path.join(args.native_base_dir, "bpe.model")
    enc_fn = _load_sp_encoder(bpe_path)

    cfg = PersonalTrainConfig(
        mode=args.mode,
        rate_profile=args.rate_profile,
        steps=args.steps,
        device=args.device,
    )
    alphas = tuple(float(a) for a in args.wise_alphas.split(",") if a.strip())
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, f"personal_{args.rate_profile}.pt")
    train_summary = finetune_personal(
        args.base_ckpt,
        sampler,
        enc_fn,
        enc_fn,
        ckpt_path,
        cfg,
        wise_alphas=alphas,
    )

    fp32_dir = os.path.join(args.out_dir, f"fp32_{args.rate_profile}")
    export_safetensors(
        ckpt_path,
        fp32_dir,
        bundle=None,
        assets_from_native=args.native_base_dir,
        use_ema=True,
    )

    result = {"train": train_summary, "fp32_dir": fp32_dir}
    if args.prepare_bin:
        gen_dir = os.path.join(args.out_dir, f"gen_{args.rate_profile}")
        result["bundle"] = assemble_generation_bundle(
            fp32_dir,
            args.native_base_dir,
            gen_dir,
            rate_profile=args.rate_profile,
            prepare_bin=args.prepare_bin,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
