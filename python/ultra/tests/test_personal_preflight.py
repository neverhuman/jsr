"""Canonical tokenizer and checkpoint admission before optimizer construction."""
from __future__ import annotations

from dataclasses import replace
import io
import json
from pathlib import Path
import shutil
import sys

import pytest
import sentencepiece as spm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from personal.generation import write_manifest  # noqa: E402
from personal.pipeline import _load_sp_encoder, main, parser  # noqa: E402
from personal import pipeline  # noqa: E402
from personal.preflight import (  # noqa: E402
    load_tokenizers, load_training_checkpoint, lora_target_matches, validate_device,
)
from personal.snapshot import sha256_file  # noqa: E402
from train.asr import ASRModel, PRESETS  # noqa: E402
from train.tokenizer import Tokenizer  # noqa: E402
from test_personal_snapshot import make_snapshot  # noqa: E402


@pytest.fixture
def admitted(tmp_path):
    prefix = tmp_path / "upper"
    spm.SentencePieceTrainer.train(sentence_iterator=iter(["HELLO WORLD READ A PROMPT QUICKLY"] * 20),
                                  model_prefix=str(prefix), model_type="bpe", vocab_size=32,
                                  unk_id=0, bos_id=-1, eos_id=-1, pad_id=-1, minloglevel=2)
    native = tmp_path / "native"
    native.mkdir()
    shutil.copyfile(str(prefix) + ".model", native / "bpe.model")
    tok = Tokenizer(str(native / "bpe.model"))
    (native / "tokens.txt").write_text("<blk> 0\n" + "".join(f"{tok.sp.id_to_piece(i)} {i + 1}\n" for i in range(tok.vocab)))
    for name in ("arch.json", "mel_fbank.f32", "final/arch.json", "lm/live.ulm", "lm/final.ulm", "lm/t2.utfr"):
        path = native / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"isolated asset")
    write_manifest(str(native))
    config = replace(PRESETS["TINY"], vocab_rnnt=tok.num_outputs, vocab_ctc=tok.num_outputs)
    model = ASRModel(config)
    payload = {"model": model.state_dict(), "ema": model.state_dict(), "model_config": config.to_dict(),
               "tokenizer_sha256": tok.sha256, "step": 1}
    checkpoint = tmp_path / "base.pt"
    torch.save(payload, checkpoint)
    return native, tok, model, payload, checkpoint


def test_canonical_uppercase_and_blank_zero_mapping(admitted):
    native, tok, model, payload, _ = admitted
    encode = _load_sp_encoder(str(native / "bpe.model"))
    assert tok.upper
    assert encode("hello world") == [piece + 1 for piece in tok.sp.encode("HELLO WORLD")]
    assert encode("hello world") == tok.encode("hello world")
    assert all(token > 0 for token in encode("unrecognized ☃"))
    rnnt, ctc = load_tokenizers(payload, model, str(native))
    assert rnnt.sha256 == ctc.sha256 == tok.sha256


@pytest.mark.parametrize("uppercase", [False, True], ids=["lowercase", "uppercase"])
def test_native_tokenizer_parity_with_deterministic_small_bpe(tmp_path, uppercase):
    # Train real SentencePiece models in memory: no downloaded baseline or path-dependent model prefix.
    corpus = ("Fresh coffee steamed beside the keyboard.", "Hello world read a prompt quickly.")
    folded = [text.upper() if uppercase else text.lower() for text in corpus]

    def model_bytes():
        output = io.BytesIO()
        spm.SentencePieceTrainer.train(sentence_iterator=iter(folded * 20), model_writer=output,
                                      model_type="bpe", vocab_size=64, character_coverage=1.0,
                                      unk_id=0, bos_id=-1, eos_id=-1, pad_id=-1, num_threads=1,
                                      shuffle_input_sentence=False, minloglevel=2)
        return output.getvalue()

    raw = model_bytes()
    assert raw == model_bytes()
    native = tmp_path / "native"
    native.mkdir()
    bpe = native / "bpe.model"
    bpe.write_bytes(raw)
    tok = Tokenizer(str(bpe))
    assert tok.upper is uppercase
    assert tok.sha256 == sha256_file(bpe)
    encode = _load_sp_encoder(str(bpe))
    for text in ("Fresh coffee steamed beside the keyboard.", "HELLO world", "unknown ☃ 42"):
        canonical = tok.encode(text)
        assert encode(text) == canonical
        assert canonical == [piece + 1 for piece in tok.sp.encode(text.upper() if tok.upper else text.lower())]
        assert canonical and all(0 < token < tok.num_outputs for token in canonical)
    assert tok.decode(encode(corpus[0])) == folded[0]
    assert tok.sp.unk_id() + 1 in encode("unknown ☃ 42")


def test_preflight_only_has_no_optimizer_or_output_side_effects(admitted, tmp_path, monkeypatch, capsys):
    native, _, _, _, checkpoint = admitted
    snapshot = make_snapshot(tmp_path / "snapshot")
    out = tmp_path / "never-created"
    calls = []
    monkeypatch.setattr("subprocess.run", lambda command, **kwargs: calls.append(command))
    monkeypatch.setattr(torch.optim, "AdamW", lambda *args, **kwargs: pytest.fail("preflight created an optimizer"))
    main(["--snapshot", str(snapshot), "--baseline", str(native), "--base-ckpt", str(checkpoint),
          "--base-sha256", sha256_file(checkpoint), "--out-dir", str(out), "--device", "cpu",
          "--no-replay", "--preflight-only", "--steps", "1", "--max-batch", "1"])
    result = json.loads(capsys.readouterr().out)
    assert result["optimizer_created"] is False
    assert result["preflight"]["train_utterances"] == 1
    assert result["preflight"]["personal_share"] == 1.0
    assert result["preflight"]["evaluated"] is False
    assert all(result["preflight"]["lora_targets"].values())
    assert not out.exists()
    assert any("snapshot-verify" in call for call in calls)


def test_checkpoint_hash_keys_and_lora_targets_fail_before_optimizer(admitted, tmp_path):
    native, tok, model, payload, checkpoint = admitted
    with pytest.raises(ValueError, match="SHA256"):
        load_training_checkpoint(str(checkpoint), expected_sha256="0" * 64)
    broken = {**payload, "model": {**payload["model"], "unexpected.weight": torch.zeros(2)}}
    path = tmp_path / "broken.pt"
    torch.save(broken, path)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        load_training_checkpoint(str(path))
    matches = lora_target_matches(model)
    assert matches["joiner.enc_proj"] == ["joiner.enc_proj"]
    assert len(matches["att.qkv"]) == len(model.encoder.blocks)
    model.joiner.enc_proj = torch.nn.Identity()
    with pytest.raises(ValueError, match="joiner.enc_proj"):
        lora_target_matches(model)
    (native / "tokens.txt").write_text("<blk> 0\nwrong 1\n")
    with pytest.raises(ValueError, match="token table"):
        load_tokenizers(payload, ASRModel(replace(PRESETS["TINY"], vocab_rnnt=tok.num_outputs,
                                                 vocab_ctc=tok.num_outputs)), str(native))


def test_differing_vocabularies_require_verified_ctc_tokenizer(admitted):
    native, tok, _, payload, _ = admitted
    model = ASRModel(replace(PRESETS["TINY"], vocab_rnnt=tok.num_outputs, vocab_ctc=tok.num_outputs + 1))
    with pytest.raises(ValueError, match="different CTC/RNNT"):
        load_tokenizers(payload, model, str(native))
    with pytest.raises(ValueError, match="CTC tokenizer"):
        load_tokenizers(payload, model, str(native), ctc_tokenizer_path=str(native / "bpe.model"))


def test_cuda_never_silently_falls_back_and_replay_requires_explicit_choice(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="fallback is forbidden"):
        validate_device("cuda")
    with pytest.raises(SystemExit):
        parser().parse_args(["--snapshot", "s", "--baseline", "b", "--out-dir", "o"])


def test_preflight_refuses_snapshot_identity_change_before_any_output(admitted, tmp_path, monkeypatch):
    native, _, _, _, checkpoint = admitted
    snapshot = make_snapshot(tmp_path / "snapshot")
    out = tmp_path / "never-created"
    load = pipeline.load_snapshot_utterances

    def changed_after_verification(*args, **kwargs):
        rows = load(*args, **kwargs)
        manifest = snapshot / "MANIFEST.json"
        manifest.write_bytes(manifest.read_bytes() + b"\n")
        return rows

    monkeypatch.setattr(pipeline, "load_snapshot_utterances", changed_after_verification)
    monkeypatch.setattr("subprocess.run", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(torch.optim, "AdamW", lambda *_args, **_kwargs: pytest.fail("changed input reached optimizer"))
    with pytest.raises(ValueError, match="identity changed"):
        main(["--snapshot", str(snapshot), "--baseline", str(native), "--base-ckpt", str(checkpoint),
              "--base-sha256", sha256_file(checkpoint), "--out-dir", str(out), "--device", "cpu",
              "--no-replay", "--preflight-only", "--steps", "1", "--max-batch", "1"])
    assert not out.exists()
