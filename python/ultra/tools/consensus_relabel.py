#!/usr/bin/env python3
"""v6 Wave 2D: 2-Family Multi-Teacher Consensus Relabeler (`Qwen3-ASR` + `Whisper`).

Reads audio shards (Parquet with `id` + `audio.bytes`, or a WAV manifest), enforces strict
eval-disjoint speaker/book hygiene, transcribes each clip with two independent teacher families
(`musci-qwen3-asr` and `thewhisper-large-v3-turbo`), admits strictly verified 2/2 consensus rows,
and emits:
  - `rows.jsonl`: resumable per-utterance audit log (teacher A, teacher B, normalized forms, agreement)
  - `consensus.label_map.tsv`: SHA-256-pinned `uid<TAB>text` directly consumable by `train/label_map.py`
  - `MANIFEST.json`: provenance (teacher IDs, shard SHA-256s, accepted hours, agreement rate, TSV SHA-256)

Never touches `dev-*` or `test-*` splits (fail-closed).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import Callable

from ultra.wer import normalise

SCHEMA = "ultra.consensus-relabel/v1"
FORBIDDEN_SPLIT_PREFIXES = ("dev-", "test-", "public-test", "sealed")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def word_edit_distance(a: list[str], b: list[str]) -> int:
    n, m = len(a), len(b)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ai != b[j - 1]))
        prev = cur
    return prev[m]


def check_split_safe(name: str) -> None:
    low = os.path.basename(name).lower()
    for bad in FORBIDDEN_SPLIT_PREFIXES:
        if low.startswith(bad) or f"/{bad}" in name.lower():
            raise ValueError(f"refusing forbidden eval/sealed path {name!r}")


def load_allowed_pairs(tsv_path: str) -> set[tuple[str, str]]:
    """Load `(speaker_id, book_id)` allowlist produced by `mls_overlap_audit.py`."""
    allowed: set[tuple[str, str]] = set()
    with open(tsv_path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("speaker"):
                continue
            parts = s.split("\t")
            if len(parts) >= 2:
                allowed.add((parts[0], parts[1]))
    return allowed


def parse_mls_speaker_book(uid: str) -> tuple[str, str] | None:
    """Parse `<speaker>_<book>_<seg>` or `<speaker>-<book>-<seg>` UIDs."""
    sep = "_" if "_" in uid else ("-" if "-" in uid else "")
    if not sep:
        return None
    parts = uid.split(sep)
    if len(parts) < 3:
        return None
    return parts[0], parts[1]


@dataclass(frozen=True)
class ConsensusVerdict:
    accepted: bool
    tier: str  # "exact_2of2" | "near_2of2" | "split" | "empty"
    norm_a: str
    norm_b: str
    agreed_text: str
    word_edits: int
    word_count: int
    disagree_wer: float


def judge_consensus(
    text_a: str,
    text_b: str,
    *,
    max_disagree_wer: float = 0.0,
    min_words: int = 1,
) -> ConsensusVerdict:
    """Compare two independent teacher transcripts under `ultra-en-wer-norm/v1` (`ultra.wer.normalise`)."""
    wa = normalise(text_a)
    wb = normalise(text_b)
    norm_a = " ".join(wa)
    norm_b = " ".join(wb)
    if len(wa) < min_words or len(wb) < min_words:
        return ConsensusVerdict(False, "empty", norm_a, norm_b, "", 0, 0, 1.0)
    if wa == wb:
        return ConsensusVerdict(True, "exact_2of2", norm_a, norm_b, norm_a.upper(), 0, len(wa), 0.0)
    edits = word_edit_distance(wa, wb)
    denom = max(len(wa), len(wb))
    wer = edits / float(denom)
    if max_disagree_wer > 0.0 and wer <= max_disagree_wer:
        # When near-agreement is explicitly requested, prefer teacher A (primary) and tag tier distinctly.
        return ConsensusVerdict(True, "near_2of2", norm_a, norm_b, norm_a.upper(), edits, denom, wer)
    return ConsensusVerdict(False, "split", norm_a, norm_b, "", edits, denom, wer)


def run_consensus_pilot(
    items,
    transcribe_a: Callable[[str, bytes], str],
    transcribe_b: Callable[[str, bytes], str],
    out_dir: str,
    *,
    teacher_a_id: str,
    teacher_b_id: str,
    target_hours: float = 10.0,
    max_disagree_wer: float = 0.0,
    min_words: int = 2,
    allowed_pairs: set[tuple[str, str]] | None = None,
    source_meta: dict | None = None,
) -> dict:
    """Score items until `target_hours` of audio have been processed, emitting resumable JSONL + LabelMap TSV."""
    os.makedirs(out_dir, exist_ok=True)
    rows_path = os.path.join(out_dir, "rows.jsonl")
    seen_uids: set[str] = set()
    accepted_map: dict[str, str] = {}
    stats = {
        "processed": 0,
        "skipped_overlap": 0,
        "accepted_exact": 0,
        "accepted_near": 0,
        "splits": 0,
        "empty": 0,
        "processed_seconds": 0.0,
        "accepted_seconds": 0.0,
    }
    speakers_accepted: set[str] = set()

    if os.path.exists(rows_path):
        with open(rows_path, encoding="utf-8") as rf:
            for line in rf:
                if not line.strip():
                    continue
                rec = json.loads(line)
                uid = rec["uid"]
                seen_uids.add(uid)
                stats["processed"] += 1
                dur = float(rec.get("duration_s", 0.0))
                stats["processed_seconds"] += dur
                tier = rec["tier"]
                if rec["accepted"]:
                    accepted_map[uid] = rec["agreed_text"]
                    stats["accepted_seconds"] += dur
                    if tier == "exact_2of2":
                        stats["accepted_exact"] += 1
                    else:
                        stats["accepted_near"] += 1
                    if rec.get("speaker"):
                        speakers_accepted.add(str(rec["speaker"]))
                elif tier == "split":
                    stats["splits"] += 1
                else:
                    stats["empty"] += 1

    target_s = float(target_hours) * 3600.0
    t0 = time.time()
    with open(rows_path, "a", encoding="utf-8") as out_f:
        for uid, duration_s, audio_bytes, orig_text in items:
            if stats["processed_seconds"] >= target_s:
                break
            if uid in seen_uids:
                continue
            sb = parse_mls_speaker_book(uid)
            if allowed_pairs is not None:
                if sb is None or sb not in allowed_pairs:
                    stats["skipped_overlap"] += 1
                    continue
            hyp_a = transcribe_a(uid, audio_bytes)
            hyp_b = transcribe_b(uid, audio_bytes)
            verdict = judge_consensus(
                hyp_a, hyp_b, max_disagree_wer=max_disagree_wer, min_words=min_words,
            )
            spk = sb[0] if sb is not None else ""
            rec = {
                "uid": uid,
                "speaker": spk,
                "duration_s": round(float(duration_s), 3),
                "orig_norm": " ".join(normalise(orig_text)) if orig_text else "",
                "teacher_a": hyp_a,
                "teacher_b": hyp_b,
                "norm_a": verdict.norm_a,
                "norm_b": verdict.norm_b,
                "accepted": verdict.accepted,
                "tier": verdict.tier,
                "agreed_text": verdict.agreed_text,
                "word_edits": verdict.word_edits,
                "disagree_wer": round(verdict.disagree_wer, 4),
            }
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            seen_uids.add(uid)
            stats["processed"] += 1
            stats["processed_seconds"] += float(duration_s)
            if verdict.accepted:
                accepted_map[uid] = verdict.agreed_text
                stats["accepted_seconds"] += float(duration_s)
                if verdict.tier == "exact_2of2":
                    stats["accepted_exact"] += 1
                else:
                    stats["accepted_near"] += 1
                if spk:
                    speakers_accepted.add(spk)
            elif verdict.tier == "split":
                stats["splits"] += 1
            else:
                stats["empty"] += 1

    # Write deterministic SHA-256-pinned LabelMap TSV (`uid<TAB>text`, sorted by uid).
    tsv_path = os.path.join(out_dir, "consensus.label_map.tsv")
    tsv_lines = [f"{uid}\t{accepted_map[uid]}" for uid in sorted(accepted_map)]
    tsv_bytes = ("\n".join(tsv_lines) + ("\n" if tsv_lines else "")).encode("utf-8")
    tmp_tsv = tsv_path + ".tmp"
    with open(tmp_tsv, "wb") as tf:
        tf.write(tsv_bytes)
    os.replace(tmp_tsv, tsv_path)
    tsv_sha = sha256_bytes(tsv_bytes)

    manifest = {
        "schema": SCHEMA,
        "teacher_a": teacher_a_id,
        "teacher_b": teacher_b_id,
        "target_hours": target_hours,
        "max_disagree_wer": max_disagree_wer,
        "min_words": min_words,
        "elapsed_s": round(time.time() - t0, 2),
        "stats": {
            **stats,
            "processed_hours": round(stats["processed_seconds"] / 3600.0, 4),
            "accepted_hours": round(stats["accepted_seconds"] / 3600.0, 4),
            "exact_rate": round(stats["accepted_exact"] / max(1, stats["processed"]), 4),
            "unique_speakers_accepted": len(speakers_accepted),
        },
        "label_map": {
            "file": os.path.basename(tsv_path),
            "rows": len(accepted_map),
            "sha256": tsv_sha,
        },
        "source": source_meta or {},
    }
    manifest_path = os.path.join(out_dir, "MANIFEST.json")
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=1, sort_keys=True)
    return manifest


def make_ultra_teacher_runner(
    binary: str,
    alias: str,
    models_dir: str,
    scratch_dir: str,
    threads: int = 8,
) -> Callable[[str, bytes], str]:
    """Pure-Rust `ultra-teacher transcribe` runner writing scratch WAVs under `scratch_dir` (data drive)."""
    import soundfile as sf

    os.makedirs(scratch_dir, exist_ok=True)

    def _run(uid: str, audio_bytes: bytes) -> str:
        pcm, sr = sf.read(io.BytesIO(audio_bytes), dtype="int16")
        if pcm.ndim > 1:
            pcm = pcm.mean(axis=1).astype("int16")
        fd, wav_path = tempfile.mkstemp(prefix="clip_", suffix=".wav", dir=scratch_dir)
        os.close(fd)
        try:
            sf.write(wav_path, pcm, sr, subtype="PCM_16")
            cmd = [
                binary, "transcribe", wav_path,
                "--model", alias,
                "--models-dir", models_dir,
                "--threads", str(threads),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            for line in res.stdout.splitlines():
                if line.startswith("text") and ":" in line:
                    return line.split(":", 1)[1].strip()
            return ""
        finally:
            if os.path.exists(wav_path):
                os.unlink(wav_path)

    return _run


def iter_parquet_items(parquet_paths: list[str]):
    import pyarrow.parquet as pq
    import soundfile as sf

    for p in parquet_paths:
        check_split_safe(p)
        pf = pq.ParquetFile(p)
        cols = set(pf.schema_arrow.names)
        is_mls = {"speaker_id", "book_id", "transcript"}.issubset(cols)
        read_cols = (
            ["audio", "transcript", "audio_duration", "speaker_id", "book_id"]
            if is_mls
            else ["id", "audio", "text"]
        )
        shard_tag = os.path.splitext(os.path.basename(p))[0]
        row_idx = 0
        for rg in range(pf.num_row_groups):
            table = pf.read_row_group(rg, columns=read_cols)
            audios = table["audio"].to_pylist()
            if is_mls:
                texts = table["transcript"].to_pylist()
                durs = table["audio_duration"].to_pylist()
                spks = table["speaker_id"].to_pylist()
                books = table["book_id"].to_pylist()
                for aud, txt, dur, spk, book in zip(audios, texts, durs, spks, books, strict=True):
                    raw = aud["bytes"] if isinstance(aud, dict) else aud
                    uid = f"{spk}_{book}_{shard_tag}_{row_idx:06d}"
                    row_idx += 1
                    yield uid, float(dur), raw, str(txt or "")
            else:
                ids = table["id"].to_pylist()
                texts = table["text"].to_pylist()
                for uid, aud, txt in zip(ids, audios, texts, strict=True):
                    raw = aud["bytes"] if isinstance(aud, dict) else aud
                    info = sf.info(io.BytesIO(raw))
                    yield str(uid), float(info.duration), raw, str(txt or "")


def stage_mls_pilot(
    parquet_paths: list[str],
    out_dir: str,
    *,
    allowed_pairs: set[tuple[str, str]] | None = None,
    target_hours: float = 10.0,
) -> dict:
    """Stage `target_hours` of overlap-audited 16 kHz mono PCM16 WAVs + `index.json` on the data drive."""
    import soundfile as sf

    wav_dir = os.path.join(out_dir, "wavs")
    os.makedirs(wav_dir, exist_ok=True)
    target_s = float(target_hours) * 3600.0
    index_rows: list[dict] = []
    total_s = 0.0
    skipped_overlap = 0
    speakers: set[str] = set()

    for uid, dur_s, audio_bytes, orig_text in iter_parquet_items(parquet_paths):
        if total_s >= target_s:
            break
        sb = parse_mls_speaker_book(uid)
        if allowed_pairs is not None and (sb is None or sb not in allowed_pairs):
            skipped_overlap += 1
            continue
        wav_path = os.path.join(wav_dir, f"{uid}.wav")
        if not os.path.exists(wav_path):
            pcm, sr = sf.read(io.BytesIO(audio_bytes), dtype="int16")
            if sr != 16000:
                continue
            if pcm.ndim > 1:
                pcm = pcm.mean(axis=1).astype("int16")
            sf.write(wav_path, pcm, 16000, subtype="PCM_16")
            n_samples = int(len(pcm))
        else:
            info = sf.info(wav_path)
            n_samples = int(info.frames)
        index_rows.append({
            "id": uid,
            "samples": n_samples,
            "duration_s": round(n_samples / 16000.0, 3),
            "speaker": sb[0] if sb else "",
            "book": sb[1] if sb else "",
            "orig_text": orig_text,
        })
        total_s += n_samples / 16000.0
        if sb:
            speakers.add(sb[0])

    index_path = os.path.join(out_dir, "index.json")
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index_rows, f, indent=1)
    summary = {
        "staged_utts": len(index_rows),
        "staged_hours": round(total_s / 3600.0, 4),
        "skipped_overlap": skipped_overlap,
        "unique_speakers": len(speakers),
        "index_path": index_path,
        "wav_dir": wav_dir,
    }
    with open(os.path.join(out_dir, "stage_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    return summary


def merge_teacher_hyp_jsonl(
    index_path: str,
    hyp_a_path: str,
    hyp_b_path: str,
    out_dir: str,
    *,
    teacher_a_id: str,
    teacher_b_id: str,
    max_disagree_wer: float = 0.0,
    min_words: int = 2,
) -> dict:
    """Merge two precomputed teacher JSONL hypothesis files (`{"id", "hyp"}`) into a consensus LabelMap."""
    with open(index_path, encoding="utf-8") as f:
        index_rows = json.load(f)

    def _load_hyps(path: str) -> dict[str, str]:
        out: dict[str, str] = {}
        with open(path, encoding="utf-8") as hf:
            for line in hf:
                if not line.strip():
                    continue
                rec = json.loads(line)
                out[str(rec["id"])] = str(rec.get("hyp", rec.get("text", "")))
        return out

    ha = _load_hyps(hyp_a_path)
    hb = _load_hyps(hyp_b_path)
    items = [
        (r["id"], float(r["duration_s"]), b"", str(r.get("orig_text", "")))
        for r in index_rows
        if r["id"] in ha and r["id"] in hb
    ]
    return run_consensus_pilot(
        items,
        lambda uid, _: ha[uid],
        lambda uid, _: hb[uid],
        out_dir,
        teacher_a_id=teacher_a_id,
        teacher_b_id=teacher_b_id,
        target_hours=1e9,
        max_disagree_wer=max_disagree_wer,
        min_words=min_words,
        source_meta={
            "index": os.path.basename(index_path),
            "hyp_a": {"file": os.path.basename(hyp_a_path), "sha256": sha256_file(hyp_a_path)},
            "hyp_b": {"file": os.path.basename(hyp_b_path), "sha256": sha256_file(hyp_b_path)},
        },
    )


def run_nemo_gpu_pilot(
    parquet_paths: list[str],
    out_dir: str,
    *,
    model_a: str,
    extracted_a: str,
    teacher_a_id: str,
    lang_a: str,
    model_b: str,
    extracted_b: str,
    teacher_b_id: str,
    lang_b: str,
    allowed_pairs: set[tuple[str, str]] | None = None,
    target_hours: float = 10.0,
    batch_size: int = 16,
    max_disagree_wer: float = 0.0,
    min_words: int = 2,
) -> dict:
    """In-memory sequential Parquet decode -> batched RTX 3090 bf16 NeMo 2-teacher consensus (0 WAV disk writes)."""
    import gc

    import numpy as np
    import soundfile as sf
    import torch
    import nemo.collections.asr as nemo_asr
    from nemo.core.connectors.save_restore_connector import SaveRestoreConnector

    for p in parquet_paths:
        check_split_safe(p)

    target_s = float(target_hours) * 3600.0
    staged: list[tuple[str, float, str, str]] = []
    total_s = 0.0
    skipped_overlap = 0

    shm_root = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
    with tempfile.TemporaryDirectory(prefix="v6_relabel_", dir=shm_root) as wav_tmp:
        for uid, dur_s, audio_bytes, orig_text in iter_parquet_items(parquet_paths):
            if total_s >= target_s:
                break
            sb = parse_mls_speaker_book(uid)
            if allowed_pairs is not None and (sb is None or sb not in allowed_pairs):
                skipped_overlap += 1
                continue
            pcm, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
            if sr != 16000:
                continue
            if pcm.ndim > 1:
                pcm = pcm.mean(axis=1).astype("float32")
            real_dur = float(len(pcm)) / 16000.0
            wpath = os.path.join(wav_tmp, f"{len(staged):06d}.wav")
            sf.write(wpath, pcm, 16000, subtype="PCM_16")
            staged.append((uid, real_dur, wpath, orig_text))
            total_s += real_dur

        # Sort longest-first for minimal GPU padding, keep exact uid mapping
        order = sorted(range(len(staged)), key=lambda i: (-staged[i][1], staged[i][0]))
        ordered_paths = [staged[i][2] for i in order]
        ordered_uids = [staged[i][0] for i in order]

        def _run_one(nemo_path: str, extracted_dir: str, lang: str) -> dict[str, str]:
            torch.set_grad_enabled(False)
            kw = {}
            if extracted_dir:
                conn = SaveRestoreConnector()
                conn.model_extracted_dir = extracted_dir
                kw["save_restore_connector"] = conn
            model = nemo_asr.models.ASRModel.restore_from(
                nemo_path, map_location=torch.device("cuda"), **kw,
            )
            model.freeze()
            model.eval()
            if hasattr(model, "preprocessor"):
                model.preprocessor.featurizer.dither = 0.0
                model.preprocessor.featurizer.pad_to = 0
            extra = {}
            if lang and getattr(model, "concat", False):
                extra["target_lang"] = lang
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                res = model.transcribe(ordered_paths, batch_size=batch_size, num_workers=0, verbose=False, **extra)
            if isinstance(res, tuple):
                res = res[0]
            hyps = {
                uid: (r.text if hasattr(r, "text") else str(r))
                for uid, r in zip(ordered_uids, res, strict=True)
            }
            del model
            gc.collect()
            torch.cuda.empty_cache()
            return hyps

        def _load_or_run(cache_name: str, nemo_path: str, extracted_dir: str, lang: str) -> dict[str, str]:
            os.makedirs(out_dir, exist_ok=True)
            cpath = os.path.join(out_dir, cache_name)
            if os.path.exists(cpath):
                cached: dict[str, str] = {}
                with open(cpath, encoding="utf-8") as cf:
                    for line in cf:
                        if line.strip():
                            rec = json.loads(line)
                            cached[str(rec["id"])] = str(rec["hyp"])
                if all(uid in cached for uid in ordered_uids):
                    return cached
            hyps = _run_one(nemo_path, extracted_dir, lang)
            tmp_c = cpath + ".tmp"
            with open(tmp_c, "w", encoding="utf-8") as cf:
                for uid in ordered_uids:
                    cf.write(json.dumps({"id": uid, "hyp": hyps[uid]}, ensure_ascii=False) + "\n")
            os.replace(tmp_c, cpath)
            return hyps

        hyps_a = _load_or_run(f"hyps_a_{teacher_a_id}.jsonl", model_a, extracted_a, lang_a)
        hyps_b = _load_or_run(f"hyps_b_{teacher_b_id}.jsonl", model_b, extracted_b, lang_b)

    items = [(uid, dur, b"", orig) for uid, dur, _, orig in staged]
    manifest = run_consensus_pilot(
        items,
        lambda uid, _: hyps_a[uid],
        lambda uid, _: hyps_b[uid],
        out_dir,
        teacher_a_id=teacher_a_id,
        teacher_b_id=teacher_b_id,
        target_hours=1e9,
        max_disagree_wer=max_disagree_wer,
        min_words=min_words,
        source_meta={
            "parquets": [os.path.basename(p) for p in parquet_paths],
            "skipped_overlap_pre_stage": skipped_overlap,
            "staged_hours": round(total_s / 3600.0, 4),
        },
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_stage = sub.add_parser("stage-mls", help="Stage overlap-audited 16 kHz WAVs + index.json")
    sp_stage.add_argument("--parquets", nargs="+", required=True)
    sp_stage.add_argument("--out", required=True)
    sp_stage.add_argument("--allowed-pairs", default="")
    sp_stage.add_argument("--target-hours", type=float, default=10.0)

    sp_nemo = sub.add_parser("run-nemo-gpu", help="Run in-memory 2-teacher NeMo GPU consensus directly on parquets")
    sp_nemo.add_argument("--parquets", nargs="*", default=[])
    sp_nemo.add_argument("--parquets-dir", default="")
    sp_nemo.add_argument("--start-shard", type=int, default=0)
    sp_nemo.add_argument("--max-shards", type=int, default=32)
    sp_nemo.add_argument("--out", required=True)
    sp_nemo.add_argument("--model-a", required=True)
    sp_nemo.add_argument("--extracted-a", default="")
    sp_nemo.add_argument("--teacher-a", default="parakeet-unified-en-0.6b")
    sp_nemo.add_argument("--lang-a", default="")
    sp_nemo.add_argument("--model-b", required=True)
    sp_nemo.add_argument("--extracted-b", default="")
    sp_nemo.add_argument("--teacher-b", default="nemotron-labs-unified-asr-0.6b")
    sp_nemo.add_argument("--lang-b", default="en")
    sp_nemo.add_argument("--allowed-pairs", default="")
    sp_nemo.add_argument("--target-hours", type=float, default=10.0)
    sp_nemo.add_argument("--batch-size", type=int, default=16)
    sp_nemo.add_argument("--max-disagree-wer", type=float, default=0.0)
    sp_nemo.add_argument("--min-words", type=int, default=2)

    sp_merge = sub.add_parser("merge", help="Merge two teacher hyp.jsonl files into consensus LabelMap")
    sp_merge.add_argument("--index", required=True)
    sp_merge.add_argument("--hyp-a", required=True)
    sp_merge.add_argument("--hyp-b", required=True)
    sp_merge.add_argument("--teacher-a", required=True)
    sp_merge.add_argument("--teacher-b", required=True)
    sp_merge.add_argument("--out", required=True)
    sp_merge.add_argument("--max-disagree-wer", type=float, default=0.0)
    sp_merge.add_argument("--min-words", type=int, default=2)

    sp_run = sub.add_parser("run", help="Run pure-Rust ultra-teacher consensus directly on parquets")
    sp_run.add_argument("--parquets", nargs="+", required=True)
    sp_run.add_argument("--out", required=True)
    sp_run.add_argument("--teacher-a", default="musci-qwen3-asr")
    sp_run.add_argument("--teacher-b", default="thewhisper-large-v3-turbo")
    sp_run.add_argument("--ultra-teacher-bin", required=True)
    sp_run.add_argument("--models-dir", default="/mnt/xbabe3-external/jsr/teacher-models")
    sp_run.add_argument("--allowed-pairs", default="")
    sp_run.add_argument("--target-hours", type=float, default=10.0)
    sp_run.add_argument("--max-disagree-wer", type=float, default=0.0)
    sp_run.add_argument("--threads", type=int, default=8)

    a = ap.parse_args()
    if a.cmd == "stage-mls":
        allowed = load_allowed_pairs(a.allowed_pairs) if a.allowed_pairs else None
        print(json.dumps(stage_mls_pilot(a.parquets, a.out, allowed_pairs=allowed, target_hours=a.target_hours), indent=1))
    elif a.cmd == "run-nemo-gpu":
        allowed = load_allowed_pairs(a.allowed_pairs) if a.allowed_pairs else None
        pqs = list(a.parquets)
        if a.parquets_dir:
            all_pqs = sorted(
                os.path.join(a.parquets_dir, fn)
                for fn in os.listdir(a.parquets_dir)
                if fn.endswith(".parquet") and fn.startswith("train-")
            )
            pqs.extend(all_pqs[a.start_shard : a.start_shard + a.max_shards])
        if not pqs:
            ap.error("pass --parquets or --parquets-dir")
        print(json.dumps(run_nemo_gpu_pilot(
            pqs,
            a.out,
            model_a=a.model_a,
            extracted_a=a.extracted_a,
            teacher_a_id=a.teacher_a,
            lang_a=a.lang_a,
            model_b=a.model_b,
            extracted_b=a.extracted_b,
            teacher_b_id=a.teacher_b,
            lang_b=a.lang_b,
            allowed_pairs=allowed,
            target_hours=a.target_hours,
            batch_size=a.batch_size,
            max_disagree_wer=a.max_disagree_wer,
            min_words=a.min_words,
        ), indent=1))
    elif a.cmd == "merge":
        print(json.dumps(merge_teacher_hyp_jsonl(
            a.index, a.hyp_a, a.hyp_b, a.out,
            teacher_a_id=a.teacher_a, teacher_b_id=a.teacher_b,
            max_disagree_wer=a.max_disagree_wer, min_words=a.min_words,
        ), indent=1))
    else:
        for p in a.parquets:
            check_split_safe(p)
        allowed = load_allowed_pairs(a.allowed_pairs) if a.allowed_pairs else None
        scratch_dir = os.path.join(a.out, "_scratch")
        fn_a = make_ultra_teacher_runner(a.ultra_teacher_bin, a.teacher_a, a.models_dir, scratch_dir, a.threads)
        fn_b = make_ultra_teacher_runner(a.ultra_teacher_bin, a.teacher_b, a.models_dir, scratch_dir, a.threads)
        manifest = run_consensus_pilot(
            iter_parquet_items(a.parquets),
            fn_a,
            fn_b,
            a.out,
            teacher_a_id=a.teacher_a,
            teacher_b_id=a.teacher_b,
            target_hours=a.target_hours,
            max_disagree_wer=a.max_disagree_wer,
            allowed_pairs=allowed,
            source_meta={"parquets": [os.path.basename(p) for p in a.parquets]},
        )
        print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
