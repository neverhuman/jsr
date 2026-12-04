#!/usr/bin/env python3
"""Controlled 3-arm A/B benchmark: does feeding live acoustic ARPAbet phonemes from
`phone_head.safetensors` alongside `isosyll` BPE text improve LLM post-correction?

Arms (deterministic temperature=0.0):
  A. Raw `isosyll` live transcript (baseline)
  B. Text-Only LLM post-correction (receives only ASR text)
  C. Text + Live Acoustic Phonemes LLM post-correction (receives ASR text + /ARPAbet/)

Reports normalized WER, CER, exact-match %, improved/regressed counts, and side-by-side diffs.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def norm_words(s: str) -> list[str]:
    s = s.lower()
    s = re.sub(r"[^a-z0-9']+", " ", s)
    return [w.strip("'") for w in s.split() if w.strip("'")]


def edit_distance(a: list[str] | str, b: list[str] | str) -> int:
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if ai == b[j - 1] else 1))
            prev = cur
    return dp[m]


def run_isosyll_batch(
    isosyll_bin: str,
    model_dir: str,
    wav_paths: list[str],
    threads: int = 8,
) -> dict[str, dict[str, str]]:
    """Run `isosyll transcribe --mode live --json` over all WAVs in one invocation."""
    cmd = [
        isosyll_bin,
        "transcribe",
        "--mode",
        "live",
        "--json",
        "--model",
        model_dir,
        "--threads",
        str(threads),
        *wav_paths,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    out: dict[str, dict[str, str]] = {}
    for line in res.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        rec = json.loads(line)
        key = os.path.abspath(rec["file"])
        out[key] = {
            "text": rec.get("text", "").strip(),
            "phones": rec.get("phones", "").strip(),
        }
    return out


def clean_llm_output(raw: str) -> str:
    txt = raw.strip()
    # Strip markdown fences or surrounding quotes if the model added any.
    txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
    txt = re.sub(r"\s*```$", "", txt)
    txt = txt.strip().splitlines()[0].strip() if txt.strip() else ""
    for prefix in ("Corrected:", "Transcript:", "Output:", "Corrected transcript:"):
        if txt.lower().startswith(prefix.lower()):
            txt = txt[len(prefix) :].strip()
    if len(txt) >= 2 and txt[0] == txt[-1] and txt[0] in ('"', "'"):
        txt = txt[1:-1].strip()
    return txt


def call_ollama(
    endpoint: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float = 60.0,
) -> str:
    payload = json.dumps(
        {
            "model": model,
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 128},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return clean_llm_output(data["message"]["content"])


SYS_TEXT_ONLY = (
    "You are a precise speech-recognition post-processor. "
    "You receive a raw ASR transcript from a streaming speech recognizer. "
    "Fix genuine recognition errors (misheard words, homophones, split/merged words, proper nouns, "
    "or technical terms) while preserving exact wording whenever the transcript is already plausible. "
    "Do NOT paraphrase, do NOT add commentary, and do NOT change correct words. "
    "Output ONLY the corrected transcript on a single line."
)

SYS_TEXT_AND_PHONES = (
    "You are a precise speech-recognition post-processor. "
    "You receive TWO independent signals from the same audio:\n"
    "1) ASR_TEXT: the streaming BPE word hypothesis (biased toward common English words).\n"
    "2) ACOUSTIC_PHONES: frame-level ARPAbet phonemes decoded directly from the audio encoder "
    "WITHOUT a word language model.\n"
    "Compare ASR_TEXT against ACOUSTIC_PHONES. When ACOUSTIC_PHONES reveals that ASR_TEXT misheard "
    "a word, proper noun, technical term, compound word, or homophone, restore the word that "
    "matches the spoken ARPAbet phonemes and sentence context. "
    "When ASR_TEXT already matches ACOUSTIC_PHONES, keep it unchanged. "
    "Do NOT paraphrase or add commentary. Output ONLY the corrected transcript on a single line."
)


def score_arm(refs: list[str], hyps: list[str]) -> dict[str, float]:
    w_err = w_ref = c_err = c_ref = exact = 0
    for r, h in zip(refs, hyps, strict=True):
        rw, hw = norm_words(r), norm_words(h)
        w_err += edit_distance(rw, hw)
        w_ref += len(rw)
        rc, hc = " ".join(rw), " ".join(hw)
        c_err += edit_distance(rc, hc)
        c_ref += len(rc)
        if rw == hw:
            exact += 1
    n = max(1, len(refs))
    return {
        "wer_pct": 100.0 * w_err / max(1, w_ref),
        "cer_pct": 100.0 * c_err / max(1, c_ref),
        "exact_pct": 100.0 * exact / n,
        "word_errors": w_err,
        "ref_words": w_ref,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, help="TSV: utt_id<TAB>wav_path<TAB>ref_text")
    ap.add_argument("--isosyll-bin", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--llm-model", default="qwen2.5:7b")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()

    items: list[tuple[str, str, str]] = []
    for line in Path(a.manifest).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        uid, wav, ref = line.split("\t", 2)
        items.append((uid, os.path.abspath(wav), ref.strip()))

    t0 = time.time()
    asr_map = run_isosyll_batch(a.isosyll_bin, a.model_dir, [w for _, w, _ in items], a.threads)
    print(f"[eval_llm] Decoded {len(items)} WAVs with isosyll+phone_head in {time.time()-t0:.2f}s", flush=True)

    rows = []
    refs, raw_hyps, text_hyps, phone_hyps = [], [], [], []
    for idx, (uid, wav, ref) in enumerate(items, 1):
        rec = asr_map[wav]
        asr_text = rec["text"]
        phones = rec["phones"]

        hyp_text = call_ollama(
            a.ollama_url,
            a.llm_model,
            SYS_TEXT_ONLY,
            f"ASR_TEXT: {asr_text}",
        )
        hyp_phone = call_ollama(
            a.ollama_url,
            a.llm_model,
            SYS_TEXT_AND_PHONES,
            f"ASR_TEXT: {asr_text}\nACOUSTIC_PHONES: /{phones}/",
        )

        rw = norm_words(ref)
        e_raw = edit_distance(rw, norm_words(asr_text))
        e_txt = edit_distance(rw, norm_words(hyp_text))
        e_phn = edit_distance(rw, norm_words(hyp_phone))

        refs.append(ref)
        raw_hyps.append(asr_text)
        text_hyps.append(hyp_text)
        phone_hyps.append(hyp_phone)

        rows.append(
            {
                "id": uid,
                "ref": ref,
                "raw_asr": asr_text,
                "phones": phones,
                "llm_text_only": hyp_text,
                "llm_text_and_phones": hyp_phone,
                "err_raw": e_raw,
                "err_text_only": e_txt,
                "err_text_and_phones": e_phn,
            }
        )
        if e_raw != e_phn or e_txt != e_phn or idx <= 5:
            print(
                f"  [{idx:02d}/{len(items)}] {uid}: raw_err={e_raw} txt_err={e_txt} phn_err={e_phn}\n"
                f"    REF : {ref}\n"
                f"    RAW : {asr_text}\n"
                f"    PHN : /{phones}/\n"
                f"    TXT : {hyp_text}\n"
                f"    T+P : {hyp_phone}",
                flush=True,
            )

    s_raw = score_arm(refs, raw_hyps)
    s_txt = score_arm(refs, text_hyps)
    s_phn = score_arm(refs, phone_hyps)

    txt_improved = sum(1 for r in rows if r["err_text_only"] < r["err_raw"])
    txt_regressed = sum(1 for r in rows if r["err_text_only"] > r["err_raw"])
    phn_improved = sum(1 for r in rows if r["err_text_and_phones"] < r["err_raw"])
    phn_regressed = sum(1 for r in rows if r["err_text_and_phones"] > r["err_raw"])
    phn_beats_txt = sum(1 for r in rows if r["err_text_and_phones"] < r["err_text_only"])
    txt_beats_phn = sum(1 for r in rows if r["err_text_only"] < r["err_text_and_phones"])

    summary = {
        "llm_model": a.llm_model,
        "num_utts": len(rows),
        "raw_isosyll": s_raw,
        "llm_text_only": {**s_txt, "improved_vs_raw": txt_improved, "regressed_vs_raw": txt_regressed},
        "llm_text_and_phones": {
            **s_phn,
            "improved_vs_raw": phn_improved,
            "regressed_vs_raw": phn_regressed,
            "wins_vs_text_only": phn_beats_txt,
            "losses_vs_text_only": txt_beats_phn,
        },
        "wer_delta_text_vs_raw": round(s_txt["wer_pct"] - s_raw["wer_pct"], 3),
        "wer_delta_phones_vs_raw": round(s_phn["wer_pct"] - s_raw["wer_pct"], 3),
        "wer_delta_phones_vs_text": round(s_phn["wer_pct"] - s_txt["wer_pct"], 3),
    }

    os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
    Path(a.out_json).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")

    print("\n=== CONTROLLED 3-ARM LLM POST-CORRECTION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
