"""tools.qualify: the registered verdict, hardlink-safe bundles, and an end-to-end run with stand-ins."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest

from tools import qualify as q


def _d(delta, lower, upper):
    return {"delta": delta, "lower": lower, "upper": upper}


@pytest.mark.parametrize(
    ("s_half", "full", "want"),
    [
        (_d(-0.002, -0.003, -0.001), _d(-0.001, -0.002, -0.0005), "win"),
        # The H303 panel "winner": full DEV inside noise, S half significantly worse.
        (_d(0.0009, 0.0001, 0.0017), _d(-0.0001, -0.0007, 0.0005), "regression"),
        (_d(-0.001, -0.003, 0.001), _d(-0.001, -0.002, 0.0003), "no-win"),
        # A significant S-half gain that full DEV does not confirm is not a win.
        (_d(-0.002, -0.003, -0.001), _d(-0.0005, -0.0015, 0.0004), "no-win"),
        (_d(0.0, -0.001, 0.001), _d(0.001, 0.0002, 0.002), "regression"),
    ],
)
def test_verdict_follows_the_registered_rule(s_half, full, want):
    assert q.verdict(s_half, full) == want


def _bundle(root: Path) -> Path:
    b = root / "isosyll-model"
    (b / "final").mkdir(parents=True)
    (b / "lm").mkdir()
    for d in (b, b / "final"):
        for name in q.MODEL_FILES:
            (d / name).write_text(f"base {d.name} {name}")
    (b / "lm" / "live.ulm").write_text("lm")
    paths = [*q.MODEL_FILES, *[f"final/{n}" for n in q.MODEL_FILES], "lm/live.ulm"]
    (b / "MANIFEST").write_text("".join(f"{q.sha256_file(b / p)}  {p}\n" for p in paths))
    return b


def test_manifest_rewrite_never_writes_through_a_hardlink(tmp_path):
    base = _bundle(tmp_path)
    original = (base / "MANIFEST").read_bytes()
    cand = tmp_path / "cand"
    import shutil

    shutil.copytree(base, cand, copy_function=os.link)
    assert os.stat(cand / "MANIFEST").st_ino == os.stat(base / "MANIFEST").st_ino
    (cand / "final" / "arch.json").unlink()
    (cand / "final" / "arch.json").write_text("candidate arch")
    (cand / "final" / "extra.bin").write_text("new file")
    q.write_manifest(cand, base / "MANIFEST", "final")
    assert (base / "MANIFEST").read_bytes() == original, "the released MANIFEST must be untouched"
    lines = (cand / "MANIFEST").read_text().splitlines()
    assert any(line.endswith("  final/extra.bin") for line in lines)
    arch = next(line for line in lines if line.endswith("  final/arch.json"))
    assert arch.split()[0] == q.sha256_file(cand / "final" / "arch.json")


def test_manifest_rewrite_live_excludes_manifest_self(tmp_path):
    base = _bundle(tmp_path)
    original = (base / "MANIFEST").read_bytes()
    cand = tmp_path / "cand-live"
    import shutil

    shutil.copytree(base, cand, copy_function=os.link)
    (cand / "arch.json").unlink()
    (cand / "arch.json").write_text("candidate live arch")
    q.write_manifest(cand, base / "MANIFEST", "live")
    assert (base / "MANIFEST").read_bytes() == original
    lines = (cand / "MANIFEST").read_text().splitlines()
    assert not any(line.endswith("  MANIFEST") for line in lines)
    arch = next(line for line in lines if line.endswith("  arch.json"))
    assert arch.split()[0] == q.sha256_file(cand / "arch.json")


def test_manifest_refuses_a_bundle_missing_a_listed_file(tmp_path):
    base = _bundle(tmp_path)
    (base / "lm" / "live.ulm").unlink()
    with pytest.raises(q.QualifyError, match="lacks"):
        q.write_manifest(base, base / "MANIFEST", "live")


def _exe(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


FAKE_PREPARE = """
import sys, pathlib
a = sys.argv; out = pathlib.Path(a[a.index('--out') + 1]); out.mkdir(parents=True)
for n in ('arch.json', 'weights.int8.safetensors', 'mel_fbank.f32', 'bpe.model', 'tokens.txt'):
    (out / n).write_text('candidate ' + n)
"""

# Transcribes from the model's final/arch.json: the baseline says the reference, the candidate drops
# the last word of every utterance, so the candidate must lose.
FAKE_ISOSYLL = """
import json, sys, pathlib
a = sys.argv; model = pathlib.Path(a[a.index('--model') + 1]); files = a[a.index('--model') + 2:]
cand = (model / 'final' / 'arch.json').read_text().startswith('candidate')
refs = {}
for f in files:
    p = pathlib.Path(f)
    for line in (p.parent.parent / 'refs.jsonl').read_text().splitlines():
        r = json.loads(line); refs[r['uid']] = r['ref']
for f in files:
    ref = refs[pathlib.Path(f).stem]
    text = ' '.join(ref.split()[:-1]) if cand else ref
    print(json.dumps({'file': f, 'text': text, 'wall_s': 0.0}))
"""

# Minimal ultra.score-report/v1: word error counts per system, a delta with fixed-width bounds.
FAKE_SCORE = """
import json, sys
a, b = sys.argv[1], sys.argv[2]
def wer(p):
    rows = [json.loads(l) for l in open(p)]
    n = sum(len(r['ref'].split()) for r in rows)
    e = sum(abs(len(r['ref'].split()) - len(r['hyp'].split())) for r in rows)
    return e / n, len(rows)
wa, n = wer(a); wb, _ = wer(b)
d = wb - wa
print(json.dumps({'schema': 'ultra.score-report/v1',
  'system_a': {'utterances': n, 'pooled_wer': wa, 'macro_wer': wa},
  'system_b': {'utterances': n, 'pooled_wer': wb, 'macro_wer': wb},
  'comparison': {'macro_delta': {'delta': d, 'lower': d - 0.001, 'upper': d + 0.001}}}))
"""


def _set(root: Path, name: str, n: int) -> Path:
    d = root / name
    (d / "wav").mkdir(parents=True)
    rows = []
    for i in range(n):
        uid = f"{name}-{i}"
        (d / "wav" / f"{uid}.wav").write_bytes(b"\0" * (44 + 320 * (i + 1)))
        rows.append({"uid": uid, "speaker": i % 3, "subset": "dev-clean" if i % 2 else "dev-other",
                     "ref": "the quick brown fox jumps", "samples": 16000})
    (d / "refs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d


def test_end_to_end_regression_with_stand_ins(tmp_path):
    base = _bundle(tmp_path)
    original_manifest = (base / "MANIFEST").read_bytes()
    export = tmp_path / "export"
    export.mkdir()
    (export / "arch.json").write_text("{}")
    out = tmp_path / "out"
    argv = ["--mode", "final", "--export", str(export), "--baseline", str(base),
            "--isosyll", str(_exe(tmp_path / "isosyll", FAKE_ISOSYLL)),
            "--ultra-score", str(_exe(tmp_path / "ultra-score", FAKE_SCORE)),
            "--prepare", str(_exe(tmp_path / "prepare", FAKE_PREPARE)),
            "--set", f"s={_set(tmp_path, 's', 6)}", "--set", f"c={_set(tmp_path, 'c', 5)}",
            "--out", str(out), "--jobs", "3", "--cache", str(tmp_path / "cache")]
    assert q.main(argv) == 0
    res = json.loads((out / "qualify.json").read_text())
    assert res["verdict"] == "regression"
    assert res["sets"]["s"]["utterances"] == 6 and res["sets"]["full"]["utterances"] == 11
    assert res["sets"]["full"]["b_pooled"] > res["sets"]["full"]["a_pooled"] == 0
    assert (base / "MANIFEST").read_bytes() == original_manifest
    assert "**Verdict: regression**" in (out / "qualify.md").read_text()
    # The baseline decode is cached: a second run reuses it.
    assert len(list((tmp_path / "cache").glob("*.json"))) == 2
    assert sorted(p.name for p in out.iterdir()) == ["qualify.json", "qualify.md"]
    assert res["cpu_proxy"]["baseline_cached"] is False
    assert q.main(argv) == 0
    # A cached baseline's CPU was measured under other load: the ratio is labelled not comparable.
    again = json.loads((out / "qualify.json").read_text())
    assert again["cpu_proxy"]["baseline_cached"] is True
    assert "NOT comparable" in (out / "qualify.md").read_text()


def test_pinned_screen_is_abba_and_takes_the_median():
    calls = []
    cost = {"a": 10.0, "b": 10.5}

    def run(who):
        calls.append(who)
        return cost[who]

    scr = q.pinned_screen(run, 4)
    assert "".join(calls) == "ABBAABBA".lower()
    assert [x["order"] for x in scr["pairs"]] == ["AB", "BA", "AB", "BA"]
    assert scr["median_ratio"] == pytest.approx(1.05)


def test_pinned_screen_refuses_no_rounds_and_zero_baseline():
    with pytest.raises(q.QualifyError, match="at least 1"):
        q.pinned_screen(lambda who: 1.0, 0)
    with pytest.raises(q.QualifyError, match="no CPU time"):
        q.pinned_screen(lambda who: 0.0 if who == "a" else 1.0, 2)


def test_run_pinned_survives_a_child_flooding_stderr(tmp_path):
    # 1 MiB on stderr would fill a pipe and deadlock a parent blocked in wait4.
    loud = _exe(tmp_path / "loud", "import sys\nsys.stderr.write('x' * (1 << 20))\n")
    assert q.run_pinned(loud, tmp_path, "final", [], 0) >= 0


def test_pinned_screen_runs_one_process_per_run(tmp_path):
    base = _bundle(tmp_path)
    export = tmp_path / "export"
    export.mkdir()
    (export / "arch.json").write_text("{}")
    out = tmp_path / "out"
    argv = ["--mode", "final", "--export", str(export), "--baseline", str(base),
            "--isosyll", str(_exe(tmp_path / "isosyll", FAKE_ISOSYLL)),
            "--ultra-score", str(_exe(tmp_path / "ultra-score", FAKE_SCORE)),
            "--prepare", str(_exe(tmp_path / "prepare", FAKE_PREPARE)),
            "--set", f"s={_set(tmp_path, 's', 6)}", "--set", f"c={_set(tmp_path, 'c', 5)}",
            "--out", str(out), "--jobs", "2", "--cache", str(tmp_path / "cache"),
            "--pin-core", "0", "--pin-utts", "3", "--pin-rounds", "2"]
    assert q.main(argv) == 0
    pc = json.loads((out / "qualify.json").read_text())["pinned_cpu"]
    assert pc["core"] == 0 and pc["utterances"] == 3 and len(pc["pairs"]) == 2
    assert all(x["a"] > 0 and x["b"] > 0 for x in pc["pairs"])
    assert "Pinned single-core CPU screen" in (out / "qualify.md").read_text()


def test_refuses_without_both_halves(tmp_path):
    with pytest.raises(q.QualifyError, match="both required"):
        q.main(["--mode", "final", "--bundle", str(tmp_path), "--baseline", str(tmp_path),
                "--isosyll", "x", "--ultra-score", "y", "--set", f"s={tmp_path}", "--out", str(tmp_path / "o")])
