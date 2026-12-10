"""Unit tests for ARPA-X (`python/ultra/phonetics/`) including Stage L1, lattices, and compositional head."""
from __future__ import annotations

import itertools
import json
import os
import random
import subprocess
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from phonetics import arpax as A  # noqa: E402
from phonetics import arpax_rules as R  # noqa: E402
from phonetics import build_labels_v2 as B  # noqa: E402
from phonetics import lattice_ctc as L  # noqa: E402
from phonetics.head import CompositionalArpaxHead, arpax_ctc_loss_sum  # noqa: E402


def _cmudict():
    try:
        import cmudict
    except ImportError:
        return None
    return {w.upper(): prons for w, prons in cmudict.dict().items()}


def _ctc_textbook(logp: np.ndarray, target: list[int], blank: int = 0) -> float:
    """Plain CTC forward score of one label string (independent of lattice_ctc)."""
    ext = [blank]
    for t in target:
        ext += [t, blank]
    S, T = len(ext), logp.shape[0]
    a = np.full(S, -np.inf)
    a[0] = logp[0, blank]
    if S > 1:
        a[1] = logp[0, ext[1]]
    for t in range(1, T):
        n = np.full(S, -np.inf)
        for s in range(S):
            v = a[s]
            if s >= 1:
                v = np.logaddexp(v, a[s - 1])
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2]:
                v = np.logaddexp(v, a[s - 2])
            n[s] = v + logp[t, ext[s]]
        a = n
    return float(np.logaddexp(a[-1], a[-2]) if S > 1 else a[-1])


def _rand_logp(rng, T, V):
    x = rng.normal(size=(T, V))
    return x - np.logaddexp.reduce(x, axis=1, keepdims=True)


def test_composite_names_round_trip():
    for name in A.composite_universe():
        seg, st, rel, pos = A.parse_composite(name)
        assert A.composite_name(seg, st, rel, pos) == name
    assert len(set(A.composite_universe())) == len(A.composite_universe())
    assert len(A.SEGMENTS) == 49 and len(A.V1_PHONES) == 70


def test_factor_matrix_separates_every_composite():
    vocab = [A.BLANK] + A.composite_universe()
    names, rows = A.factor_matrix(vocab)
    assert len(rows) == len(vocab) and len({tuple(r) for r in rows}) == len(vocab)
    assert len(names) < 80 and all(0 <= i < len(names) for r in rows for i in r)


def test_examples():
    assert A.word_composites("M AE1 N".split()) == ["M.OB", "AE1.I", "N.CE"]
    assert A.word_composites("S P IH1 N".split()) == ["S.OB", "P.OB", "IH1.I", "N.CE"]
    assert A.word_composites("P AH0 T EY1 T OW0".split()) == [
        "P^h.OB", "AX.I", "T^h.OI", "EY1.I", "T.OI", "OW0.E",
    ]
    assert A.word_composites(["AH0"]) == ["AX.S"]
    assert A.to_v1("EN.E") == ("AH0", "N") and A.to_v1("T^h.OB") == ("T",) and A.to_v1("AXR.E") == ("ER0",)


def test_distance_is_a_sane_metric():
    segs = list(A.SEGMENTS)
    for a, b in itertools.product(segs, segs):
        d = A.seg_distance(a, b)
        assert 0.0 <= d <= 1.0 and (d == 0.0) == (a == b)
        assert abs(d - A.seg_distance(b, a)) < 1e-12
    assert A.seg_distance("AE", "EH") < A.seg_distance("AE", "IY")
    assert A.seg_distance("T", "D") < A.seg_distance("T", "M")


def test_structural_labels_are_lossless():
    d = _cmudict()
    if d is None:
        d = {
            "WATER": [["W", "AO1", "T", "ER0"]],
            "BUTTON": [["B", "AH1", "T", "AH0", "N"]],
            "STRENGTHS": [["S", "T", "R", "EH1", "NG", "K", "TH", "S"]],
            "PHOTOGRAPHY": [["F", "AH0", "T", "AA1", "G", "R", "AH0", "F", "IY0"]],
            "EXTRAORDINARY": [["IH0", "K", "S", "T", "R", "AO1", "R", "D", "AH0", "N", "EH2", "R", "IY0"]],
            "LITTLE": [["L", "IH1", "T", "AH0", "L"]],
            "A": [["AH0"], ["EY1"]],
            "WINTER": [["W", "IH1", "N", "T", "ER0"]],
            "RHYTHM": [["R", "IH1", "DH", "AH0", "M"]],
            "CHURCH": [["CH", "ER1", "CH"]],
            "JUDGE": [["JH", "AH1", "JH"]],
            "MEASURE": [["M", "EH1", "ZH", "ER0"]],
        }
        min_prons = 12
    else:
        min_prons = 130000
    uni = set(A.composite_universe())
    n = 0
    for w, prons in d.items():
        for p in prons:
            segs = A.syllabify(p)
            assert [s.canon for s in segs] == p, (w, p)
            names = [s.name for s in segs]
            assert set(names) <= uni, (w, names)
            assert [x for nm in names for x in A.to_v1(nm)] == p, (w, p)
            n += 1
    assert n >= min_prons


def test_rule_examples():
    lex = {
        "BUTTON": [["B", "AH1", "T", "AH0", "N"]],
        "WATER": [["W", "AO1", "T", "ER0"]],
        "WINTER": [["W", "IH1", "N", "T", "ER0"]],
        "AND": [["AE1", "N", "D"], ["AH0", "N", "D"]],
        "IN": [["IH1", "N"], ["IH0", "N"]],
        "AN": [["AE1", "N"], ["AH0", "N"]],
        "LAST": [["L", "AE1", "S", "T"]],
        "NIGHT": [["N", "AY1", "T"]],
        "DID": [["D", "IH1", "D"]],
        "YOU": [["Y", "UW1"]],
        "FAMILY": [["F", "AE1", "M", "AH0", "L", "IY0"]],
    }
    s0 = lambda words: R.surface_strings(R.build_lattice(words, lex), "S0")  # noqa: E731
    assert ("B", "AH", "Q", "EN") in s0(["BUTTON"])
    assert ("W", "AO", "DX", "AXR") in s0(["WATER"])
    assert ("W", "IH", "NX", "AXR") in s0(["WINTER"])
    assert ("L", "AE", "S", "N", "AY", "T") in s0(["LAST", "NIGHT"])
    assert ("D", "IH", "JH", "AX") in s0(["DID", "YOU"])
    assert ("F", "AE", "M", "L", "IY") in s0(["FAMILY"])
    assert ("B", "AH", "T", "AX", "N") in s0(["BUTTON"])
    assert ("EN",) in s0(["AND"]) & s0(["IN"])
    assert not ({("AE", "N", "D")} & s0(["IN"]))


def test_lattice_ctc_matches_textbook_on_a_string():
    rng = np.random.default_rng(0)
    names = ["<blank>", "a", "b", "c"]
    vocab = {n: i for i, n in enumerate(names)}
    for target in (["a"], ["a", "b"], ["a", "a", "b"], ["c", "c", "c"]):
        lat = R.Lattice(
            len(target) + 1, 0, len(target),
            [R.Arc(i, i + 1, (t,), 0.0, "canon", 0) for i, t in enumerate(target)],
        )
        logp = _rand_logp(rng, 9, 4)
        got = L.forward_score(logp, L.compile_lattice(lat, vocab))
        want = _ctc_textbook(logp, [vocab[t] for t in target])
        assert abs(got - want) < 1e-9, (target, got, want)


def test_lattice_ctc_matches_brute_force_on_random_lattices():
    rng = np.random.default_rng(1)
    pyr = random.Random(1)
    names = ["<blank>", "a", "b", "c", "d"]
    vocab = {n: i for i, n in enumerate(names)}
    for trial in range(40):
        n_nodes = pyr.randint(3, 6)
        arcs = []
        for u in range(n_nodes - 1):
            arcs.append(R.Arc(u, u + 1, (pyr.choice(names[1:]),), 0.0, "canon", 0))
            for _ in range(pyr.randint(0, 2)):
                v = pyr.randint(u + 1, min(n_nodes - 1, u + 2))
                k = pyr.choice([0, 1, 1, 2])
                toks = tuple(pyr.choice(names[1:]) for _ in range(k))
                arcs.append(R.Arc(u, v, toks, pyr.uniform(-1.5, 0.5), "x", 0))
        lat = R.Lattice(n_nodes, 0, n_nodes - 1, arcs)
        logp = _rand_logp(rng, pyr.randint(6, 10), 5)
        compiled = L.compile_lattice(lat, vocab)
        got = L.forward_score(logp, compiled)
        out = lat.out()
        total = -np.inf
        stack: list[tuple[int, tuple[str, ...], float]] = [(0, (), 0.0)]
        while stack:
            u, toks, w = stack.pop()
            if u == lat.final:
                total = np.logaddexp(total, w + _ctc_textbook(logp, [vocab[t] for t in toks]))
                continue
            for a in out.get(u, ()):
                stack.append((a.dst, toks + a.tokens, w + a.logw))
        assert abs(got - total) < 1e-8, (trial, got, total)
        score, path = L.viterbi(logp, compiled)
        assert score <= got + 1e-9
        toks = tuple(d["token"] for d in L.decode_path(path, compiled))
        assert toks in lat.strings()


def test_selection_and_word_agreement_on_synthetic_posteriors():
    lex = {"WATER": [["W", "AO1", "T", "ER0"]], "MAN": [["M", "AE1", "N"]], "MEN": [["M", "EH1", "N"]]}
    said = ["W.OB", "AO1.I", "DX.OI", "AXR.E", "M.OB", "AE1.I", "N.CE"]
    names = ["<blank>"] + sorted(set(A.composite_universe()))
    vocab = {n: i for i, n in enumerate(names)}
    rng = np.random.default_rng(2)
    frames = []
    for t in said:
        frames += [vocab[t]] * 3 + [0]
    x = rng.normal(scale=0.3, size=(len(frames), len(names)))
    x[np.arange(len(frames)), frames] += 6.0
    logp = x - np.logaddexp.reduce(x, axis=1, keepdims=True)
    right = L.compile_lattice(R.build_lattice(["WATER", "MAN"], lex), vocab)
    wrong = L.compile_lattice(R.build_lattice(["WATER", "MEN"], lex), vocab)
    _, path = L.viterbi(logp, right)
    chosen = [d["token"] for d in L.decode_path(path, right)]
    assert chosen == said
    assert [d["rule"] for d in L.decode_path(path, right)][2] == "flap"
    assert L.forward_score(logp, right) > L.forward_score(logp, wrong) + 5.0
    _, wpath = L.viterbi(logp, wrong)
    ag_right = L.word_agreement(logp, path, right, 2)
    ag_wrong = L.word_agreement(logp, wpath, wrong, 2)
    assert ag_right[1] > -0.5 and ag_wrong[1] < ag_right[1] - 1.0
    assert abs(ag_right[0] - ag_wrong[0]) < 0.5


def _phones_fixture(path, *, long_utt: bool = False):
    from fractions import Fraction
    speeds = (0.9, 1.0, 1.1)
    ratios = [(Fraction(s).limit_denominator(100).numerator, Fraction(s).limit_denominator(100).denominator)
              for s in speeds]
    offset_ms = 70_000 if long_utt else 0
    utts = {
        "19-198-0001": [
            ("DH", 310 + offset_ms, 370 + offset_ms, 0),
            ("AH0", 370 + offset_ms, 450 + offset_ms, 0),
            ("M", 450 + offset_ms, 520 + offset_ms, 1),
            ("AE1", 520 + offset_ms, 700 + offset_ms, 1),
            ("N", 700 + offset_ms, 780 + offset_ms, 1),
            ("W", 900 + offset_ms, 960 + offset_ms, 2),
            ("EH1", 960 + offset_ms, 1080 + offset_ms, 2),
            ("N", 1080 + offset_ms, 1150 + offset_ms, 2),
            ("T", 1150 + offset_ms, 1210 + offset_ms, 2),
        ],
        "19-198-0002": [
            ("spn", 200, 700, 0),
            ("W", 1100, 1180, 1),
            ("AO1", 1180, 1330, 1),
            ("T", 1330, 1380, 1),
            ("ER0", 1380, 1500, 1),
        ],
    }
    uids = sorted(utts)
    names = [x[0] for u in uids for x in utts[u]]
    inv = sorted(set(names))
    ms = np.array([(x[1], x[2]) for u in uids for x in utts[u]], np.int64)
    off = np.cumsum([0] + [len(utts[u]) for u in uids])

    def ef(t, num, den):
        x = t * den - 25 * num
        return np.maximum(0, -((-x) // (40 * num)))

    ms_dtype = np.uint32 if long_utt else np.uint16
    np.savez(
        path,
        schema=np.array("ultra.mfa-phones/v1"),
        speeds=np.array(speeds),
        speed_num_den=np.array(ratios, np.int64),
        frame_rule=np.array("frame = max(0, ceil((tau_ms * den / num - 25) / 40)), speed = num / den"),
        uids=np.array([u.encode() for u in uids]),
        phone_offsets=off,
        phone_inventory=np.array(inv),
        phone_id=np.array([inv.index(n) for n in names], np.uint8),
        phone_start_ms=ms[:, 0].astype(ms_dtype),
        phone_end_ms=ms[:, 1].astype(ms_dtype),
        phone_word=np.array([x[3] for u in uids for x in utts[u]], np.int32),
        phone_end_frame=np.stack([ef(ms[:, 1], n, d) for n, d in ratios], 1).astype(ms_dtype),
    )


def test_build_labels_v2_and_reader(tmp_path):
    src = str(tmp_path / "mfa_phones_fix_v1.npz")
    _phones_fixture(src, long_utt=True)
    rep = B.build(src, str(tmp_path), "fix")
    out_path = str(tmp_path / "phone_labels_fix_v2.npz")
    with np.load(out_path, allow_pickle=False) as z:
        inv = [str(x) for x in z["inventory"]]
        off = z["tok_offsets"]
        u0 = [inv[i] for i in z["tok_id"][off[0]:off[1]]]
        u1 = [inv[i] for i in z["tok_id"][off[1]:off[2]]]
        assert u0 == ["DH.OB", "AX.E", "M.OB", "AE1.I", "N.CE", "SP", "W.OB", "EH1.I", "N.CE", "T.CE"]
        assert u1 == ["SPN", "SIL", "W.OB", "AO1.I", "T.OI", "AXR.E"]
        assert z["tok_start_ms"].dtype == np.uint32
        assert z["tok_end_ms"].dtype == np.uint32
        assert z["tok_canon"].dtype == np.uint16
        sp = off[0] + 5
        # Verifies >65.5 s timestamps do NOT wrap around uint16
        assert int(z["tok_start_ms"][sp]) == 70_780
        assert int(z["tok_end_ms"][sp]) == 70_900
        assert int(z["tok_canon"][sp]) == B.PAUSE_CANON_SENTINEL
    assert rep["tokens"] == 16 and rep["source_phones"] == 14
    assert rep["events"] == {"SIL": 1, "SP": 1, "SPN": 1}

    reader = B.PhoneLabelsV2(out_path)
    assert len(reader) == 2
    assert reader.vocab[0] == A.BLANK
    ids = reader.get_ids("19-198-0001")
    assert ids is not None and len(ids) == 10
    assert [reader.vocab[int(i)] for i in ids] == u0
    assert reader.get_ids("missing-uid") is None


def test_compositional_head_folding_and_repeat_ctc():
    torch.manual_seed(0)
    vocab = [A.BLANK] + A.composite_universe()
    head = CompositionalArpaxHead(d_in=32, vocab=vocab, d_hid=24, use_residual=True)
    with torch.no_grad():
        head.residual.normal_(std=0.01)
    x = torch.randn(2, 12, 32)
    out_factored = head(x)

    sd = head.export_folded_state_dict()
    h = torch.nn.functional.layer_norm(
        torch.nn.functional.silu(torch.nn.functional.linear(x, sd["fc1.weight"], sd["fc1.bias"])),
        (24,),
        sd["norm.weight"],
        sd["norm.bias"],
    )
    out_folded = torch.nn.functional.linear(h, sd["fc2.weight"], sd["fc2.bias"])
    assert torch.max(torch.abs(out_factored - out_folded)).item() < 1e-5

    # Repeat-aware CTC feasibility: [1, 1, 2] needs U + R = 3 + 1 = 4 frames
    assert B.ctc_min_frames([1, 1, 2]) == 4
    assert not B.ctc_feasible([1, 1, 2], 3)
    assert B.ctc_feasible([1, 1, 2], 4)

    # Zero-support batch must still yield finite 0 loss with live grad_fn for DDP
    x_req = torch.randn(2, 3, 32, requires_grad=True)
    logits = head(x_req)
    enc_lens = torch.tensor([3, 3])
    # Utt 0 infeasible (needs 4 frames > 3); Utt 1 missing (None)
    loss_zero, n_tok = arpax_ctc_loss_sum(logits, enc_lens, [torch.tensor([1, 1, 2]), None])
    assert n_tok == 0 and float(loss_zero) == 0.0 and loss_zero.requires_grad
    loss_zero.backward()
    assert x_req.grad is not None and torch.isfinite(x_req.grad).all()

    # Valid batch produces positive finite loss and exact token count
    x_req2 = torch.randn(2, 10, 32, requires_grad=True)
    logits2 = head(x_req2)
    loss_ok, n_tok2 = arpax_ctc_loss_sum(
        logits2,
        torch.tensor([10, 10]),
        [torch.tensor([1, 1, 2]), torch.tensor([3, 4])],
    )
    assert n_tok2 == 5 and float(loss_ok) > 0.0
    loss_ok.backward()
    assert x_req2.grad is not None and torch.isfinite(x_req2.grad).all()


def test_coverage_phon_end_to_end(tmp_path):
    (tmp_path / "lex.txt").write_text(
        "BOSWELL  B AA1 Z W EH2 L\nBOZZLE  B AA1 Z AH0 L\nBOTTLE  B AA1 T AH0 L\n"
        "THE  DH AH0\nSAW  S AO1\nI  AY1\n",
        encoding="utf-8",
    )
    (tmp_path / "train.txt").write_text("i saw the the the\n" * 200 + "bottle\n", encoding="utf-8")
    (tmp_path / "nbest.jsonl").write_text(
        json.dumps({"uid": "u1", "ref": "I SAW BOZZLE", "nbest": [[0, 0, "I SAW BOSWELL"], [0, 0, "I SAW BOTTLE"]]})
        + "\n",
        encoding="utf-8",
    )
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "phonetics.coverage_phon",
            "--nbest",
            str(tmp_path / "nbest.jsonl"),
            "--train-text",
            str(tmp_path / "train.txt"),
            "--lexicon",
            str(tmp_path / "lex.txt"),
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=root,
    )
    res = json.loads(out.stdout)
    c = res["counts"]
    assert c["rare_sub_top1"] == 1 and c["absent"] == 1
    assert c.get("ref_within_phon1", 0) == 0 and c["ref_within_phon2"] == 1
