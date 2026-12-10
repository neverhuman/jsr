#!/usr/bin/env python3
"""Stage 0 for phonetic candidate repair: deletion-neighbourhood PhoneIndex & rare-word ceiling."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict

from phonetics.arpax import phon_distance, split_stress

_PUNCT = re.compile(r"[^a-z0-9' ]+")


def normalise(s: str) -> list[str]:
    return [w.upper() for w in _PUNCT.sub(" ", s.lower()).split()]


def align(r: list[str], h: list[str]):
    """(kind, ref_word, hyp_word, ref_index), kind in C/S/D/I: H75 anatomy alignment."""
    n, m = len(r), len(h)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j - 1] + (r[i - 1] != h[j - 1]), d[i - 1][j] + 1, d[i][j - 1] + 1)
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (r[i - 1] != h[j - 1]):
            ops.append(("C" if r[i - 1] == h[j - 1] else "S", r[i - 1], h[j - 1], i - 1))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("D", r[i - 1], None, i - 1))
            i -= 1
        else:
            ops.append(("I", None, h[j - 1], i))
            j -= 1
    return ops[::-1]


def load_lexicon(path: str) -> dict[str, list[tuple[str, ...]]]:
    lex: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip() or line.startswith(";;;"):
                continue
            parts = line.split()
            w = re.sub(r"\(\d+\)$", "", parts[0]).upper()
            p = tuple(split_stress(x)[0] for x in parts[1:])
            if p and p not in lex[w]:
                lex[w].append(p)
    return lex


def unit_dist(a: tuple[str, ...], b: tuple[str, ...], cap: int) -> int:
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        if min(cur) > cap:
            return cap + 1
        prev = cur
    return prev[-1]


class PhoneIndex:
    """Deletion-neighbourhood index over stress-stripped pronunciations."""

    def __init__(self, lex: dict[str, list[tuple[str, ...]]], vocab: set[str]):
        self.lex = lex
        self.keys: dict[tuple[str, ...], set[str]] = defaultdict(set)
        for w in vocab:
            for p in lex.get(w, ()):
                for k in self._dels(p, 2):
                    self.keys[k].add(w)

    @staticmethod
    def _dels(p: tuple[str, ...], depth: int) -> set[tuple[str, ...]]:
        out, frontier = {p}, {p}
        for _ in range(depth):
            frontier = {q[:i] + q[i + 1:] for q in frontier for i in range(len(q))}
            out |= frontier
        return out

    def neighbours(self, word: str, cap: int) -> dict[str, int]:
        """{candidate word: smallest unit phoneme distance <= cap} over all variant pairs."""
        res: dict[str, int] = {}
        for p in self.lex.get(word, ()):
            cands: set[str] = set()
            for k in self._dels(p, cap):
                cands |= self.keys.get(k, set())
            for c in cands:
                if c == word:
                    continue
                d = min(unit_dist(p, q, cap) for q in self.lex[c])
                if d <= cap and d < res.get(c, cap + 1):
                    res[c] = d
        return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--nbest", required=True)
    ap.add_argument("--routes", default="")
    ap.add_argument("--route-key", default="30")
    ap.add_argument("--train-text", required=True)
    ap.add_argument("--lexicon", required=True)
    ap.add_argument("--rare", type=int, default=100)
    ap.add_argument("--wmax", type=float, default=1.0, help="feature-weighted distance bound")
    a = ap.parse_args()

    wc: Counter = Counter()
    with open(a.train_text, encoding="utf-8") as f:
        for ln in f:
            wc.update(normalise(ln))
    lex = load_lexicon(a.lexicon)
    rare_vocab = {w for w in wc if wc[w] < a.rare}
    cand_vocab = {w for w in lex if wc.get(w, 0) < a.rare}
    index = PhoneIndex(lex, cand_vocab)
    gate = None
    if a.routes:
        with open(a.routes, encoding="utf-8") as gf:
            g = json.load(gf)
        gate = set(g[a.route_key] if isinstance(g, dict) else g)

    st: Counter = Counter()
    sizes: dict[int | str, list[int]] = {1: [], 2: [], "w": []}
    with open(a.nbest, encoding="utf-8") as nf:
        for line in nf:
            r = json.loads(line)
            if gate is not None and r["uid"] not in gate:
                continue
            st["rows"] += 1
            ref = normalise(r["ref"])
            hyps = [normalise(str(c[2])) for c in r["nbest"]]
            good = set().union(*[{ri for k, _, _, ri in align(ref, h) if k == "C"} for h in hyps])
            for k, rw, hw, ri in align(ref, hyps[0]):
                if k != "S" or wc.get(rw, 0) >= a.rare:
                    continue
                st["rare_sub_top1"] += 1
                if ri in good:
                    st["in_list"] += 1
                    continue
                st["absent"] += 1
                st["absent_ref_in_train"] += int(rw in wc)
                if rw not in lex:
                    st["absent_ref_no_pron"] += 1
                if hw not in lex:
                    st["absent_hyp_no_pron"] += 1
                    continue
                nb = index.neighbours(hw, 2)
                n1 = {c for c, d in nb.items() if d <= 1}
                nw = {c for c in nb
                      if min(phon_distance(list(p), list(q)) for p in lex[hw] for q in lex[c]) <= a.wmax}
                sizes[1].append(len(n1))
                sizes[2].append(len(nb))
                sizes["w"].append(len(nw))
                st["ref_within_phon1"] += int(rw in n1)
                st["ref_within_phon2"] += int(rw in nb)
                st["ref_within_weighted"] += int(rw in nw)
                st["ref_is_homophone_of_top1"] += int(rw in lex and any(p in lex[hw] for p in lex[rw]))
    mean = lambda v: round(sum(v) / max(1, len(v)), 1)  # noqa: E731
    print(json.dumps({
        "counts": dict(st),
        "rare_vocab": len(rare_vocab),
        "candidate_vocab": len(cand_vocab),
        "neighbours_per_suspect": {
            "phon<=1": mean(sizes[1]),
            "phon<=2": mean(sizes[2]),
            f"weighted<={a.wmax}": mean(sizes["w"]),
        },
    }, indent=1))


if __name__ == "__main__":
    main()
