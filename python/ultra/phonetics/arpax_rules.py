"""ARPA-X pronunciation lattices: license every realization the transcript allows, then let the
acoustics choose (lattice-supervised CTC / forced scoring).

Pure Python, standard library only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from phonetics.arpax import (
    NUCLEI,
    REDUCED,
    STOPS,
    SYLLABIC,
    Seg,
    composite_name,
    parse_composite,
    syllabify,
)

WEAK_FORMS: dict[str, tuple[str, ...]] = {
    "A": ("AX",),
    "AN": ("AX N", "EN"),
    "AND": ("AX N D", "AX N", "EN D", "EN"),
    "THE": ("DH AX", "DH IY0"),
    "OF": ("AX V", "AX"),
    "TO": ("T AX", "T IX"),
    "FOR": ("F AXR",),
    "FROM": ("F R AX M", "F R EM"),
    "AT": ("AX T",),
    "AS": ("AX Z",),
    "IS": ("IX Z",),
    "WAS": ("W AX Z",),
    "ARE": ("AXR",),
    "WERE": ("W AXR",),
    "BEEN": ("B IX N",),
    "HAVE": ("HH AX V", "AX V"),
    "HAS": ("HH AX Z", "AX Z"),
    "HAD": ("HH AX D", "AX D"),
    "HE": ("HH IY0", "IY0"),
    "HIM": ("HH IX M", "IX M", "EM"),
    "HER": ("HH AXR", "AXR"),
    "HIS": ("HH IX Z", "IX Z"),
    "THEM": ("DH AX M", "AX M", "EM"),
    "THAT": ("DH AX T",),
    "THAN": ("DH AX N", "DH EN"),
    "THERE": ("DH AXR",),
    "CAN": ("K AX N", "K EN"),
    "COULD": ("K AX D",),
    "WOULD": ("W AX D", "AX D"),
    "SHOULD": ("SH AX D",),
    "WILL": ("W AX L", "W EL"),
    "YOU": ("Y AX", "Y UW0"),
    "YOUR": ("Y AXR",),
    "OR": ("AXR",),
    "BUT": ("B AX T",),
    "SOME": ("S AX M", "S EM"),
    "US": ("AX S",),
    "DO": ("D AX",),
    "DOES": ("D AX Z",),
    "IN": ("IX N", "EN"),
    "IT": ("IX T",),
    "AM": ("AX M", "EM"),
    "SHE": ("SH IY0",),
    "WE": ("W IY0",),
    "ME": ("M IY0",),
    "BE": ("B IY0",),
    "MY": ("M AY0",),
    "BY": ("B AY0",),
    "SO": ("S OW0",),
    "NOT": ("N AA0 T",),
}

DEFAULT_LOGW = {
    "canon": 0.0, "weak": 0.0, "flap": 0.0, "nasal_flap": 0.0, "glottal": 0.0, "unreleased": 0.0,
    "syllabic": 0.0, "h_voice": 0.0, "ing": -0.7, "palatal": 0.0, "nasal_place": -0.7,
    "dh_assim": -0.7, "q_onset": -0.7, "schwa_del": -1.0, "td_del": -1.0, "pause": 0.0,
    "pin_pen": -1.5, "cot_caught": -1.0, "r_drop": -1.5, "th_stop": -1.5,
}
CORE_RULES = frozenset(k for k in DEFAULT_LOGW if k not in ("pin_pen", "cot_caught", "r_drop", "th_stop"))
DIALECT_RULES = frozenset(("pin_pen", "cot_caught", "r_drop", "th_stop"))


@dataclass(frozen=True)
class Arc:
    src: int
    dst: int
    tokens: tuple[str, ...]   # 0 tokens = deletion (epsilon)
    logw: float
    rule: str
    word: int                 # index of the word the arc belongs to (-1 for a pause)


@dataclass
class Lattice:
    n_nodes: int
    start: int
    final: int
    arcs: list[Arc] = field(default_factory=list)
    words: list[str] = field(default_factory=list)

    def out(self) -> dict[int, list[Arc]]:
        o: dict[int, list[Arc]] = {}
        for a in self.arcs:
            o.setdefault(a.src, []).append(a)
        return o

    def n_paths(self) -> int:
        out, memo = self.out(), {self.final: 1}

        def f(u: int) -> int:
            if u not in memo:
                memo[u] = sum(f(a.dst) for a in out.get(u, ()))
            return memo[u]
        return f(self.start)

    def strings(self, limit: int = 100000) -> set[tuple[str, ...]]:
        """Distinct token strings (raises if the lattice has more than `limit` paths)."""
        if self.n_paths() > limit:
            raise ValueError(f"lattice has {self.n_paths()} paths > limit {limit}")
        out, res = self.out(), set()
        stack: list[tuple[int, tuple[str, ...]]] = [(self.start, ())]
        while stack:
            u, toks = stack.pop()
            if u == self.final:
                res.add(toks)
                continue
            for a in out.get(u, ()):
                stack.append((a.dst, toks + a.tokens))
        return res

    def to_openfst(self, vocab: dict[str, int] | None = None) -> str:
        """AT&T / OpenFst text (acceptor; weights are costs = -logw). `<eps>` (or 0) marks epsilon.
        If `vocab` is provided, emits integer symbol IDs directly consumable by `k2.Fsa.from_openfst`."""
        lines, nxt = [], self.n_nodes
        eps = "0" if vocab is not None else "<eps>"
        for a in self.arcs:
            toks = a.tokens or (None,)
            u = a.src
            for i, t in enumerate(toks):
                v = a.dst if i == len(toks) - 1 else nxt
                if i < len(toks) - 1:
                    nxt += 1
                sym = eps if t is None else (str(vocab[t]) if vocab is not None else t)
                lines.append(f"{u} {v} {sym} {(-a.logw if i == 0 else 0.0):.4f}")
                u = v
        lines.append(f"{self.final}")
        return "\n".join(lines) + "\n"


def _is_nuc(s: Seg | None) -> bool:
    return s is not None and s.role == "N"


def _renamed(s: Seg, seg: str, release: str = "", pos: str | None = None) -> str:
    stress = s.stress if seg in NUCLEI and seg not in REDUCED and seg not in SYLLABIC else None
    return composite_name(seg, stress, release, s.pos if pos is None else pos)


def word_variants(word: str, lexicon: dict[str, list[list[str]]], weak: bool = True
                  ) -> list[tuple[list[Seg], str]]:
    """[(structural segments, 'canon' | 'weak')] for one word; raises KeyError for an OOV word."""
    w = word.upper()
    out, seen = [], set()
    for pron in lexicon[w]:
        segs = syllabify(list(pron))
        key = tuple(s.name for s in segs)
        if key not in seen:
            seen.add(key)
            out.append((segs, "canon"))
    if weak:
        for form in WEAK_FORMS.get(w, ()):
            segs = syllabify(form.split())
            key = tuple(s.name for s in segs)
            if key not in seen:
                seen.add(key)
                out.append((segs, "weak"))
    return out


def build_lattice(words: list[str], lexicon: dict[str, list[list[str]]], *,
                  pauses: list[str | None] | None = None, weak: bool = True,
                  rules: frozenset[str] = CORE_RULES, logw: dict[str, float] | None = None
                  ) -> Lattice:
    """Pronunciation lattice of a transcript."""
    lw = dict(DEFAULT_LOGW)
    lw.update(logw or {})
    n = len(words)
    pauses = [None] * (n + 1) if pauses is None else list(pauses)
    if len(pauses) != n + 1:
        raise ValueError("pauses needs len(words) + 1 entries")
    variants = [word_variants(w, lexicon, weak) for w in words]
    arcs: list[Arc] = []
    nxt = 0

    def new_node() -> int:
        nonlocal nxt
        nxt += 1
        return nxt - 1

    def add(src, dst, tokens, rule, word):
        if rule in rules or rule in ("canon", "weak", "pause"):
            arcs.append(Arc(src, dst, tuple(tokens), lw[rule], rule, word))

    entry = [0] * n
    exit_ = [0] * n
    start = new_node()
    prev = start
    for k in range(n):
        entry[k] = new_node()
        p = pauses[k]
        if p in ("SIL", "SP"):
            arcs.append(Arc(prev, entry[k], (p,), 0.0, "pause", -1))
        else:
            arcs.append(Arc(prev, entry[k], (), 0.0, "pause", -1))
            if p is None and k > 0:
                arcs.append(Arc(prev, entry[k], ("SP",), lw["pause"], "pause", -1))
        exit_[k] = new_node()
        prev = exit_[k]
    final = new_node()
    p = pauses[n]
    arcs.append(Arc(prev, final, (p,) if p in ("SIL", "SP") else (), 0.0, "pause", -1))

    chains: list[list[tuple[list[Seg], list[int]]]] = []
    for k in range(n):
        ch = []
        for segs, kind in variants[k]:
            nodes = [entry[k]] + [new_node() for _ in range(len(segs) - 1)] + [exit_[k]]
            for i, s in enumerate(segs):
                add(nodes[i], nodes[i + 1], (s.name,), kind if i == 0 else "canon", k)
            ch.append((segs, nodes))
        chains.append(ch)

    def edge_segs(k: int, first: bool) -> list[Seg]:
        if k < 0 or k >= n:
            return []
        return [segs[0] if first else segs[-1] for segs, _ in variants[k]]

    for k in range(n):
        nxt_first = edge_segs(k + 1, True)
        prv_last = edge_segs(k - 1, False)
        next_v = any(_is_nuc(s) for s in nxt_first)
        next_c = any(not _is_nuc(s) for s in nxt_first) or k == n - 1
        prev_v = any(_is_nuc(s) for s in prv_last)
        for segs, nodes in chains[k]:
            m = len(segs)
            for i, s in enumerate(segs):
                a, b = nodes[i], nodes[i + 1]
                pv = segs[i - 1] if i > 0 else None
                nx = segs[i + 1] if i + 1 < m else None
                last = i == m - 1
                if s.seg in ("T", "D") and not s.aspirated and (_is_nuc(pv) or (pv and pv.seg == "R")):
                    if s.role == "O" and _is_nuc(nx) and nx.syl_stress == 0:
                        add(a, b, (_renamed(s, "DX"),), "flap", k)
                    elif last and next_v:
                        add(a, b, (_renamed(s, "DX"),), "flap", k)
                if (s.seg == "T" and pv is not None and pv.seg == "N" and i >= 2 and _is_nuc(segs[i - 2])
                        and ((_is_nuc(nx) and nx.syl_stress == 0 and s.role == "O") or (last and next_v))):
                    add(nodes[i - 1], b, (_renamed(s, "NX"),), "nasal_flap", k)
                if s.seg in STOPS and s.role == "C" and (not _is_nuc(nx)) and (not last or next_c):
                    add(a, b, (_renamed(s, s.seg, "u"),), "unreleased", k)
                    if s.seg == "T" and pv is not None and (_is_nuc(pv) or pv.seg in ("N", "L", "R")):
                        add(a, b, (_renamed(s, "Q"),), "glottal", k)
                if (s.seg == "T" and s.role == "O" and not s.aspirated and nx is not None
                        and nx.seg == "AX" and i + 2 < m and segs[i + 2].seg == "N"
                        and (_is_nuc(pv) or (pv and pv.seg == "N"))):
                    add(a, b, (_renamed(s, "Q"),), "glottal", k)
                if (s.seg == "AX" and pv is not None and not _is_nuc(pv) and nx is not None
                        and nx.seg in ("L", "M", "N") and nx.role == "C" and nx.syl == s.syl):
                    syl = {"L": "EL", "M": "EM", "N": "EN"}[nx.seg]
                    add(a, nodes[i + 2], (composite_name(syl, None, "", "E" if i + 2 == m else "I"),),
                        "syllabic", k)
                if (s.seg == "AX" and s.pos == "I" and pv is not None and not _is_nuc(pv)
                        and nx is not None and nx.seg in ("L", "R", "N") and nx.role == "O"
                        and i >= 2 and any(x.role == "N" and x.syl == s.syl - 1 and x.syl_stress == 1
                                           for x in segs)):
                    add(a, b, (), "schwa_del", k)
                if (s.seg in ("T", "D") and s.role == "C" and pv is not None and not _is_nuc(pv)
                        and pv.seg not in ("R",)
                        and ((not last and not _is_nuc(nx)) or (last and next_c and k < n - 1))):
                    add(a, b, (), "td_del", k)
                if s.seg == "HH" and ((_is_nuc(pv) and _is_nuc(nx)) or (i == 0 and prev_v and _is_nuc(nx))):
                    add(a, b, (_renamed(s, "HV"),), "h_voice", k)
                if s.seg == "NG" and last and pv is not None and pv.seg == "IX" and m >= 4:
                    add(a, b, (_renamed(s, "N"),), "ing", k)
                if s.seg == "N" and last and k < n - 1:
                    f = {x.seg for x in nxt_first}
                    if f & {"P", "B", "M"}:
                        add(a, b, (_renamed(s, "M"),), "nasal_place", k)
                    if f & {"K", "G"}:
                        add(a, b, (_renamed(s, "NG"),), "nasal_place", k)
                if s.seg == "DH" and i == 0 and any(x.seg in ("N", "EN") for x in prv_last):
                    add(a, b, (_renamed(s, "N"),), "dh_assim", k)
                if i == 0 and s.role == "N" and s.syl_stress > 0 and (k == 0 or prev_v):
                    add(a, b, (composite_name("Q", None, "", "OB"), s.name), "q_onset", k)
                if s.seg == "EH" and nx is not None and nx.seg in ("N", "M") and nx.syl == s.syl:
                    add(a, b, (_renamed(s, "IH"),), "pin_pen", k)
                if s.seg == "AO" and not (nx is not None and nx.seg == "R"):
                    add(a, b, (_renamed(s, "AA"),), "cot_caught", k)
                if s.seg == "R" and s.role == "C":
                    add(a, b, (), "r_drop", k)
                if s.seg == "AXR":
                    add(a, b, (_renamed(s, "AX"),), "r_drop", k)
                if s.seg in ("TH", "DH"):
                    add(a, b, (_renamed(s, "T" if s.seg == "TH" else "D"),), "th_stop", k)
            if k < n - 1 and segs[-1].seg in ("T", "D", "S", "Z"):
                pal = {"T": "CH", "D": "JH", "S": "SH", "Z": "ZH"}[segs[-1].seg]
                for segs2, nodes2 in chains[k + 1]:
                    if segs2[0].seg == "Y" and len(segs2) > 1:
                        add(nodes[-2], nodes2[1], (_renamed(segs[-1], pal),), "palatal", k)
    return Lattice(nxt, start, final, arcs, [w.upper() for w in words])


def surface_strings(lat: Lattice, tier: str = "S", limit: int = 200000) -> set[tuple[str, ...]]:
    """Distinct realizations of a lattice at tier 'X', 'S', or 'S0'; pauses dropped."""
    out = set()
    for toks in lat.strings(limit):
        toks_list = [t for t in toks if t not in ("SP", "SIL")]
        if tier == "X":
            out.add(tuple(toks_list))
        else:
            res = []
            for t in toks_list:
                seg, st, _, _ = parse_composite(t)
                res.append(seg + (str(st) if (tier == "S" and st is not None) else ""))
            out.add(tuple(res))
    return out


def rule_weight_from_counts(taken: int, offered: int, floor: float = 1e-3) -> float:
    """Log-odds of taking a rule arc against its canonical alternative, from occupation counts."""
    p = min(1.0 - floor, max(floor, taken / max(1, offered)))
    return math.log(p / (1.0 - p))
