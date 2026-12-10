"""ARPA-X v2: a layered phone language for the Isosyll phone head (`ultra.phone-lang/v2`).

Pure Python, standard library only. Nothing here reads audio or a model.

Tiers (each is an exact projection of the one above it, except X -> C which is a transduction):

  X  composite   surface segment x stress x release x syllable-role/word-position, plus events
  S  surface     49 segments: 39 ARPAbet phonemes + AX IX AXR EL EM EN HV DX NX Q
  C  canonical   39 ARPAbet phonemes (+ stress digit = the v1 head's 69 phones + spn)
  K  broad       8 manner classes
  F  features    articulatory coordinates used for the phonetic distance

Composite names are ASCII with no whitespace, so they fit the existing `vocab` metadata string of
`phone_head.safetensors`:

    <SEG>[<stress 0|1|2>][^h|^u].<POS>         e.g.  M.OB  AE1.I  N.CE   ("MAN")
                                                     T^h.OB AX.I  DX.OI  ("to" + flapped t)
  POS for consonants: OB onset of the first syllable, OI onset of a later syllable,
                      CI coda of a non-final syllable, CE coda of the last syllable
  POS for nuclei:     B word-initial segment, I internal, E word-final segment, S whole word
  Events carry no position: SIL (long silence), SP (short pause), SPN (spoken noise / unknown word)
"""
from __future__ import annotations

from dataclasses import dataclass

SCHEMA = "ultra.phone-lang/v2"
BLANK = "<blank>"

# ------------------------------------------------------------------------------------------------
# Tier C: canonical ARPAbet (CMUdict / LibriSpeech lexicon / the v1 phone head)

VOWELS_C = ("AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW")
CONS_C = ("B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG", "P", "R", "S", "SH",
          "T", "TH", "V", "W", "Y", "Z", "ZH")
V1_PHONES = tuple(sorted([f"{v}{s}" for v in VOWELS_C for s in "012"] + list(CONS_C))) + ("spn",)

# ------------------------------------------------------------------------------------------------
# Tier S: surface segments

FULL_VOWELS = VOWELS_C
REDUCED = ("AX", "IX", "AXR")            # schwa, barred-i, r-coloured schwa: never stressed
SYLLABIC = ("EL", "EM", "EN")            # syllabic l, m, n: nuclei with no vowel
NUCLEI = FULL_VOWELS + REDUCED + SYLLABIC
ALLOPHONE_CONS = ("HV", "DX", "NX", "Q")  # voiced h, flap, nasal flap, glottal stop
CONS_S = CONS_C + ALLOPHONE_CONS
SEGMENTS = NUCLEI + CONS_S               # 49
STOPS = ("P", "B", "T", "D", "K", "G")
VOICELESS_STOPS = ("P", "T", "K")
EVENTS = ("SIL", "SP", "SPN")
RESERVED_EVENTS = ("BR", "NS", "LG", "FP")  # breath, noise, laughter, filled pause: not labelled yet

# Stress-0 forms of AH / IH / ER are the reduced segments (a deterministic rename).
REDUCE_MAP = {"AH": "AX", "IH": "IX", "ER": "AXR"}
UNREDUCE_MAP = {v: k for k, v in REDUCE_MAP.items()}

# Tier K: broad classes
BROAD: dict[str, str] = {}
for _s in NUCLEI:
    BROAD[_s] = "vowel" if _s not in SYLLABIC else "syllabic"
for _s, _k in (("P", "stop"), ("B", "stop"), ("T", "stop"), ("D", "stop"), ("K", "stop"), ("G", "stop"),
               ("Q", "stop"), ("CH", "affricate"), ("JH", "affricate"), ("F", "fricative"),
               ("V", "fricative"), ("TH", "fricative"), ("DH", "fricative"), ("S", "fricative"),
               ("Z", "fricative"), ("SH", "fricative"), ("ZH", "fricative"), ("HH", "fricative"),
               ("HV", "fricative"), ("M", "nasal"), ("N", "nasal"), ("NG", "nasal"), ("NX", "nasal"),
               ("L", "liquid"), ("R", "liquid"), ("W", "glide"), ("Y", "glide"), ("DX", "flap")):
    BROAD[_s] = _k

# ------------------------------------------------------------------------------------------------
# Tier F: articulatory features (starting values; refit the distance on TRAIN confusions)

_PLACES = ("labial", "labiodental", "dental", "alveolar", "postalveolar", "palatal", "velar", "glottal")
CONS_FEATS = {
    "P": ("stop", 0, 0), "B": ("stop", 0, 1), "T": ("stop", 3, 0), "D": ("stop", 3, 1),
    "K": ("stop", 6, 0), "G": ("stop", 6, 1), "Q": ("stop", 7, 0),
    "CH": ("affricate", 4, 0), "JH": ("affricate", 4, 1),
    "F": ("fricative", 1, 0), "V": ("fricative", 1, 1), "TH": ("fricative", 2, 0),
    "DH": ("fricative", 2, 1), "S": ("fricative", 3, 0), "Z": ("fricative", 3, 1),
    "SH": ("fricative", 4, 0), "ZH": ("fricative", 4, 1), "HH": ("fricative", 7, 0),
    "HV": ("fricative", 7, 1),
    "M": ("nasal", 0, 1), "N": ("nasal", 3, 1), "NG": ("nasal", 6, 1), "NX": ("nasal", 3, 1),
    "L": ("lateral", 3, 1), "R": ("rhotic", 4, 1), "W": ("glide", 6, 1), "Y": ("glide", 5, 1),
    "DX": ("flap", 3, 1),
}
_MANNER_DIST = {
    frozenset(("stop", "affricate")): 0.5, frozenset(("fricative", "affricate")): 0.5,
    frozenset(("stop", "flap")): 0.4, frozenset(("nasal", "flap")): 0.5,
    frozenset(("lateral", "rhotic")): 0.5, frozenset(("lateral", "glide")): 0.6,
    frozenset(("rhotic", "glide")): 0.6, frozenset(("stop", "fricative")): 0.8,
    frozenset(("stop", "nasal")): 0.8, frozenset(("lateral", "flap")): 0.7,
    frozenset(("rhotic", "flap")): 0.7,
}
VOWEL_FEATS = {
    "IY": (1.00, 0.00, 0, 0, ""), "IH": (0.80, 0.10, 0, 0, ""), "EY": (0.65, 0.00, 0, 0, "Y"),
    "EH": (0.50, 0.10, 0, 0, ""), "AE": (0.20, 0.10, 0, 0, ""), "AA": (0.00, 0.90, 0, 0, ""),
    "AO": (0.30, 1.00, 1, 0, ""), "OW": (0.60, 1.00, 1, 0, "W"), "UH": (0.80, 0.90, 1, 0, ""),
    "UW": (1.00, 1.00, 1, 0, ""), "AH": (0.40, 0.60, 0, 0, ""), "ER": (0.50, 0.50, 0, 1, ""),
    "AY": (0.05, 0.50, 0, 0, "Y"), "AW": (0.05, 0.40, 0, 0, "W"), "OY": (0.35, 1.00, 1, 0, "Y"),
    "AX": (0.50, 0.50, 0, 0, ""), "IX": (0.80, 0.50, 0, 0, ""), "AXR": (0.50, 0.50, 0, 1, ""),
}
_SYLLABIC_BASE = {"EL": "L", "EM": "M", "EN": "N"}
_CROSS = {frozenset(("Y", "IY")): 0.5, frozenset(("W", "UW")): 0.5, frozenset(("R", "ER")): 0.4,
          frozenset(("R", "AXR")): 0.4, frozenset(("W", "UH")): 0.6, frozenset(("Y", "IH")): 0.6}
INDEL_COST = {"AX": 0.5, "IX": 0.5, "Q": 0.3, "HH": 0.5, "HV": 0.5, "DX": 0.6, "AXR": 0.7,
              "T": 0.7, "D": 0.7, "DH": 0.7, "W": 0.8, "Y": 0.8}


def seg_distance(a: str, b: str) -> float:
    """Articulatory substitution cost in [0, 1] between two surface segments (stress ignored)."""
    if a == b:
        return 0.0
    a_n, b_n = a in VOWEL_FEATS, b in VOWEL_FEATS
    if a_n and b_n:
        ha, ba, ra, rha, ga = VOWEL_FEATS[a]
        hb, bb, rb, rhb, gb = VOWEL_FEATS[b]
        d = 0.55 * abs(ha - hb) + 0.35 * abs(ba - bb) + 0.10 * (ra != rb) + 0.30 * (rha != rhb)
        d += 0.25 * (ga != gb)
        return min(1.0, max(0.1, d))
    if a in _SYLLABIC_BASE or b in _SYLLABIC_BASE:
        sa, sb = _SYLLABIC_BASE.get(a, a), _SYLLABIC_BASE.get(b, b)
        if sa == sb:
            return 0.3
        if a in _SYLLABIC_BASE and b in _SYLLABIC_BASE:
            return 0.3 + 0.7 * seg_distance(sa, sb)
        other = b if a in _SYLLABIC_BASE else a
        return 0.5 if other in ("AX", "IX") else (0.3 + 0.7 * seg_distance(sa, sb)
                                                 if other in CONS_FEATS else 0.9)
    if not a_n and not b_n:
        ma, pa, va = CONS_FEATS[a]
        mb, pb, vb = CONS_FEATS[b]
        dm = 0.0 if ma == mb else _MANNER_DIST.get(frozenset((ma, mb)), 1.0)
        return min(1.0, max(0.1, 0.45 * dm + 0.35 * abs(pa - pb) / 7.0 * 2.0 + 0.20 * (va != vb)))
    return _CROSS.get(frozenset((a, b)), 1.0)


def indel_cost(seg: str) -> float:
    return INDEL_COST.get(seg, 1.0)


def phon_distance(a: list[str], b: list[str]) -> float:
    """Feature-weighted edit distance between two surface/canonical segment strings."""
    n, m = len(a), len(b)
    prev = [0.0] * (m + 1)
    for j in range(1, m + 1):
        prev[j] = prev[j - 1] + indel_cost(b[j - 1])
    for i in range(1, n + 1):
        cur = [prev[0] + indel_cost(a[i - 1])] + [0.0] * m
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + indel_cost(a[i - 1]), cur[j - 1] + indel_cost(b[j - 1]),
                         prev[j - 1] + seg_distance(a[i - 1], b[j - 1]))
        prev = cur
    return prev[m]


# ------------------------------------------------------------------------------------------------
# parsing canonical phones, syllabification, positions

def split_stress(p: str) -> tuple[str, int | None]:
    """'AE1' -> ('AE', 1); 'T' -> ('T', None)."""
    if p and p[-1] in "012" and p[:-1] in VOWELS_C:
        return p[:-1], int(p[-1])
    return p, None


def _is_nucleus(seg: str, stress: int | None) -> bool:
    return stress is not None or seg in REDUCED or seg in SYLLABIC


_ONSET2 = {
    ("P", "L"), ("P", "R"), ("P", "Y"), ("B", "L"), ("B", "R"), ("B", "Y"), ("T", "R"), ("T", "W"),
    ("D", "R"), ("D", "W"), ("K", "L"), ("K", "R"), ("K", "W"), ("K", "Y"), ("G", "L"), ("G", "R"),
    ("G", "W"), ("F", "L"), ("F", "R"), ("F", "Y"), ("TH", "R"), ("TH", "W"), ("S", "P"), ("S", "T"),
    ("S", "K"), ("S", "M"), ("S", "N"), ("S", "L"), ("S", "W"), ("S", "F"), ("SH", "R"), ("HH", "Y"),
    ("HH", "W"), ("M", "Y"), ("V", "Y"), ("N", "Y"),
}
_ONSET3 = {("S", "P", "L"), ("S", "P", "R"), ("S", "P", "Y"), ("S", "T", "R"), ("S", "K", "R"),
           ("S", "K", "W"), ("S", "K", "L"), ("S", "K", "Y")}


def _legal_onset(cluster: tuple[str, ...]) -> bool:
    if len(cluster) <= 1:
        return not cluster or cluster[0] != "NG"
    if len(cluster) == 2:
        return cluster in _ONSET2
    return len(cluster) == 3 and cluster in _ONSET3


@dataclass(frozen=True)
class Seg:
    """One segment of a word with its structural attributes (tier X before optional rules)."""
    seg: str                 # surface segment (after the deterministic AH0/IH0/ER0 rename)
    stress: int | None       # 0/1/2 for full vowels, None otherwise
    role: str                # "O" onset, "N" nucleus, "C" coda
    pos: str                 # OB OI CI CE for consonants; B I E S for nuclei
    syl: int                 # syllable index inside the word
    syl_stress: int          # stress of that syllable's nucleus (0 for reduced / syllabic)
    onset_first: bool        # first consonant of its onset cluster
    aspirated: bool = False

    @property
    def name(self) -> str:
        return composite_name(self.seg, self.stress, "h" if self.aspirated else "", self.pos)

    @property
    def canon(self) -> str:
        """The v1 (71-class) phone this segment came from."""
        base = UNREDUCE_MAP.get(self.seg, self.seg)
        if base in VOWELS_C:
            return f"{base}{0 if self.stress is None else self.stress}"
        return base


def composite_name(seg: str, stress: int | None, release: str, pos: str) -> str:
    s = seg + ("" if stress is None else str(stress)) + (f"^{release}" if release else "")
    return f"{s}.{pos}" if pos else s


def parse_composite(name: str) -> tuple[str, int | None, str, str]:
    """'T^h.OB' -> ('T', None, 'h', 'OB'); 'AE1.I' -> ('AE', 1, '', 'I'); 'SP' -> ('SP', None, '', '')."""
    body, _, pos = name.partition(".")
    body, _, rel = body.partition("^")
    if body and body[-1] in "012" and body[:-1] in FULL_VOWELS:
        return body[:-1], int(body[-1]), rel, pos
    return body, None, rel, pos


def syllabify(phones: list[str]) -> list[Seg]:
    """Word phones (CMUdict style, stress digits on vowels; the surface nuclei AX IX AXR EL EM EN
    are also accepted, for weak forms) -> structural segments."""
    parsed = [split_stress(p) for p in phones]
    nuc = [i for i, (s, st) in enumerate(parsed) if _is_nucleus(s, st)]
    n = len(parsed)
    role = ["O"] * n
    syl = [0] * n
    if not nuc:  # interjections such as "HM": first consonant opens, the rest close
        out = []
        for i, (s, _) in enumerate(parsed):
            out.append(Seg(s, None, "O" if i == 0 else "C", "OB" if i == 0 else "CE", 0, 0, i == 0))
        return out
    for k, i in enumerate(nuc):
        role[i], syl[i] = "N", k
    for i in range(nuc[0]):
        role[i], syl[i] = "O", 0
    for i in range(nuc[-1] + 1, n):
        role[i], syl[i] = "C", len(nuc) - 1
    for k in range(len(nuc) - 1):
        a, b = nuc[k], nuc[k + 1]
        inter = [parsed[i][0] for i in range(a + 1, b)]
        cut = 0
        while cut < len(inter) and not _legal_onset(tuple(inter[cut:])):
            cut += 1
        for j, i in enumerate(range(a + 1, b)):
            if j < cut:
                role[i], syl[i] = "C", k
            else:
                role[i], syl[i] = "O", k + 1
    last = len(nuc) - 1
    syl_stress = {k: (parsed[i][1] or 0) for k, i in enumerate(nuc)}
    out: list[Seg] = []
    for i, (s, st) in enumerate(parsed):
        if role[i] == "N":
            seg, stress = s, st
            if st == 0 and s in REDUCE_MAP:
                seg, stress = REDUCE_MAP[s], None
            pos = "S" if n == 1 else ("B" if i == 0 else ("E" if i == n - 1 else "I"))
            out.append(Seg(seg, stress, "N", pos, syl[i], syl_stress[syl[i]], False))
            continue
        if role[i] == "O":
            pos = "OB" if syl[i] == 0 else "OI"
            first = i == 0 or role[i - 1] != "O" or syl[i - 1] != syl[i]
        else:
            pos = "CE" if syl[i] == last else "CI"
            first = False
        ss = syl_stress[syl[i]]
        asp = (s in VOICELESS_STOPS and role[i] == "O" and first and (ss > 0 or pos == "OB"))
        out.append(Seg(s, None, role[i], pos, syl[i], ss, first, asp))
    return out


def word_composites(phones: list[str]) -> list[str]:
    """Canonical word phones -> tier-X composite names (deterministic part only)."""
    return [s.name for s in syllabify(phones)]


# ------------------------------------------------------------------------------------------------
# projections (exact, many-to-one)

def to_surface(name: str, stress: bool = True) -> str:
    """Tier X -> tier S (+ stress digit): 'T^h.OB' -> 'T', 'AE1.I' -> 'AE1'."""
    seg, st, _, _ = parse_composite(name)
    return seg + (str(st) if (stress and st is not None) else "")


def to_broad(name: str) -> str:
    seg = parse_composite(name)[0]
    return "event" if seg in EVENTS or seg in RESERVED_EVENTS else BROAD[seg]


_V1_FALLBACK = {"AX": ("AH0",), "IX": ("IH0",), "AXR": ("ER0",), "EL": ("AH0", "L"),
                "EM": ("AH0", "M"), "EN": ("AH0", "N"), "HV": ("HH",), "DX": ("D",), "NX": ("N",),
                "Q": (), "SIL": (), "SP": (), "SPN": ("spn",)}


def to_v1(name: str) -> tuple[str, ...]:
    """Tier X -> v1 71-class names (0, 1 or 2 phones)."""
    seg, st, _, _ = parse_composite(name)
    if seg in _V1_FALLBACK:
        return _V1_FALLBACK[seg]
    return (f"{seg}{0 if st is None else st}",) if seg in VOWELS_C else (seg,)


# ------------------------------------------------------------------------------------------------
# the composite universe (what a v2 head may emit)

def composite_universe() -> list[str]:
    """Every well-formed composite: the closed set the labeler can produce."""
    out: list[str] = []
    for v in FULL_VOWELS:
        for st in ((1, 2) if v in REDUCE_MAP else (1, 2, 0)):
            out += [composite_name(v, st, "", p) for p in ("B", "I", "E", "S")]
    for v in REDUCED + SYLLABIC:
        out += [composite_name(v, None, "", p) for p in ("B", "I", "E", "S")]
    for c in CONS_S:
        for p in ("OB", "OI", "CI", "CE"):
            rels = [""]
            if c in VOICELESS_STOPS and p in ("OB", "OI"):
                rels.append("h")
            if c in STOPS and p in ("CI", "CE"):
                rels.append("u")
            out += [composite_name(c, None, r, p) for r in rels]
    return out + list(EVENTS)


def factor_matrix(vocab: list[str]) -> tuple[list[str], list[list[int]]]:
    """Compositional output layer: (factor names, per-token factor indices).

    Train `E` of shape [n_factors, d_hid] and fold it for export:
        W[token] = sum(E[i] for i in rows[token])
    The folded head is an ordinary linear layer, so the Rust `PhoneHead` loads it unchanged.
    Index 0 of `vocab` must be the blank; it gets a factor of its own."""
    factors: dict[str, int] = {}
    rows: list[list[int]] = []

    def f(name: str) -> int:
        return factors.setdefault(name, len(factors))

    for tok in vocab:
        if tok == BLANK:
            rows.append([f("blank")])
            continue
        seg, st, rel, pos = parse_composite(tok)
        rows.append([f(f"seg:{seg}"), f(f"stress:{'-' if st is None else st}"),
                     f(f"rel:{rel or '-'}"), f(f"pos:{pos or '-'}")])
    return list(factors), rows


def inventory() -> dict:
    """The machine-readable inventory (`ultra.phone-lang/v2`)."""
    uni = composite_universe()
    return {
        "schema": SCHEMA,
        "blank": BLANK,
        "tiers": {"C": list(VOWELS_C + CONS_C), "S": list(SEGMENTS), "K": sorted(set(BROAD.values()))},
        "events": list(EVENTS), "reserved_events": list(RESERVED_EVENTS),
        "v1_phones": list(V1_PHONES),
        "composites": uni,
        "projection": {c: {"surface": to_surface(c), "broad": to_broad(c), "v1": list(to_v1(c))}
                       for c in uni},
        "features": {"consonant": {k: {"manner": m, "place": _PLACES[p], "voiced": bool(v)}
                                   for k, (m, p, v) in CONS_FEATS.items()},
                     "nucleus": {k: {"height": h, "backness": b, "round": bool(r), "rhotic": bool(rh),
                                     "offglide": g} for k, (h, b, r, rh, g) in VOWEL_FEATS.items()},
                     "syllabic": dict(_SYLLABIC_BASE)},
    }
