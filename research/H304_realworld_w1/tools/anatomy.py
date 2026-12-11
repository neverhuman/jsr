"""H304 W1 error anatomy: where real-world errors come from (dev halves only).

Reads baseline.py's whisper-normalised hypothesis files (``<set>.<mode>.whisper.jsonl``: id, speaker,
dataset, ref, hyp, duration_s) and the raw refs (for disfluency counts), aligns every utterance
(Levenshtein with backtrace, unit costs) and reports, per set and mode:
- error composition (substitutions, deletions, insertions) as shares of reference words;
- WER by utterance duration bucket, by speaker (AMI), by disfluency density of the raw reference;
- words in numeric references;
- the most frequent deleted, inserted and substituted words.

usage: python anatomy.py --hyps HYP_DIR --set ami=DEV_DIR --set voxpopuli=DEV_DIR --out OUT_DIR
"""

import argparse
import collections
import json
import re
from pathlib import Path

FILLERS = re.compile(r"\b(um+|uh+|hmm+|mm+|mm-hmm|uh-huh|er+|ah+|eh+)\b", re.I)
BUCKETS = ((0, 2), (2, 5), (5, 10), (10, 20), (20, 1e9))


def align(r: list[str], h: list[str]) -> list[tuple[str, str | None, str | None]]:
    n, m = len(r), len(h)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (r[i - 1] != h[j - 1]))
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (r[i - 1] != h[j - 1]):
            ops.append(("C" if r[i - 1] == h[j - 1] else "S", r[i - 1], h[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            ops.append(("D", r[i - 1], None))
            i -= 1
        else:
            ops.append(("I", None, h[j - 1]))
            j -= 1
    return ops[::-1]


class Tally:
    def __init__(self):
        self.n = self.s = self.d = self.i = 0

    def add(self, ops):
        for op, rw, _ in ops:
            self.n += rw is not None
            self.s += op == "S"
            self.d += op == "D"
            self.i += op == "I"

    def row(self):
        n = max(self.n, 1)
        return {"ref_words": self.n, "wer": (self.s + self.d + self.i) / n,
                "sub": self.s / n, "del": self.d / n, "ins": self.i / n}


def analyse(rows, raw):
    tot = Tally()
    by_bucket = collections.defaultdict(Tally)
    by_speaker = collections.defaultdict(Tally)
    by_disfl = collections.defaultdict(Tally)
    numeric = Tally()
    dels, ins, subs = collections.Counter(), collections.Counter(), collections.Counter()
    for r in rows:
        ops = align(r["ref"].split(), r["hyp"].split())
        tot.add(ops)
        dur = r["duration_s"]
        by_bucket[next(f"{a}-{b if b < 1e9 else 'inf'}s" for a, b in BUCKETS if a <= dur < b)].add(ops)
        by_speaker[r["speaker"]].add(ops)
        k = len(FILLERS.findall(raw[r["id"]]))
        by_disfl["0 fillers" if k == 0 else "1 filler" if k == 1 else "2+ fillers"].add(ops)
        if re.search(r"\d", r["ref"]):
            numeric.add(ops)
        for op, rw, hw in ops:
            if op == "D":
                dels[rw] += 1
            elif op == "I":
                ins[hw] += 1
            elif op == "S":
                subs[f"{rw}->{hw}"] += 1
    return {
        "total": tot.row(),
        "by_duration": {k: v.row() for k, v in sorted(by_bucket.items(), key=lambda kv: float(kv[0].split("-")[0]))},
        "by_speaker": {k: v.row() for k, v in sorted(by_speaker.items())},
        "by_disfluency": {k: v.row() for k, v in sorted(by_disfl.items())},
        "numeric_refs": numeric.row(),
        "top_deleted": dels.most_common(15),
        "top_inserted": ins.most_common(15),
        "top_substituted": subs.most_common(15),
    }


def pct(x):
    return f"{100 * x:.2f}"


def render(res):
    out = []
    for key, a in res.items():
        t = a["total"]
        out += [f"### {key}", "",
                f"WER {pct(t['wer'])}% over {t['ref_words']:,} reference words: substitutions {pct(t['sub'])}, "
                f"deletions {pct(t['del'])}, insertions {pct(t['ins'])} (points of WER).", ""]
        for title, part in (("Duration", "by_duration"), ("Disfluency in the raw reference", "by_disfluency"),
                            ("Speaker", "by_speaker")):
            rows = a[part]
            if part == "by_speaker" and len(rows) > 20:
                continue
            out += [f"| {title} | ref words | WER | sub | del | ins |", "|---|---:|---:|---:|---:|---:|"]
            out += [f"| {k} | {v['ref_words']:,} | {pct(v['wer'])} | {pct(v['sub'])} | {pct(v['del'])} | {pct(v['ins'])} |"
                    for k, v in rows.items()]
            out.append("")
        n = a["numeric_refs"]
        out += [f"References containing digits: {n['ref_words']:,} words, WER {pct(n['wer'])}%.", "",
                "Top deleted: " + ", ".join(f"{w} ({c})" for w, c in a["top_deleted"]), "",
                "Top inserted: " + ", ".join(f"{w} ({c})" for w, c in a["top_inserted"]), "",
                "Top substituted: " + ", ".join(f"{w} ({c})" for w, c in a["top_substituted"]), ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hyps", type=Path, required=True)
    ap.add_argument("--set", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tag", default="v600")
    a = ap.parse_args()
    res = {}
    for spec in a.set:
        name, d = spec.split("=", 1)
        if Path(d).name == "test":
            raise SystemExit(f"refusing sealed half {d}")
        raw = {r["uid"]: r["ref"] for r in map(json.loads, (Path(d) / "refs.jsonl").read_text().splitlines())}
        for mode in ("final", "live"):
            rows = [json.loads(x) for x in (a.hyps / f"{name}.{mode}.whisper.jsonl").read_text().splitlines()]
            res[f"{name} {mode}"] = analyse(rows, raw)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"anatomy_{a.tag}.json").write_text(json.dumps(res, indent=1) + "\n")
    (a.out / f"anatomy_{a.tag}.md").write_text("# H304 real-world error anatomy, v6.0.0 (dev halves)\n\n" + render(res))
    print(render(res))


if __name__ == "__main__":
    main()
