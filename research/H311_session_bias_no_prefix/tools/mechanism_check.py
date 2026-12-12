"""H312 mechanism check on H308 TRAIN holdouts only (no DEV): B vs S vs S+neutral-skip, sessions in time order."""
import json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from whisper_normalizer.english import EnglishTextNormalizer
N = EnglishTextNormalizer()
BIN, MODEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
SC = "/mnt/xbabe3-external/jsr/cargo-target/main/release/ultra-score"
H = "/mnt/xbabe3-external/jsr/h308/holdout_wavs"
ARMS = {"B": [], "S": ["--session-bias"], "SNS": ["--session-bias", "--bias-neutral-skip"]}
def sess(r):
    i = r["id"]
    if i.startswith("AMI_"):
        p = i.split("_"); return p[1], (int(p[-2]), i)
    if "-en_" in i:
        return i.split("-en_")[0], (i,)
    s, c, n = i.split("-"); return f"{s}-{c}", (int(n), i)
def run(mode, flags, wavs):
    p = subprocess.run([BIN, "transcribe", "--json", "--mode", mode, "--model", MODEL, *flags, *wavs], capture_output=True, text=True, check=True)
    return {(o := json.loads(l))["file"]: o["text"] for l in p.stdout.splitlines() if l.startswith("{")}
for mode in ("live", "final"):
    for arm, flags in ARMS.items():
        rows = []
        for d in ("ami_train", "ls_train_other", "voxpopuli_train"):
            refs = [json.loads(l) for l in open(f"{H}/{d}.refs.jsonl") if l.strip()]
            groups = {}
            for r in refs:
                k, o = sess(r); groups.setdefault(k, []).append((o, r))
            seqs = [[r for _, r in sorted(v, key=lambda x: x[0])] for v in groups.values()]
            hyp = {}
            with ThreadPoolExecutor(32) as ex:
                for h in ex.map(lambda s: run(mode, flags, [r["wav"] for r in s]), seqs):
                    hyp.update(h)
            for r in refs:
                ref = N(r["ref"])
                if ref.strip():
                    rows.append({"id": r["id"], "speaker": str(r["speaker"]), "dataset": d, "ref": ref, "hyp": N(hyp[r["wav"]]), "duration_s": r["duration_s"]})
        with open(f"{OUT}/{mode}.{arm}.jsonl", "w") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
    for arm in ("S", "SNS"):
        r = json.loads(subprocess.run([SC, f"{OUT}/{mode}.B.jsonl", f"{OUT}/{mode}.{arm}.jsonl", "--seed", "20260101"], capture_output=True, text=True).stdout)
        for d in ("ami_train", "ls_train_other", "voxpopuli_train"):
            a = r["system_a"]["datasets"][d]; b = r["system_b"]["datasets"][d]
            ca, cb = a["counts"], b["counts"]
            print(f"{mode:5s} {arm:3s} {d:16s} B {100*a['wer']:.3f} -> {100*b['wer']:.3f}   D {ca['deletions']}->{cb['deletions']}  I {ca['insertions']}->{cb['insertions']}  S {ca['substitutions']}->{cb['substitutions']}", flush=True)
