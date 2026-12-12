import json, sys, statistics as st, glob, os
D=sys.argv[1]
def g(b,a):
    d=json.load(open(f"{D}/b{b}-r14-{a}.json")); return d["joules_per_audio_s"], d["cpu_s_per_audio_s"]
out={}
print("| Block | Live J, v6.1.0 → v6.2.0 | Live ratio | Live CPU-s/s | Final J, v6.1.0 → v6.2.0 | Final ratio | Final CPU-s/s |")
print("|---:|---|---:|---|---|---:|---|")
R={"live":[],"final":[]}; C={"live":[],"final":[]}
for b in range(1,9):
    row=[str(b)]
    for m in ("live","final"):
        (bj,bc),(rj,rc)=g(b,f"v610-{m}-730"),g(b,f"rc-{m}-730")
        R[m].append(rj/bj); C[m].append(rc/bc)
        row+= [f"{bj:.4f} → {rj:.4f}", f"{rj/bj:.4f}", f"{bc:.4f} → {rc:.4f}"]
    print("| "+" | ".join(row)+" |")
for m in R:
    print(f"{m}: median energy {st.median(R[m]):.4f} min {min(R[m]):.4f} max {max(R[m]):.4f} blocks>1.20 {sum(x>1.2 for x in R[m])} | median CPU {st.median(C[m]):.4f}")
for a,r6 in (("anchor730-live",0.328),("anchor730-zip",0.573)):
    v=st.median(json.load(open(f"{D}/b{b}-r14-{a}.json"))["joules_per_audio_s"] for b in range(1,9))
    print(f"anchor {a}: median {v:.4f} vs R6 {r6} ({100*(v/r6-1):+.1f}%)")
