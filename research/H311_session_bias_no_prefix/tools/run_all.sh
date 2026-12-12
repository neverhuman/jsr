#!/usr/bin/env bash
# H311 driver (PREREG): identity checks on the S-half, then arm N on every set x mode, then scoring vs H309 B.
set -euo pipefail
LANE=$(cd "$(dirname "$0")/../../.." && pwd)
PY=/home/ubuntu/jsr/.venv/bin/python
BIN=${BIN:-/mnt/xbabe3-external/jsr/realworld_dev/hyps/h310-identity/isosyll.h311}
M=/mnt/xbabe3-external/jsr/release-dl/v600-install/share/isosyll/model
O=/mnt/xbabe3-external/jsr/realworld_dev/hyps/h311; H=/mnt/xbabe3-external/jsr/realworld_dev/hyps/h309
SC=/mnt/xbabe3-external/jsr/cargo-target/main/release/ultra-score
R=/mnt/xbabe3-external/jsr; mkdir -p $O
declare -A REFS=([ami]=$R/realworld_dev/ami [voxpopuli]=$R/realworld_dev/voxpopuli [s_half]=$R/wer-push/shared/s_half [c_half]=$R/rel41/c_half)
declare -A KIND=([ami]=ami [voxpopuli]=voxpopuli [s_half]=librispeech [c_half]=librispeech)
RUN="$LANE/research/H311_session_bias_no_prefix/tools/run_sessions.py"
dec() { # set mode out flags...
  local set=$1 mode=$2 out=$3; shift 3
  [[ -s $out ]] && return 0
  nice -n 10 $PY $RUN --isosyll $BIN --model $M --mode $mode --set ${KIND[$set]} --refs ${REFS[$set]}/refs.jsonl \
    --wav-dir ${REFS[$set]}/wav --out $out.tmp --jobs 32 "$@" > $out.meta.json
  mv $out.tmp $out
}
same() { python3 -c "
import json,sys
a={(o:=json.loads(l))['id']:o['hyp'] for l in open(sys.argv[1])}
b={(o:=json.loads(l))['id']:o['hyp'] for l in open(sys.argv[2])}
d=sum(a[k]!=b.get(k) for k in a); print('IDENTITY',sys.argv[1].split('/')[-1],'vs',sys.argv[2].split('/')[-1],'rows',len(a),'diffs',d); sys.exit(1 if d or len(a)!=len(b) else 0)" "$1" "$2"; }
for mode in live final; do
  dec s_half $mode $O/id.s_half.$mode.B.jsonl
  same $O/id.s_half.$mode.B.jsonl $H/s_half.$mode.B.jsonl
  dec s_half $mode $O/id.s_half.$mode.S.jsonl --session-bias
  same $O/id.s_half.$mode.S.jsonl $H/s_half.$mode.S.jsonl
done
echo IDENTITY_OK
for set in ami voxpopuli s_half c_half; do for mode in live final; do
  dec $set $mode $O/$set.$mode.N.jsonl --session-bias --bias-no-prefix
  for vs in B S; do
    $SC $H/$set.$mode.$vs.jsonl $O/$set.$mode.N.jsonl --seed 20260101 > $O/$set.$mode.N_vs_$vs.score.json 2>/dev/null
    python3 -c "
import json;r=json.load(open('$O/$set.$mode.N_vs_$vs.score.json'));d=r['comparison']['macro_delta']
print(f\"$set $mode N vs $vs: {100*r['system_a']['macro_wer']:.3f} -> {100*r['system_b']['macro_wer']:.3f}  delta {100*d['delta']:+.3f} [{100*d['lower']:+.3f}, {100*d['upper']:+.3f}]\")"
  done
done; done
echo H311_DONE
