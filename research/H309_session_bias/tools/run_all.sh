#!/usr/bin/env bash
# H309 decodes (PREREG f99106aa): B vs S, live+final, AMI/VoxPopuli/S-half/C-half; one process per session.
set -euo pipefail
LANE=/home/ubuntu/jsr/.agent/worktrees/v6-integ
PY=/home/ubuntu/jsr/.venv/bin/python
BIN=/mnt/xbabe3-external/jsr/release-dl/v610-verify/bin/isosyll-v6.1.0-x86_64-linux/bin/isosyll
M=/mnt/xbabe3-external/jsr/release-dl/v600-install/share/isosyll/model
O=/mnt/xbabe3-external/jsr/realworld_dev/hyps/h309
R=/mnt/xbabe3-external/jsr
declare -A REFS=([ami]=$R/realworld_dev/ami [voxpopuli]=$R/realworld_dev/voxpopuli [s_half]=$R/wer-push/shared/s_half [c_half]=$R/rel41/c_half)
declare -A KIND=([ami]=ami [voxpopuli]=voxpopuli [s_half]=librispeech [c_half]=librispeech)
for set in ami voxpopuli s_half c_half; do
  for mode in live final; do
    for arm in B S; do
      out=$O/$set.$mode.$arm.jsonl
      [[ -s $out ]] && continue
      flag=(); [[ $arm == S ]] && flag=(--session-bias)
      nice -n 10 $PY $LANE/research/H309_session_bias/tools/run_sessions.py --isosyll $BIN --model $M --mode $mode \
        --set ${KIND[$set]} --refs ${REFS[$set]}/refs.jsonl --wav-dir ${REFS[$set]}/wav --out $out.tmp "${flag[@]}" --jobs 32 \
        | tee $O/$set.$mode.$arm.meta.json
      mv $out.tmp $out
    done
  done
done
echo H309_DECODES_DONE
