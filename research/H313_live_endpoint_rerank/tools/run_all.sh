#!/usr/bin/env bash
# H313 decodes (PREREG fa375468): live B vs R on S-half, AMI, VoxPopuli, C-half.
set -euo pipefail
LANE=/home/ubuntu/jsr/.agent/worktrees/prof
H=$LANE/research/H313_live_endpoint_rerank
PY=/home/ubuntu/jsr/.venv/bin/python
BIN=/mnt/xbabe3-external/jsr/h313/isosyll.h313
M=/mnt/xbabe3-external/jsr/release-dl/v600-install/share/isosyll/model
O=/mnt/xbabe3-external/jsr/realworld_dev/hyps/h313
R=/mnt/xbabe3-external/jsr
mkdir -p $O
declare -A REFS=([ami]=$R/realworld_dev/ami [voxpopuli]=$R/realworld_dev/voxpopuli [s_half]=$R/wer-push/shared/s_half [c_half]=$R/rel41/c_half)
declare -A KIND=([ami]=ami [voxpopuli]=voxpopuli [s_half]=librispeech [c_half]=librispeech)
export CUDA_VISIBLE_DEVICES=
for set in s_half ami voxpopuli c_half; do
  for arm in B R; do
    out=$O/$set.live.$arm.jsonl
    [[ -s $out ]] && continue
    extra=(); [[ $arm == R ]] && extra=("--extra=--live-rerank $H/fitLive_s375.json")
    nice -n 10 $PY $H/tools/run_sessions.py --isosyll $BIN --model $M --mode live \
      --set ${KIND[$set]} --refs ${REFS[$set]}/refs.jsonl --wav-dir ${REFS[$set]}/wav --out $out.tmp --jobs ${JOBS:-24} "${extra[@]}" \
      | tee $O/$set.live.$arm.meta.json
    mv $out.tmp $out
  done
done
echo H313_DECODES_DONE
