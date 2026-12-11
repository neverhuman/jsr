#!/usr/bin/env bash
# R12 v6.0.0 RELEASE energy campaign driver (shipped arms only) (benchmark host, from ~/jsr-data/opponents/energy).
# R8 protocol (runs/r8/PREREG.md, R7 method) on core 54 (sibling 118 idle) with observer 58: core 16 held a foreign
# niced job at launch. 60 s idle windows, QUIET.lock per arm, TIMING.lock only when no CI VM runs, one rerun of a
# core-unclean arm; the whole campaign holds the shared xbabe0 meter lease. Six arms on the full 730-utterance panel
# in eight rotated, alternately reversed blocks: the R7/R8 anchors (block-1 anchors must reproduce R6 within 5%),
# published isosyll v5.2.0 final/live and the released v6.0.0 x86-64 glibc binary final/live, both on the shipped
# v4.2.0 model. usage: campaign.sh
set -u
export ENERGY_NO_FOREIGN_WAIT=1  # as R11 amendment 1
export ENERGY_FIRST_CPU=54 ENERGY_OBSERVER_CPU=52  # R12 amendment 1 (2026-12-10): run inside jsr-bench.slice, CPUs 52-55,116-119 = the whole CCX of core 54, reserved by owner decision (ops/hosts/xbabe0/bench-cpuset.sh); observer moved 58 -> 52 into the reservation; pre-reservation block-1 receipts archived in runs/r12/pre-cpuset/
cd "$HOME/jsr-data/opponents/energy"
R=runs/r12/run-energy.sh
LOG=runs/r12/campaign.log
B=r11/bin
M=r11/models
declare -A cmdline=(
 [anchor730-live]="r7-live-lm @N panel730"
 [anchor730-zip]="r7-zipformer @N panel730"
 [v52-final-730]="r10-isosyll @N panel730 r11/bin/v52/isosyll r11/models/shipped final"
 [v60eng-final-730]="r10-isosyll @N panel730 r12/bin/v600/isosyll r11/models/shipped final"
 [v52-live-730]="r10-isosyll @N panel730 r11/bin/v52/isosyll r11/models/shipped live"
 [v60eng-live-730]="r10-isosyll @N panel730 r12/bin/v600/isosyll r11/models/shipped live"
)
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
exec 9>>/dev/shm/jsr-h172-meter.lease
say "waiting for the shared meter lease"
flock 9
say "meter lease held"
TL=$HOME/jsr-data/opponents/TIMING.lock
HAVE_TL=0
take_timing_lock() {
  HAVE_TL=0
  local vms; vms=$(systemctl list-units 'neverhuman-xbabe0-lan-*' --state=active --no-legend --plain 2>/dev/null | grep -c neverhuman-xbabe0-lan- || true)
  if [[ ${vms:-0} -eq 0 ]] && mkdir "$TL" 2>/dev/null; then
    printf 'r12-energy pid=%s start=%s until=%s\n' "$$" "$(date -u +%FT%TZ)" "$(date -u -d '+40 min' +%FT%TZ)" > "$TL/owner"
    HAVE_TL=1
    say "TIMING.lock taken (no CI VM running): $(bash $HOME/jsr-data/opponents/timing-quiet/timing-quiet-wait.sh 300)"
  else
    say "TIMING.lock not taken (CI VMs active=${vms:-?} or lock held); QUIET.lock only"
  fi
}
# Amendment 2 (2026-12-11): the reserved CCX isolates cores and L3, not DRAM. At host load ~85 a 1 GiB
# pointer chase on reserved CPU 53 reads 270-320 ns and the live anchor ran +28.7% vs R6 at equal MHz.
# Every arm now waits for two consecutive memlat probes <= MEMLAT_MAX_NS; the anchor gate still decides.
MEMLAT_MAX_NS=${MEMLAT_MAX_NS:-160}
wait_memquiet() {
  local ok=0 lat waited=0
  while :; do
    lat=$(bash $HOME/jsr-data/ops/bench-cpuset.sh memlat 53)
    if awk -v l="$lat" -v m="$MEMLAT_MAX_NS" "BEGIN{exit !(l<=m)}"; then ok=$((ok+1)); else ok=0; fi
    if (( ok >= 2 )); then say "[b$b] memlat=$lat ns <= $MEMLAT_MAX_NS (waited ${waited}s) -> $id"; return; fi
    (( waited % 600 == 0 )) && say "[b$b] memlat=$lat ns > $MEMLAT_MAX_NS, waiting for memory-quiet host before $id"
    sleep 30; waited=$((waited+30))
  done
}
release_timing_lock() { if [[ $HAVE_TL == 1 ]]; then rm -f "$TL/owner"; rmdir "$TL" 2>/dev/null; HAVE_TL=0; fi; }
trap release_timing_lock EXIT
ARMS=(anchor730-live anchor730-zip v52-final-730 v60eng-final-730 v52-live-730 v60eng-live-730)
for b in 1 2 3 4 5 6 7 8; do
  k=$(( (b-1) % 6 )); order=("${ARMS[@]:$k}" "${ARMS[@]:0:$k}")
  if (( b % 2 == 0 )); then for ((i=0,j=5;i<j;i++,j--)); do t=${order[i]}; order[i]=${order[j]}; order[j]=$t; done; fi
  say "[b$b] BLOCK START order: ${order[*]}"
  for id in "${order[@]}"; do
    name="r12/b$b-r12-$id"
    if [[ -s runs/$name.json ]] && python3 -c "import json,sys;sys.exit(0 if json.load(open(sys.argv[1]))['clean_repetitions']['core']==1 else 1)" runs/$name.json; then say "[b$b] SKIP $id"; continue; fi
    for attempt in 1 2; do
      rm -rf "runs/out/$name"
      read -r -a args <<< "${cmdline[$id]//@N/$name}"
      while [[ -e $TL ]]; do say "[b$b] TIMING.lock present, waiting"; sleep 30; done
      wait_memquiet
      take_timing_lock
      until bash $R quiet 45 "${args[@]}" >> runs/r12/arm-$b-$id.log 2>&1; do
        rc=$?; say "[b$b] quiet wrapper rc=$rc for $id, retry in 60 s"; sleep 60
        [[ -s runs/$name.json ]] && break
      done
      release_timing_lock
      clean=$(python3 - "runs/$name.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
print(d.get("clean_repetitions",{}).get("core"), d.get("joules_per_audio_s"), d.get("cpu_s_per_audio_s"), ",".join(d.get("flags",[])))
PY
)
      say "[b$b] DONE $id attempt=$attempt core_clean/J/cpu/flags: $clean"
      if [[ ${clean%% *} == 1 ]]; then break; fi
      if [[ $attempt == 1 ]]; then
        say "[b$b] UNCLEAN core rep for $id; keeping it as .unclean and rerunning once"
        mv "runs/$name.json" "runs/$name.unclean.json"
        mv "runs/out/$name" "runs/out/$name.unclean"; mv "runs/series/b$b-r12-$id.json" "runs/series/b$b-r12-$id.unclean.json" 2>/dev/null
      fi
    done
  done
  say "[b$b] BLOCK DONE"
done
say "CAMPAIGN DONE"
