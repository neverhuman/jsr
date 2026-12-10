#!/bin/bash
# Live-mode CPU diagnostic: v5.2.0 vs release head vs release head without glibc mmap pin. 6 rotated blocks, pinned core 118.
cd ~/v6-assets; mkdir -p x86l
W=$(ls panel_local/*.wav | sort)
A=(v52:./v520/isosyll rel:./isosyll-rel nopin:./isosyll-nopin)
for b in 1 2 3 4 5 6; do
  k=$(( (b-1) % 3 )); ord=("${A[@]:$k}" "${A[@]:0:$k}")
  [ $((b % 2)) = 0 ] && ord=("${ord[2]}" "${ord[1]}" "${ord[0]}")
  for x in "${ord[@]}"; do n=${x%%:*}; bin=${x#*:}
    /usr/bin/time -f "%U %S %M" -o x86l/$n-b$b.time taskset -c 118 $bin transcribe --json --mode live --model model/isosyll-model $W > x86l/$n-b$b.jsonl 2>/dev/null
    echo "$b $n $(cat x86l/$n-b$b.time)"; sleep 5
  done
done
echo X86-LIVE-DONE
