#!/bin/bash
# v5.3.0 x86 interim paired timing: published v5.2.0 vs main 1b5e43bb build, shipped bundle, 730 panel, pinned core.
cd ~/v6-assets
W=$(ls panel_local/*.wav | sort)
run() { # label bin mode block
  /usr/bin/time -f "%U %S %M" -o x86p/$1-$3-b$4.time taskset -c 118 $2 transcribe --json --mode $3 --model model/isosyll-model $W > x86p/$1-$3-b$4.jsonl 2>/dev/null
  echo "$4 $1 $3 $(cat x86p/$1-$3-b$4.time)"
}
mkdir -p x86p
for b in 1 2 3 4; do
  if [ $((b % 2)) = 1 ]; then run v52 ./v520/isosyll final $b; run v53 ./isosyll-main final $b; else run v53 ./isosyll-main final $b; run v52 ./v520/isosyll final $b; fi
done
for b in 1 2; do
  if [ $b = 1 ]; then run v52 ./v520/isosyll live $b; run v53 ./isosyll-main live $b; else run v53 ./isosyll-main live $b; run v52 ./v520/isosyll live $b; fi
done
echo X86-PAIRED-DONE
