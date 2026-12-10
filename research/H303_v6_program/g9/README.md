# H303 G9: silence energy

- `g9_replay_m3ultra.json`: file-replay proxy on xbabe4 (headless M3 Ultra, no input device). auto/off = 0.056x (v6),
  0.055x (v5.2.0). It does not exercise CoreAudio capture.
- **G9 proper (microphone path) is still unmeasured.** It needs a Mac with a microphone in a quiet room. Run each line
  twice and alternate the binaries; the window is t = 8..58 s:

```bash
cp mac_g9_py.txt mac_g9.py
for b in ./isosyll-v5.2.0 ./isosyll-v6; do for s in auto off; do
  python3 mac_g9.py $b <model dir> mic $s 8 58; done; done
```

  G9 passes if v6 auto/off <= 0.15 (the PREREG bar). The model must be the shipped v4.2.0 bundle for both binaries.
