# H308 — Early-Stage Joint Multi-Domain Distillation: Findings

**Verdict: NO PROMOTION (`G3` LibriSpeech DEV S-half failed on all 4 DEV-scored checkpoints; `0` sealed `O15`/LibriSpeech test reads spent).**

`H308` tested whether training the shipped `S-16` (`16×384`, 59.6 MB INT8, `fp32_kinds=[]`) architecture from pre-v6, pre-convergence trunks (`H111/a2-ema-seed.pt` and `H71/rc2-ema-seed.pt`) on joint `LibriSpeech 960h + AMI-IHM + VoxPopuli-EN` could clear `G1` (`>= 10%` rel AMI drop), `G2` (VoxPopuli non-regression), and `G3` (`LibriSpeech DEV S-half UCB <= +0.087 pp`) simultaneously at `~1.00×` active energy.

**Core scientific finding:** Even with `80%` LibriSpeech replay, dual online teachers (`Parakeet-0.6B` + `Nemotron-0.6B`), `ARPA-X v2`, `ETM-KD`, `InterCTC`, MWER, and `50/50` WiSE-FT with shipped `H247`, bare `S-16` hits a hard **capacity Pareto wall** against the 6-seed LibriSpeech-specialist soups (`H247` live / `F3` final). Multi-domain gains are large and reproducible (`−13.7%` rel AMI, `−6.4%` rel VoxPopuli on `realworld_dev`), but every single `S-16` multi-domain checkpoint regressed LibriSpeech DEV S-half by `+0.091` to `+0.251 pp` (`UCB +0.171..+0.370 pp > +0.087 pp`). This cleanly closes bare `S-16` multi-domain retraining and motivates:

1. **`v6.2.0` (`H313` live end-of-utterance reranking):** cuts live WER across all 3 domains simultaneously (`S-half −0.531 pp`, `AMI −1.166 pp`, `VoxPopuli −0.902 pp`) on shipped weights for `1.0773×` Apple M3 Ultra energy.
2. **`H314` (`research/H314_capacity_20pct_power/`):** grows encoder depth (`S-20` Final `1.138×` Zen 2 / `1.152×` M3 Ultra, `S-17` Live stacked with `H313`) from zero-drift `grow_depth(F3, 16→20)` / `grow_depth(H247, 16→17)` within the owner's `<= 1.20×` active energy policy.

---

## 1. Unscored Speaker-Disjoint TRAIN-Holdout Early-Kill Monitor (Zero DEV Reads)

All arms were evaluated at steps `500`, `1,000`, `1,500`, `2,000` on the SHA-pinned 910-utt speaker-disjoint TRAIN-holdout (`ls_train_other`, `ami_train`, `voxpopuli_train`, `44` excluded speakers, shipped `v6.1.0` `isosyll` + `whisper_normalizer 1.0.1` + `ultra-score`).

### 1.1 Early-Killed Arms (Stopped at Step 1,000 — `0` DEV Slots Spent)

| Arm | Init & Mix | Step | `ls_train_other` | `ami_train` | `voxpopuli_train` | Outcome |
|---|---|---:|---:|---:|---:|---|
| *Baseline (`v6.1.0` Live `H247`)* | — | — | `0.6166%` | `48.9176%` | `22.5597%` | Baseline |
| `h308_live_a2_joint` (Slot 1, seed `30811`) | `H111/a2`, `65/20/15`, `lr 3e-5` | `500` | `0.6372%` | `44.6259%` | `21.1497%` | — |
| `h308_live_a2_joint` | `H111/a2`, `65/20/15`, `lr 3e-5` | `1,000` | `0.7503%` | `42.2712%` (`−13.6%`) | `19.9566%` (`−11.5%`) | **Early-killed (§4 Rule 1(b))**; led to Amendment 1 (`LS 0.80`) |
| `h308_live_rc2_joint` (Slot 2, seed `30812`) | `H71/rc2`, `65/20/15`, `lr 4e-5` | `500` | `0.6475%` | `45.3855%` | `21.6455%` | — |
| `h308_live_rc2_joint` | `H71/rc2`, `65/20/15`, `lr 4e-5` | `1,000` | `0.6680%` | `41.5116%` (`−15.1%`) | `19.6312%` (`−13.0%`) | **Early-killed (§4 Rule 1(b))**; led to Amendment 2 (`+0.10 pp` noise floor + `rc2_ls80`) |

### 1.2 Full-Length Arms That Cleared Step-1,000 Holdout

| Arm | Mode | Step | INT8 SHA-256 | `ls_train_other` | `ami_train` | `voxpopuli_train` |
|---|---|---:|---|---:|---:|---:|
| *Baseline (`v6.1.0` Live `H247`)* | Live | — | `c35b7c0a…` | `0.6166%` | `48.9176%` | `22.5597%` |
| `h308_live_a2_ls80` (Slot `1'`, seed `30813`) | Live | `500` | `9cfed024…` | `0.5858%` | `45.6893%` | `22.1568%` |
| `h308_live_a2_ls80` | Live | `1,000` | `31d65452…` | `0.5961%` | `43.2207%` | `21.0257%` |
| `h308_live_a2_ls80` | Live | `1,500` | `bde3042e…` | `0.5344%` | `43.0687%` | `20.9792%` |
| **`h308_live_a2_ls80`** | **Live** | **`2,000`** | **`d8a9107e…`** | **`0.5344%`** | **`43.0308%` (`−12.0%`)** | **`20.8863%` (`−7.4%`)** |
| `h308_live_rc2_ls80` (Slot `2'`, seed `30814`) | Live | `500` | `e9292c8d…` | `0.5447%` | `45.4615%` | `22.0948%` |
| `h308_live_rc2_ls80` | Live | `1,000` | `c3bd69cb…` | `0.5755%` | `43.9043%` | `20.5609%` |
| `h308_live_rc2_ls80` | Live | `1,500` | `fd566b3e…` | `0.5961%` | `42.7649%` | `20.1116%` |
| **`h308_live_rc2_ls80`** | **Live** | **`2,000`** | **`bf085b1b…`** | **`0.6269%`** | **`43.2966%` (`−11.5%`)** | **`20.1580%` (`−10.6%`)** |
| *Baseline (`v6.1.0` Final `F3`)* | Final | — | `shipped` | `0.5447%` | `44.3600%` | `19.3368%` |
| `h308_final_a2_ls80` (Slot `1'`, seed `30823`) | Final | `500` | `b056c24a…` | `0.5344%` | `42.0433%` | `18.8100%` |
| `h308_final_a2_ls80` | Final | `1,000` | `7201206a…` | `0.5653%` | `41.6635%` | `18.6551%` |
| `h308_final_a2_ls80` | Final | `1,500` | `7ae63d10…` | `0.5755%` | `40.5621%` | `17.7719%` |
| **`h308_final_a2_ls80`** | **Final** | **`2,000`** | **`1ea239e4…`** | **`0.5755%`** | **`40.1823%` (`−9.4%`)** | **`17.7874%` (`−8.0%`)** |

---

## 2. Official DEV Qualification Results (All 4 Scored Checkpoints)

Every DEV score used shipped `isosyll`, `ultra-score` (`seed 20261122`, 10,000 speaker-clustered replicates), and pinned `whisper_normalizer 1.0.1` for `realworld_dev`.

| Mode & Slot | Candidate | MANIFEST | `G1` AMI (`12,207` utts) | `G2` VoxPopuli (`1,753` utts) | `G3` LS S-half Δ macro [95%] | LS C-half / Full Δ macro | Pinned CPU | Verdict |
|---|---|---|---|---|---|---|---|---|
| **Live `1/4`** | `h308_live_a2_ls80` `s2000` | `520971c4…` | **`38.67%` vs `44.81%`** (`−6.133 pp [−7.139, −5.276]`, `−13.7%` rel) **✅** | **`19.46%` vs `20.80%`** (`−1.340 pp [−1.520, −1.167]`, `−6.4%` rel) **✅** | **`+0.138 pp [+0.035, +0.237]`** **❌** | `+0.117` / `+0.127` pp | `1.0081×` (core 121) | **FAIL (`G3`)** |
| **Live `2/4`** | `h308_live_wise50` (`0.5×a2_ls80 + 0.5×H247`) | `e3e99867…` | *(not spent; failed `G3` first)* | *(not spent)* | **`+0.091 pp [+0.008, +0.171]`** **❌** | `+0.056` / `+0.073` pp | — | **FAIL (`G3`)** |
| **Live `3/4`** | `h308_live_rc2_ls80` `s2000` | `b783881e…` | *(not spent; failed `G3` first)* | *(not spent)* | **`+0.251 pp [+0.128, +0.370]`** **❌** | `+0.201` / `+0.225` pp | — | **FAIL (`G3`); Live 3-strike kill** |
| **Final `1/4`** | `h308_final_a2_ls80` `s2000` | `f6adb135…` | *(not spent; failed `G3` first)* | *(not spent)* | **`+0.195 pp [+0.103, +0.291]`** **❌** | `+0.052` / `+0.122` pp | — | **FAIL (`G3`); Closed for `H314`** |

### Why We Closed Final After Slot `1/4`
`h308_final_a2_ls80` exhibited the exact same LibriSpeech S-half regression (`+0.195 pp [+0.103, +0.291]`) seen across all three `S-16` live slots (`+0.091..+0.251 pp`) and all six `H306` Wave 3 late-stage `S-16` slots. Rather than burning additional GPU hours on `S-16` `rc2` (which trailed `a2_ls80` by `+0.11 pp` in Live), we closed `H308` cleanly under budget (`3/4` Live slots, `1/4` Final slots, `0` sealed test reads) and pivoted directly to **`H314`** (`grow_depth(F3, 16→20)` zero-drift `S-20` Final at `1.138×` Zen 2 / `1.152×` M3 Ultra `<= 1.20×`), which starts at `0/20` step-0 exact identity to shipped `F3` with `+25%` encoder depth capacity.

---

## 3. Receipt Paths (Host H0 Archive)

- Live Slot `1'` (`a2_ls80`): `/mnt/xbabe3-external/jsr/h308/qualify/live_a2_ls80_s2000/`, `/mnt/xbabe3-external/jsr/h308/qualify_a2_ls80_s2000/`, `/mnt/xbabe3-external/jsr/realworld_dev/hyps/h308_live_a2_ls80_s2000/`
- Live Slot `3` (`wise50`): `/mnt/xbabe3-external/jsr/h308/qualify/live_wise50/`
- Live Slot `2'` (`rc2_ls80`): `/mnt/xbabe3-external/jsr/h308/qualify/live_rc2_ls80_s2000/`
- Final Slot `1'` (`a2_ls80`): `/mnt/xbabe3-external/jsr/h308/qualify/final_a2_ls80_s2000/`
