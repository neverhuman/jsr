# qualify: s16_live_fp32_hero_s600_int8 (live)

**Verdict: regression** (rule: win = S-half and full-DEV upper < 0; regression = either lower > 0). Shipped decoder, paired vs the released bundle, seed 20261122.

| set | utts | baseline pooled | candidate pooled | macro delta pp | one-sided 95% bounds |
|---|---:|---:|---:|---:|---|
| s | 2782 | 5.43 | 5.61 | +0.185 | [+0.109, +0.267] |
| c | 2785 | 5.22 | 5.30 | +0.074 | [+0.014, +0.139] |
| full | 5567 | 5.32 | 5.45 | +0.128 | [+0.078, +0.181] |

CPU proxy (sum of decode-process CPU s / audio s, parallel, unpinned; not an energy claim): baseline 0.8577, candidate 1.0517, ratio 1.226.

Binary `938cff87aa1b`, baseline MANIFEST `23853096d190`, candidate MANIFEST `76f3f33ce97d`.
