# qualify: s16_live_hero_s600_ema_int8 (live)

**Verdict: regression** (rule: win = S-half and full-DEV upper < 0; regression = either lower > 0). Shipped decoder, paired vs the released bundle, seed 20261122.

| set | utts | baseline pooled | candidate pooled | macro delta pp | one-sided 95% bounds |
|---|---:|---:|---:|---:|---|
| s | 2782 | 5.43 | 5.61 | +0.185 | [+0.083, +0.295] |
| c | 2785 | 5.22 | 5.25 | +0.032 | [-0.061, +0.129] |
| full | 5567 | 5.32 | 5.43 | +0.105 | [+0.029, +0.182] |

CPU proxy (sum of decode-process CPU s / audio s, parallel, unpinned; not an energy claim): baseline 0.8577, candidate 1.0440, ratio 1.217.

Binary `938cff87aa1b`, baseline MANIFEST `23853096d190`, candidate MANIFEST `ff52b81ed7a9`.
