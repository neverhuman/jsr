# qualify: s16_live_v6_peak_soup_int8 (live)

**Verdict: regression** (rule: win = S-half and full-DEV upper < 0; regression = either lower > 0). Shipped decoder, paired vs the released bundle, seed 20261122.

| set | utts | baseline pooled | candidate pooled | macro delta pp | one-sided 95% bounds |
|---|---:|---:|---:|---:|---|
| s | 2782 | 5.43 | 5.55 | +0.126 | [+0.055, +0.194] |
| c | 2785 | 5.22 | 5.26 | +0.039 | [-0.022, +0.100] |
| full | 5567 | 5.32 | 5.41 | +0.082 | [+0.033, +0.129] |

CPU proxy (sum of decode-process CPU s / audio s, parallel, unpinned; not an energy claim): baseline 0.8577, candidate 0.8506, ratio 0.992.

Binary `938cff87aa1b`, baseline MANIFEST `23853096d190`, candidate MANIFEST `c7eb6e3437c3`.
