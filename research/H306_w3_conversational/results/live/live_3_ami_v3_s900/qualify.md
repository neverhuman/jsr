# qualify: v3_s900.bundle (live)

**Verdict: regression** (rule: win = S-half and full-DEV upper < 0; regression = either lower > 0). Shipped decoder, paired vs the released bundle, seed 20261122.

| set | utts | baseline pooled | candidate pooled | macro delta pp | one-sided 95% bounds |
|---|---:|---:|---:|---:|---|
| s | 2782 | 5.43 | 5.56 | +0.132 | [+0.024, +0.247] |
| c | 2785 | 5.22 | 5.35 | +0.130 | [+0.045, +0.228] |
| full | 5567 | 5.32 | 5.45 | +0.131 | [+0.062, +0.204] |

CPU proxy (sum of decode-process CPU s / audio s, parallel, unpinned; not an energy claim): baseline 0.8577, candidate 0.8305, ratio 0.968.

Binary `938cff87aa1b`, baseline MANIFEST `23853096d190`, candidate MANIFEST `0595e8de8460`.
