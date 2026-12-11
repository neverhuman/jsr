# qualify: wise50_s900.bundle (live)

**Verdict: no-win** (rule: win = S-half and full-DEV upper < 0; regression = either lower > 0). Shipped decoder, paired vs the released bundle, seed 20261122.

| set | utts | baseline pooled | candidate pooled | macro delta pp | one-sided 95% bounds |
|---|---:|---:|---:|---:|---|
| s | 2782 | 5.43 | 5.49 | +0.060 | [-0.006, +0.129] |
| c | 2785 | 5.22 | 5.22 | +0.000 | [-0.044, +0.050] |
| full | 5567 | 5.32 | 5.35 | +0.029 | [-0.011, +0.071] |

CPU proxy (sum of decode-process CPU s / audio s, parallel, unpinned; not an energy claim): baseline 0.8577, candidate 0.7271, ratio 0.848.

Binary `938cff87aa1b`, baseline MANIFEST `23853096d190`, candidate MANIFEST `2e05050e23fc`.
