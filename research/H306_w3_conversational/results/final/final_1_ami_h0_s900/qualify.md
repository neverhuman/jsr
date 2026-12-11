# qualify: final_ami_h0_s900.bundle (final)

**Verdict: no-win** (rule: win = S-half and full-DEV upper < 0; regression = either lower > 0). Shipped decoder, paired vs the released bundle, seed 20261122.

| set | utts | baseline pooled | candidate pooled | macro delta pp | one-sided 95% bounds |
|---|---:|---:|---:|---:|---|
| s | 2782 | 4.44 | 4.46 | +0.022 | [-0.051, +0.102] |
| c | 2785 | 4.20 | 4.14 | -0.060 | [-0.180, +0.057] |
| full | 5567 | 4.32 | 4.30 | -0.021 | [-0.096, +0.051] |

CPU proxy (sum of decode-process CPU s / audio s, parallel, unpinned; not an energy claim): baseline 0.0605, candidate 0.1064, ratio 1.757.

Binary `938cff87aa1b`, baseline MANIFEST `23853096d190`, candidate MANIFEST `9a101a0ccbeb`.
