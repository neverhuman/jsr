
## 2026-12-10 afternoon: S-20 c32 final-tier exports, 730 panel, shipped final pipeline, paired vs v4.2.0 final (4.24%)

| export (`p_<name>.score.md`) | clean | other | pooled | Δ pp [one-sided 95%] |
|---|---|---|---|---|
| s20_final_c32_s300_ema (`p_c32s300`) | 2.83 | 6.39 | 4.30 | +0.024 [−0.175, +0.229] |
| s20_final_c32_nvme_s600_ema | 2.70 | 6.39 | 4.22 | −0.040 [−0.245, +0.161] |
| s20_final_c32_nvme_s900_ema | 2.93 | 6.36 | 4.34 | +0.054 [−0.153, +0.264] |
| s20_final_c32_clean_s200_ema | 2.80 | 6.46 | 4.31 | +0.040 [−0.166, +0.244] |
| s20_final_c32_clean_s400_ema | 2.79 | 6.29 | 4.23 | −0.050 [−0.212, +0.115] |
| s20_final_c32_clean_s600_ema | 2.83 | 6.22 | 4.23 | −0.060 [−0.219, +0.099] |
| s20_final_v6_soup1_w4 | 2.78 | 6.29 | 4.22 | −0.056 [−0.250, +0.135] |
| s20_final_v6_soup1_ffnw4 | 2.72 | 6.19 | 4.15 | −0.135 [−0.329, +0.053] |
| nvme_s600 latent, FFN W4 + INT8 attn/conv (`p_hyb_nvme600`) | 2.73 | 6.26 | 4.18 | −0.096 [−0.273, +0.077] |
| nvme_s600 latent, all INT8 (`p_i8_nvme600`) | 2.62 | 6.31 | 4.14 | −0.124 [−0.277, +0.025] |

`s20_final_c32_nvme_s300_ema` was not scored on the panel. Scores: `ultra-score` pinned, seed 20261122,
10,000 replicates. The panel is description, not selection; none of these clears the frozen G2/G4 gates.
