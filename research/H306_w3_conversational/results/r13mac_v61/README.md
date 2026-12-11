# R13-mac (`v6.1.0` / H306 G4 Mac Energy Gate) — 8-Block Counterbalanced Receipts

Official 8-block AB/BA per-process energy and parity verification for `v6.1.0` on Apple Silicon (M3 Ultra, `xbabe4`, quiet host), comparing shipped `v6.0.0` vs `main (755f831b)` `aarch64-apple-darwin` release builds on the identical shipped `v6.0.0` model bundle (`MANIFEST` `23853096d190`) across the full `730`-utterance LibriSpeech DEV panel (`5,259.56` audio-s).

## Protocol

- **Metric:** macOS `proc_pid_rusage` (`RUSAGE_INFO_V6`: `ri_energy_nj`, `ri_user_time + ri_system_time`, `ri_phys_footprint`), sampled every `50 ms` until process exit, `10 s` cooldown between arms.
- **Design:** `8` counterbalanced blocks × `4` arms (`v600-live`, `main-live`, `v600-final`, `main-final`), `32 / 32` runs `rc = 0`.
- **Gate (`H306 G4` Mac half):** median within-block energy ratio `<= 1.00×`, at most `2 / 8` blocks `> 1.03×`, and exact `730 / 730` transcript parity in both modes.

## Summary Results — **PASS (Both Modes)**

| Mode | Blocks | Median Energy Ratio (`main / v6.0.0`) | Range (`min..max`) | Blocks `> 1.03` | Blocks `< 1.00` | Median CPU Ratio | Median Wall Ratio | Max Phys Footprint (`main` vs `v6.0.0`) | Transcript Diffs (`16 × 730`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`live`** | `8 / 8` | **`0.9854×` (`−1.46%`)** | `0.9376..0.9887` | **`0 / 8`** | **`8 / 8`** | **`0.9834×` (`−1.66%`)** | **`0.9842×`** | `370.9 vs 371.1 MB` | **`0 / 11,680` (`730/730`)** |
| **`final`** | `8 / 8` | **`0.9868×` (`−1.32%`)** | `0.9709..1.0001` | **`0 / 8`** | **`7 / 8`** | **`0.9840×` (`−1.60%`)** | **`0.9833×`** | `446.7 vs 446.7 MB` | **`0 / 11,680` (`730/730`)** |

## Artifacts

- [`r13mac_8block_receipts.jsonl`](r13mac_8block_receipts.jsonl): raw per-run receipts (all 32 runs).
- [`r13mac_8block_analysis.json`](r13mac_8block_analysis.json): within-block paired ratios and exact 730-utt text parity check.
- [`SHA256SUMS`](SHA256SUMS): SHA-256 integrity hashes for all receipts.
