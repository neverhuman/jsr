# H303 G10: cross-ISA transcript parity (PASS)

`g10_parity.json` is the receipt. The same 730 panel files were decoded with one `isosyll transcribe --json` process
per run on x86-64 glibc, x86-64 musl (static) and aarch64 macOS (NEON + i8mm). Every transcript is byte-identical
across the three platforms, in final and live mode, for both the shipped v4.2.0 bundle and the v6 W4 bundles (S-20 W4
final; S-16 W4 live cost proxy). The W4 models route differently per ISA: x86 uses W4 at every row count, and NEON
uses W4 for M <= 2 and the bit-exact INT8 oracle above. The words are identical anyway, because the mid-rise W4
code is a legal INT8 code. The per-file transcripts (`<platform>.<config>.jsonl`) are kept beside the receipt.
