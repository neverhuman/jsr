normaliser `ultra-en-wer-norm/v1` (`988c59acad87`), weights `01dbcb5f901d`

| system | dataset | WER % | S | D | I | ref words | utts | silence ins/h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | dev-clean | 2.34 | 1044 | 127 | 110 | 54691 | 2703 | n/a |
| A | dev-other | 6.42 | 2591 | 351 | 357 | 51363 | 2864 | n/a |
| A | **macro** | 4.38 | | | | | | |
| A | **pooled** | 4.32 | | | | | | |
| B | dev-clean | 2.35 | 1043 | 134 | 110 | 54691 | 2703 | n/a |
| B | dev-other | 6.40 | 2572 | 372 | 341 | 51363 | 2864 | n/a |
| B | **macro** | 4.37 | | | | | | |
| B | **pooled** | 4.31 | | | | | | |

Delta macro WER (B - A): -0.008 points (-0.2% relative), one-sided 95% bounds [-0.067, +0.053], 10000 replicates, seed 20261122
