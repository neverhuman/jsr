normaliser `ultra-en-wer-norm/v1` (`988c59acad87`), weights `01dbcb5f901d`

| system | dataset | WER % | S | D | I | ref words | utts | silence ins/h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | dev-clean | 2.81 | 192 | 24 | 23 | 8503 | 400 | n/a |
| A | dev-other | 6.44 | 296 | 41 | 46 | 5945 | 330 | n/a |
| A | **macro** | 4.63 | | | | | | |
| A | **pooled** | 4.31 | | | | | | |
| B | dev-clean | 2.80 | 192 | 23 | 23 | 8503 | 400 | n/a |
| B | dev-other | 6.43 | 294 | 42 | 46 | 5945 | 330 | n/a |
| B | **macro** | 4.61 | | | | | | |
| B | **pooled** | 4.29 | | | | | | |

Delta macro WER (B - A): -0.014 points (-0.3% relative), one-sided 95% bounds [-0.078, +0.045], 10000 replicates, seed 20261122
