normaliser `ultra-en-wer-norm/v1` (`988c59acad87`), weights `01dbcb5f901d`

| system | dataset | WER % | S | D | I | ref words | utts | silence ins/h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | dev-clean | 3.14 | 215 | 29 | 23 | 8503 | 400 | n/a |
| A | dev-other | 8.07 | 385 | 45 | 50 | 5945 | 330 | n/a |
| A | **macro** | 5.61 | | | | | | |
| A | **pooled** | 5.17 | | | | | | |
| B | dev-clean | 3.15 | 216 | 29 | 23 | 8503 | 400 | n/a |
| B | dev-other | 8.02 | 378 | 50 | 49 | 5945 | 330 | n/a |
| B | **macro** | 5.59 | | | | | | |
| B | **pooled** | 5.16 | | | | | | |

Delta macro WER (B - A): -0.019 points (-0.3% relative), one-sided 95% bounds [-0.099, +0.062], 10000 replicates, seed 20261122
