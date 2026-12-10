normaliser `ultra-en-wer-norm/v1` (`988c59acad87`), weights `01dbcb5f901d`

| system | dataset | WER % | S | D | I | ref words | utts | silence ins/h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | dev-clean | 2.69 | 185 | 22 | 22 | 8503 | 400 | n/a |
| A | dev-other | 6.46 | 300 | 40 | 44 | 5945 | 330 | n/a |
| A | **macro** | 4.58 | | | | | | |
| A | **pooled** | 4.24 | | | | | | |
| B | dev-clean | 2.62 | 180 | 20 | 23 | 8503 | 400 | n/a |
| B | dev-other | 6.56 | 305 | 37 | 48 | 5945 | 330 | n/a |
| B | **macro** | 4.59 | | | | | | |
| B | **pooled** | 4.24 | | | | | | |

Delta macro WER (B - A): +0.015 points (+0.3% relative), one-sided 95% bounds [-0.068, +0.097], 10000 replicates, seed 20261122
