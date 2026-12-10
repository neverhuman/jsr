normaliser `ultra-en-wer-norm/v1` (`988c59acad87`), weights `01dbcb5f901d`

| system | dataset | WER % | S | D | I | ref words | utts | silence ins/h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | dev-clean | 3.08 | 207 | 31 | 24 | 8503 | 400 | n/a |
| A | dev-other | 7.94 | 375 | 49 | 48 | 5945 | 330 | n/a |
| A | **macro** | 5.51 | | | | | | |
| A | **pooled** | 5.08 | | | | | | |
| B | dev-clean | 3.22 | 214 | 33 | 27 | 8503 | 400 | n/a |
| B | dev-other | 8.36 | 396 | 53 | 48 | 5945 | 330 | n/a |
| B | **macro** | 5.79 | | | | | | |
| B | **pooled** | 5.34 | | | | | | |

Delta macro WER (B - A): +0.281 points (+5.1% relative), one-sided 95% bounds [+0.082, +0.474], 10000 replicates, seed 20261122
