normaliser `ultra-en-wer-norm/v1` (`988c59acad87`), weights `01dbcb5f901d`

| system | dataset | WER % | S | D | I | ref words | utts | silence ins/h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | dev-clean | 2.66 | 180 | 22 | 24 | 8503 | 400 | n/a |
| A | dev-other | 6.44 | 303 | 38 | 42 | 5945 | 330 | n/a |
| A | **macro** | 4.55 | | | | | | |
| A | **pooled** | 4.22 | | | | | | |
| B | dev-clean | 2.65 | 180 | 21 | 24 | 8503 | 400 | n/a |
| B | dev-other | 6.44 | 305 | 37 | 41 | 5945 | 330 | n/a |
| B | **macro** | 4.54 | | | | | | |
| B | **pooled** | 4.21 | | | | | | |

Delta macro WER (B - A): -0.006 points (-0.1% relative), one-sided 95% bounds [-0.106, +0.097], 10000 replicates, seed 20261122
