normaliser `ultra-en-wer-norm/v1` (`988c59acad87`), weights `01dbcb5f901d`

| system | dataset | WER % | S | D | I | ref words | utts | silence ins/h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | dev-clean | 2.63 | 179 | 21 | 24 | 8503 | 400 | n/a |
| A | dev-other | 6.54 | 303 | 39 | 47 | 5945 | 330 | n/a |
| A | **macro** | 4.59 | | | | | | |
| A | **pooled** | 4.24 | | | | | | |
| B | dev-clean | 2.73 | 183 | 24 | 25 | 8503 | 400 | n/a |
| B | dev-other | 6.26 | 288 | 47 | 37 | 5945 | 330 | n/a |
| B | **macro** | 4.49 | | | | | | |
| B | **pooled** | 4.18 | | | | | | |

Delta macro WER (B - A): -0.096 points (-2.1% relative), one-sided 95% bounds [-0.273, +0.077], 10000 replicates, seed 20261122
