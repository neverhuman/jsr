normaliser `ultra-en-wer-norm/v1` (`988c59acad87`), weights `01dbcb5f901d`

| system | dataset | WER % | S | D | I | ref words | utts | silence ins/h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | dev-clean | 2.63 | 179 | 21 | 24 | 8503 | 400 | n/a |
| A | dev-other | 6.54 | 303 | 39 | 47 | 5945 | 330 | n/a |
| A | **macro** | 4.59 | | | | | | |
| A | **pooled** | 4.24 | | | | | | |
| B | dev-clean | 2.78 | 188 | 23 | 25 | 8503 | 400 | n/a |
| B | dev-other | 6.29 | 288 | 48 | 38 | 5945 | 330 | n/a |
| B | **macro** | 4.53 | | | | | | |
| B | **pooled** | 4.22 | | | | | | |

Delta macro WER (B - A): -0.056 points (-1.2% relative), one-sided 95% bounds [-0.250, +0.135], 10000 replicates, seed 20261122
