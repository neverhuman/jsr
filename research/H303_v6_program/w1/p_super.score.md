normaliser `ultra-en-wer-norm/v1` (`988c59acad87`), weights `01dbcb5f901d`

| system | dataset | WER % | S | D | I | ref words | utts | silence ins/h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | dev-clean | 2.63 | 179 | 21 | 24 | 8503 | 400 | n/a |
| A | dev-other | 6.54 | 303 | 39 | 47 | 5945 | 330 | n/a |
| A | **macro** | 4.59 | | | | | | |
| A | **pooled** | 4.24 | | | | | | |
| B | dev-clean | 2.83 | 191 | 24 | 26 | 8503 | 400 | n/a |
| B | dev-other | 6.48 | 294 | 46 | 45 | 5945 | 330 | n/a |
| B | **macro** | 4.66 | | | | | | |
| B | **pooled** | 4.33 | | | | | | |

Delta macro WER (B - A): +0.066 points (+1.4% relative), one-sided 95% bounds [-0.113, +0.244], 10000 replicates, seed 20261122
