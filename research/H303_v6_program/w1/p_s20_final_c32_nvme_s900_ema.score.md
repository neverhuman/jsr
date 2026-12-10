normaliser `ultra-en-wer-norm/v1` (`988c59acad87`), weights `01dbcb5f901d`

| system | dataset | WER % | S | D | I | ref words | utts | silence ins/h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | dev-clean | 2.63 | 179 | 21 | 24 | 8503 | 400 | n/a |
| A | dev-other | 6.54 | 303 | 39 | 47 | 5945 | 330 | n/a |
| A | **macro** | 4.59 | | | | | | |
| A | **pooled** | 4.24 | | | | | | |
| B | dev-clean | 2.93 | 196 | 26 | 27 | 8503 | 400 | n/a |
| B | dev-other | 6.36 | 293 | 43 | 42 | 5945 | 330 | n/a |
| B | **macro** | 4.64 | | | | | | |
| B | **pooled** | 4.34 | | | | | | |

Delta macro WER (B - A): +0.054 points (+1.2% relative), one-sided 95% bounds [-0.153, +0.264], 10000 replicates, seed 20261122
