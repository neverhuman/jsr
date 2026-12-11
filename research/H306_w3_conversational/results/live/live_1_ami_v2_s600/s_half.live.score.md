normaliser `ultra-en-wer-norm/v1` (`988c59acad87`), weights `01dbcb5f901d`

| system | dataset | WER % | S | D | I | ref words | utts | silence ins/h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | dev-clean | 2.73 | 610 | 80 | 63 | 27632 | 1393 | n/a |
| A | dev-other | 8.47 | 1637 | 237 | 207 | 24564 | 1389 | n/a |
| A | **macro** | 5.60 | | | | | | |
| A | **pooled** | 5.43 | | | | | | |
| B | dev-clean | 2.76 | 617 | 71 | 74 | 27632 | 1393 | n/a |
| B | dev-other | 8.68 | 1648 | 229 | 254 | 24564 | 1389 | n/a |
| B | **macro** | 5.72 | | | | | | |
| B | **pooled** | 5.54 | | | | | | |

Delta macro WER (B - A): +0.118 points (+2.1% relative), one-sided 95% bounds [+0.015, +0.230], 10000 replicates, seed 20260101
