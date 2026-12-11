normaliser `ultra-en-wer-norm/v1` (`988c59acad87`), weights `01dbcb5f901d`

| system | dataset | WER % | S | D | I | ref words | utts | silence ins/h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | dev-clean | 2.73 | 610 | 80 | 63 | 27632 | 1393 | n/a |
| A | dev-other | 8.47 | 1637 | 237 | 207 | 24564 | 1389 | n/a |
| A | **macro** | 5.60 | | | | | | |
| A | **pooled** | 5.43 | | | | | | |
| B | dev-clean | 2.74 | 610 | 79 | 68 | 27632 | 1393 | n/a |
| B | dev-other | 8.58 | 1640 | 228 | 239 | 24564 | 1389 | n/a |
| B | **macro** | 5.66 | | | | | | |
| B | **pooled** | 5.49 | | | | | | |

Delta macro WER (B - A): +0.060 points (+1.1% relative), one-sided 95% bounds [-0.007, +0.129], 10000 replicates, seed 20260101
