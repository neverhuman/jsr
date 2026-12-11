normaliser `ultra-en-wer-norm/v1` (`988c59acad87`), weights `01dbcb5f901d`

| system | dataset | WER % | S | D | I | ref words | utts | silence ins/h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | dev-clean | 2.17 | 502 | 50 | 47 | 27632 | 1393 | n/a |
| A | dev-other | 6.99 | 1319 | 211 | 188 | 24564 | 1389 | n/a |
| A | **macro** | 4.58 | | | | | | |
| A | **pooled** | 4.44 | | | | | | |
| B | dev-clean | 2.28 | 521 | 56 | 52 | 27632 | 1393 | n/a |
| B | dev-other | 7.08 | 1340 | 200 | 199 | 24564 | 1389 | n/a |
| B | **macro** | 4.68 | | | | | | |
| B | **pooled** | 4.54 | | | | | | |

Delta macro WER (B - A): +0.097 points (+2.1% relative), one-sided 95% bounds [+0.001, +0.197], 10000 replicates, seed 20260101
