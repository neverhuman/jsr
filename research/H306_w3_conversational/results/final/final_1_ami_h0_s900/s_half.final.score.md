normaliser `ultra-en-wer-norm/v1` (`988c59acad87`), weights `01dbcb5f901d`

| system | dataset | WER % | S | D | I | ref words | utts | silence ins/h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | dev-clean | 2.17 | 502 | 50 | 47 | 27632 | 1393 | n/a |
| A | dev-other | 6.99 | 1319 | 211 | 188 | 24564 | 1389 | n/a |
| A | **macro** | 4.58 | | | | | | |
| A | **pooled** | 4.44 | | | | | | |
| B | dev-clean | 2.18 | 496 | 50 | 56 | 27632 | 1393 | n/a |
| B | dev-other | 7.03 | 1326 | 185 | 215 | 24564 | 1389 | n/a |
| B | **macro** | 4.60 | | | | | | |
| B | **pooled** | 4.46 | | | | | | |

Delta macro WER (B - A): +0.022 points (+0.5% relative), one-sided 95% bounds [-0.052, +0.101], 10000 replicates, seed 20260101
