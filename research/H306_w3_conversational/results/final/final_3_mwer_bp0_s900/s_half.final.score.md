normaliser `ultra-en-wer-norm/v1` (`988c59acad87`), weights `01dbcb5f901d`

| system | dataset | WER % | S | D | I | ref words | utts | silence ins/h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | dev-clean | 2.17 | 502 | 50 | 47 | 27632 | 1393 | n/a |
| A | dev-other | 6.99 | 1319 | 211 | 188 | 24564 | 1389 | n/a |
| A | **macro** | 4.58 | | | | | | |
| A | **pooled** | 4.44 | | | | | | |
| B | dev-clean | 2.24 | 507 | 54 | 57 | 27632 | 1393 | n/a |
| B | dev-other | 7.10 | 1337 | 197 | 210 | 24564 | 1389 | n/a |
| B | **macro** | 4.67 | | | | | | |
| B | **pooled** | 4.53 | | | | | | |

Delta macro WER (B - A): +0.087 points (+1.9% relative), one-sided 95% bounds [+0.017, +0.164], 10000 replicates, seed 20260101
