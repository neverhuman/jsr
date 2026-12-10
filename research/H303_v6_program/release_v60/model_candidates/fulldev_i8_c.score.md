normaliser `ultra-en-wer-norm/v1` (`988c59acad87`), weights `01dbcb5f901d`

| system | dataset | WER % | S | D | I | ref words | utts | silence ins/h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | dev-clean | 2.52 | 542 | 77 | 63 | 27059 | 1310 | n/a |
| A | dev-other | 5.90 | 1272 | 140 | 169 | 26799 | 1475 | n/a |
| A | **macro** | 4.21 | | | | | | |
| A | **pooled** | 4.20 | | | | | | |
| B | dev-clean | 2.49 | 531 | 79 | 64 | 27059 | 1310 | n/a |
| B | dev-other | 5.73 | 1226 | 152 | 157 | 26799 | 1475 | n/a |
| B | **macro** | 4.11 | | | | | | |
| B | **pooled** | 4.10 | | | | | | |

Delta macro WER (B - A): -0.101 points (-2.4% relative), one-sided 95% bounds [-0.176, -0.022], 10000 replicates, seed 20261122
