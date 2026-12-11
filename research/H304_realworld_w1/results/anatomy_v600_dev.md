# H304 real-world error anatomy, v6.0.0 (dev halves)

### ami final

WER 40.25% over 94,422 reference words: substitutions 17.96, deletions 18.68, insertions 3.61 (points of WER).

| Duration | ref words | WER | sub | del | ins |
|---|---:|---:|---:|---:|---:|
| 0-2s | 18,969 | 63.09 | 23.46 | 36.03 | 3.60 |
| 2-5s | 36,737 | 39.10 | 18.13 | 17.58 | 3.38 |
| 5-10s | 35,594 | 30.25 | 15.15 | 11.40 | 3.70 |
| 10-20s | 3,007 | 28.87 | 14.37 | 9.18 | 5.32 |
| 20-infs | 115 | 37.39 | 18.26 | 13.04 | 6.09 |

| Disfluency in the raw reference | ref words | WER | sub | del | ins |
|---|---:|---:|---:|---:|---:|
| 0 fillers | 61,065 | 42.51 | 17.80 | 22.05 | 2.67 |
| 1 filler | 20,833 | 35.89 | 17.71 | 13.62 | 4.56 |
| 2+ fillers | 12,524 | 36.49 | 19.16 | 10.69 | 6.64 |

References containing digits: 13,162 words, WER 36.60%.

Top deleted: yeah (1978), i (854), it (803), is (794), the (619), so (610), okay (576), and (535), you (495), but (415), that (401), we (383), a (336), no (324), do (265)

Top inserted: a (307), i (237), the (119), er (110), am (95), ha (91), 0 (86), it (85), ah (71), of (67), to (67), and (61), is (58), you (55), in (44)

Top substituted: yeah->yes (106), that->it (103), okay->k (93), the->a (89), a->the (73), you->he (73), and->in (63), okay->look (57), yeah->ah (54), so->sir (50), is->sir (46), okay->again (45), yeah->eh (44), okay->0 (43), yeah->here (42)

### ami live

WER 44.88% over 94,422 reference words: substitutions 18.14, deletions 23.91, insertions 2.83 (points of WER).

| Duration | ref words | WER | sub | del | ins |
|---|---:|---:|---:|---:|---:|
| 0-2s | 18,969 | 71.72 | 17.33 | 52.91 | 1.49 |
| 2-5s | 36,737 | 43.51 | 19.68 | 21.21 | 2.62 |
| 5-10s | 35,594 | 33.23 | 17.13 | 12.52 | 3.58 |
| 10-20s | 3,007 | 30.43 | 16.40 | 9.11 | 4.92 |
| 20-infs | 115 | 35.65 | 19.13 | 11.30 | 5.22 |

| Disfluency in the raw reference | ref words | WER | sub | del | ins |
|---|---:|---:|---:|---:|---:|
| 0 fillers | 61,065 | 47.87 | 17.29 | 28.82 | 1.75 |
| 1 filler | 20,833 | 39.50 | 19.07 | 16.69 | 3.73 |
| 2+ fillers | 12,524 | 39.24 | 20.74 | 11.92 | 6.58 |

References containing digits: 13,162 words, WER 40.89%.

Top deleted: yeah (2387), it (1041), i (1033), is (1003), okay (913), the (667), so (651), you (624), that (570), and (568), but (464), we (462), a (410), not (374), no (373)

Top inserted: a (309), i (166), er (90), the (89), am (79), ha (62), and (60), ah (60), to (59), of (52), in (44), it (44), 0 (42), you (40), sir (34)

Top substituted: the->a (92), you->he (81), a->the (74), that->it (64), and->in (56), is->its (53), okay->k (40), okay->0 (38), yeah->yes (37), so->sir (30), is->as (30), yeah->yea (30), is->sir (30), to->a (29), in->and (27)

### voxpopuli final

WER 17.70% over 43,846 reference words: substitutions 10.28, deletions 3.70, insertions 3.72 (points of WER).

| Duration | ref words | WER | sub | del | ins |
|---|---:|---:|---:|---:|---:|
| 0-2s | 352 | 29.26 | 9.66 | 17.05 | 2.56 |
| 2-5s | 3,091 | 18.08 | 8.93 | 5.89 | 3.27 |
| 5-10s | 11,965 | 17.18 | 10.41 | 3.39 | 3.38 |
| 10-20s | 19,753 | 17.26 | 10.23 | 3.33 | 3.70 |
| 20-infs | 8,685 | 18.83 | 10.73 | 3.65 | 4.44 |

| Disfluency in the raw reference | ref words | WER | sub | del | ins |
|---|---:|---:|---:|---:|---:|
| 0 fillers | 43,846 | 17.70 | 10.28 | 3.70 | 3.72 |

References containing digits: 10,550 words, WER 18.83%.

Top deleted: the (184), we (66), to (56), and (50), it (49), a (48), in (44), is (43), of (37), that (34), this (29), i (29), are (25), on (23), have (22)

Top inserted: and (154), the (151), a (96), to (68), of (40), in (39), i (34), you (34), that (31), it (26), u (23), are (15), we (14), co (14), will (14)

Top substituted: the->a (38), a->the (35), today->day (24), cooperation->corporation (22), the->to (21), in->and (19), eu->ewe (18), and->in (15), states->members (13), this->it (13), for->to (12), for->of (11), eu->you (11), and->an (10), eu->u (10)

### voxpopuli live

WER 20.87% over 43,846 reference words: substitutions 12.90, deletions 4.04, insertions 3.93 (points of WER).

| Duration | ref words | WER | sub | del | ins |
|---|---:|---:|---:|---:|---:|
| 0-2s | 352 | 42.61 | 17.05 | 23.30 | 2.27 |
| 2-5s | 3,091 | 24.13 | 13.94 | 7.38 | 2.81 |
| 5-10s | 11,965 | 21.29 | 13.74 | 4.04 | 3.51 |
| 10-20s | 19,753 | 19.88 | 12.34 | 3.45 | 4.09 |
| 20-infs | 8,685 | 20.50 | 12.49 | 3.41 | 4.59 |

| Disfluency in the raw reference | ref words | WER | sub | del | ins |
|---|---:|---:|---:|---:|---:|
| 0 fillers | 43,846 | 20.87 | 12.90 | 4.04 | 3.93 |

References containing digits: 10,550 words, WER 21.57%.

Top deleted: the (195), we (67), a (61), it (57), in (55), to (50), and (49), is (46), that (38), of (36), this (36), are (33), i (28), have (25), on (23)

Top inserted: the (156), and (144), a (107), to (67), in (42), of (37), that (33), you (32), i (30), it (28), will (21), u (18), we (16), on (16), at (14)

Top substituted: the->a (47), a->the (38), in->and (26), and->in (25), cooperation->corporation (23), the->to (23), today->day (22), states->members (18), eu->you (16), this->these (16), eu->ewe (14), the->their (14), and->an (13), for->to (13), is->its (13)
