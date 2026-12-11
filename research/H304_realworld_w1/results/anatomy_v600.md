# H304 real-world error anatomy, v6.0.0 (dev halves)

### ami final

WER 42.60% over 72,870 reference words: substitutions 18.43, deletions 20.99, insertions 3.17 (points of WER).

| Duration | ref words | WER | sub | del | ins |
|---|---:|---:|---:|---:|---:|
| 0-2s | 13,485 | 68.70 | 23.54 | 42.58 | 2.58 |
| 2-5s | 27,632 | 42.62 | 19.38 | 19.98 | 3.27 |
| 5-10s | 25,619 | 32.33 | 15.67 | 13.48 | 3.18 |
| 10-20s | 5,619 | 28.39 | 14.72 | 9.40 | 4.27 |
| 20-infs | 515 | 24.27 | 12.04 | 10.68 | 1.55 |

| Disfluency in the raw reference | ref words | WER | sub | del | ins |
|---|---:|---:|---:|---:|---:|
| 0 fillers | 52,500 | 45.58 | 18.71 | 24.18 | 2.70 |
| 1 filler | 13,944 | 35.45 | 17.73 | 13.96 | 3.77 |
| 2+ fillers | 6,426 | 33.75 | 17.71 | 10.24 | 5.80 |

| Speaker | ref words | WER | sub | del | ins |
|---|---:|---:|---:|---:|---:|
| FEE013 | 6,648 | 32.40 | 15.18 | 14.88 | 2.35 |
| FEE016 | 6,821 | 31.61 | 14.29 | 14.91 | 2.40 |
| FEO070 | 2,965 | 61.18 | 23.64 | 31.53 | 6.00 |
| FEO072 | 9,584 | 42.57 | 17.84 | 22.33 | 2.40 |
| FIE088 | 5,263 | 28.31 | 13.45 | 9.08 | 5.78 |
| FIO084 | 3,851 | 39.86 | 20.02 | 15.89 | 3.95 |
| FIO087 | 2,642 | 32.66 | 16.43 | 12.34 | 3.90 |
| FIO089 | 4,964 | 30.46 | 12.59 | 11.00 | 6.87 |
| MEE014 | 6,197 | 39.94 | 18.33 | 20.03 | 1.58 |
| MEE071 | 9,539 | 60.95 | 27.08 | 30.77 | 3.10 |
| MEE073 | 11,150 | 50.90 | 18.84 | 30.15 | 1.90 |
| MEO015 | 3,246 | 45.47 | 20.92 | 22.12 | 2.43 |

References containing digits: 8,790 words, WER 39.44%.

Top deleted: yeah (1717), i (737), it (696), is (573), that (435), you (428), so (398), the (393), and (366), okay (348), a (306), we (297), do (244), but (236), 0 (205)

Top inserted: ha (636), i (146), a (112), 0 (76), am (67), er (62), and (45), it (37), to (35), the (30), you (28), not (27), in (25), ah (24), is (23)

Top substituted: yeah->yes (140), okay->k (110), you->he (65), yeah->ha (51), yeah->eh (46), yeah->here (45), okay->0 (41), and->in (41), a->the (40), yeah->yet (37), the->a (35), that->it (34), you->ye (33), that->i (30), yeah->yea (26)

### ami live

WER 47.33% over 72,870 reference words: substitutions 18.46, deletions 26.53, insertions 2.34 (points of WER).

| Duration | ref words | WER | sub | del | ins |
|---|---:|---:|---:|---:|---:|
| 0-2s | 13,485 | 78.09 | 16.77 | 60.54 | 0.79 |
| 2-5s | 27,632 | 47.40 | 20.76 | 24.40 | 2.24 |
| 5-10s | 25,619 | 35.25 | 17.50 | 14.84 | 2.91 |
| 10-20s | 5,619 | 30.13 | 15.82 | 10.27 | 4.04 |
| 20-infs | 515 | 27.18 | 16.31 | 8.74 | 2.14 |

| Disfluency in the raw reference | ref words | WER | sub | del | ins |
|---|---:|---:|---:|---:|---:|
| 0 fillers | 52,500 | 50.99 | 18.28 | 31.02 | 1.69 |
| 1 filler | 13,944 | 38.55 | 18.45 | 16.90 | 3.21 |
| 2+ fillers | 6,426 | 36.54 | 19.97 | 10.74 | 5.84 |

| Speaker | ref words | WER | sub | del | ins |
|---|---:|---:|---:|---:|---:|
| FEE013 | 6,648 | 37.00 | 15.18 | 19.95 | 1.88 |
| FEE016 | 6,821 | 35.58 | 15.38 | 18.52 | 1.69 |
| FEO070 | 2,965 | 64.89 | 21.18 | 39.76 | 3.95 |
| FEO072 | 9,584 | 49.70 | 18.20 | 29.66 | 1.84 |
| FIE088 | 5,263 | 31.26 | 14.12 | 11.78 | 5.36 |
| FIO084 | 3,851 | 43.65 | 20.64 | 19.89 | 3.12 |
| FIO087 | 2,642 | 36.53 | 16.54 | 16.69 | 3.29 |
| FIO089 | 4,964 | 33.86 | 13.09 | 15.47 | 5.30 |
| MEE014 | 6,197 | 44.17 | 18.06 | 24.83 | 1.27 |
| MEE071 | 9,539 | 64.79 | 26.02 | 37.04 | 1.73 |
| MEE073 | 11,150 | 56.88 | 18.28 | 37.57 | 1.03 |
| MEO015 | 3,246 | 52.00 | 23.41 | 26.65 | 1.94 |

References containing digits: 8,790 words, WER 43.53%.

Top deleted: yeah (2057), i (899), it (824), is (714), that (579), okay (566), you (530), so (428), the (422), and (381), we (379), a (371), not (315), do (315), but (246)

Top inserted: ha (435), a (112), i (109), am (65), er (47), and (44), the (29), to (29), 0 (29), it (28), ah (28), you (24), of (24), are (19), in (18)

Top substituted: you->he (72), yeah->yes (54), and->in (48), okay->k (44), yeah->ha (39), a->the (37), the->a (34), yeah->ye (34), is->as (29), to->a (27), that->i (26), yeah->yea (26), okay->0 (24), you->ye (24), that->the (23)

### voxpopuli final

WER 17.97% over 21,104 reference words: substitutions 10.83, deletions 3.39, insertions 3.75 (points of WER).

| Duration | ref words | WER | sub | del | ins |
|---|---:|---:|---:|---:|---:|
| 0-2s | 188 | 19.68 | 7.45 | 9.57 | 2.66 |
| 2-5s | 1,751 | 17.65 | 9.82 | 4.45 | 3.37 |
| 5-10s | 6,330 | 16.56 | 9.91 | 3.32 | 3.33 |
| 10-20s | 9,289 | 18.70 | 11.53 | 3.32 | 3.85 |
| 20-infs | 3,546 | 18.64 | 11.31 | 2.88 | 4.46 |

| Disfluency in the raw reference | ref words | WER | sub | del | ins |
|---|---:|---:|---:|---:|---:|
| 0 fillers | 21,104 | 17.97 | 10.83 | 3.39 | 3.75 |

| Speaker | ref words | WER | sub | del | ins |
|---|---:|---:|---:|---:|---:|
| unknown | 21,104 | 17.97 | 10.83 | 3.39 | 3.75 |

References containing digits: 4,279 words, WER 19.40%.

Top deleted: the (90), and (32), that (26), a (26), it (20), is (20), we (18), in (18), of (15), on (15), eu (12), to (11), this (10), as (10), have (10)

Top inserted: the (76), a (51), and (50), to (36), of (18), you (15), u (15), is (14), i (13), that (13), it (11), in (8), thank (8), an (8), but (7)

Top substituted: today->day (13), a->the (12), the->a (12), eu->ewe (11), member->members (9), eu->you (9), in->and (9), tomorrow->morrow (8), eu->year (8), this->the (7), the->that (7), in->on (7), eu->e (7), the->their (6), this->these (6)

### voxpopuli live

WER 21.54% over 21,104 reference words: substitutions 13.61, deletions 4.00, insertions 3.93 (points of WER).

| Duration | ref words | WER | sub | del | ins |
|---|---:|---:|---:|---:|---:|
| 0-2s | 188 | 29.26 | 12.23 | 15.43 | 1.60 |
| 2-5s | 1,751 | 24.96 | 15.02 | 6.91 | 3.03 |
| 5-10s | 6,330 | 20.65 | 13.52 | 3.79 | 3.33 |
| 10-20s | 9,289 | 21.76 | 13.78 | 3.74 | 4.24 |
| 20-infs | 3,546 | 20.47 | 12.69 | 3.02 | 4.77 |

| Disfluency in the raw reference | ref words | WER | sub | del | ins |
|---|---:|---:|---:|---:|---:|
| 0 fillers | 21,104 | 21.54 | 13.61 | 4.00 | 3.93 |

| Speaker | ref words | WER | sub | del | ins |
|---|---:|---:|---:|---:|---:|
| unknown | 21,104 | 21.54 | 13.61 | 4.00 | 3.93 |

References containing digits: 4,279 words, WER 21.69%.

Top deleted: the (94), and (36), it (27), a (27), in (26), that (25), is (24), we (21), to (18), of (15), i (15), on (15), have (11), this (10), as (10)

Top inserted: the (79), and (60), a (49), to (40), of (27), you (17), that (16), is (14), it (13), i (13), we (11), u (11), in (9), but (9), as (9)

Top substituted: the->a (16), a->the (15), this->these (12), today->day (12), eu->you (12), in->and (11), the->that (8), and->in (8), is->its (7), has->as (7), in->on (7), the->their (7), eu->e (7), cooperation->corporation (6), these->this (6)
