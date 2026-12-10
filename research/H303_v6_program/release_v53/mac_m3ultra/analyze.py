#!/usr/bin/env python3
"""R11-mac analysis per PREREG: per-arm medians over blocks; paired ratio v60*/v52 per mode = median of
within-block ratios, one-sided 95% upper bound from 10,000 bootstrap resamples of blocks (seed 20261122)."""
import json, random, statistics, sys
recs = [json.loads(l) for l in open(sys.argv[1])]
by = {}
for r in recs:
    by.setdefault(r['arm'], {})[r['block']] = r
blocks = sorted({r['block'] for r in recs if all(r['block'] in by[a] for a in by)})
out = {'complete_blocks': blocks, 'arms': {}, 'ratios': {}}
for a, d in by.items():
    v = [d[b] for b in blocks]
    out['arms'][a] = {k: statistics.median([x[k] for x in v]) for k in
                      ('energy_mJ_per_audio_s', 'cpu_mach_per_audio_s', 'max_phys_footprint_MB', 'wall_s')}
    out['arms'][a]['rc_all_zero'] = all(x['rc'] == 0 for x in d.values())
def ratio(num, den, key):
    rs = [by[num][b][key] / by[den][b][key] for b in blocks]
    rng = random.Random(20261122)
    boots = sorted(statistics.median(rng.choices(rs, k=len(rs))) for _ in range(10000))
    return {'median': round(statistics.median(rs), 4), 'upper95': round(boots[int(0.95 * len(boots))], 4),
            'blocks': [round(x, 4) for x in rs]}
for num, den in [('v60eng-final', 'v52-final'), ('v60s20ffn-final', 'v52-final'), ('v60s20i8-final', 'v52-final'),
                 ('v60eng-live', 'v52-live'), ('v60w4-live', 'v52-live')]:
    out['ratios'][f'{num}/{den}'] = {k: ratio(num, den, k) for k in ('energy_mJ_per_audio_s', 'cpu_mach_per_audio_s', 'max_phys_footprint_MB')}
print(json.dumps(out, indent=1))
