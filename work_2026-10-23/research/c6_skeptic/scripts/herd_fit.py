# Which herd single-draw N(mu, sd) reproduces the observed BEST public score of herd teams by submission count?
# Uses nominal SubmissionCount as k (an upper bound on effective stock-NVARC draws -> fitted mu is a LOWER bound).
import sys, csv
import numpy as np
rows = list(csv.DictReader(open(sys.argv[1], encoding='utf-8-sig')))
rng = np.random.default_rng(1)
bins = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 15), (16, 30), (31, 60)]
print('k-bin | n teams (score in [26,34)) | observed mean best | model mean best for mu=28.98/1.65, 29.15/1.34, 29.5/1.65, 30.0/1.65')
for lo, hi in bins:
    sc = np.array([float(r['Score']) for r in rows if lo <= int(r['SubmissionCount']) <= hi and 26 <= float(r['Score']) < 34])
    ks = np.array([int(r['SubmissionCount']) for r in rows if lo <= int(r['SubmissionCount']) <= hi and 26 <= float(r['Score']) < 34])
    out = []
    for mu, sd in ((28.98, 1.65), (29.15, 1.34), (29.5, 1.65), (30.0, 1.65)):
        m = np.mean([rng.normal(mu, sd, (4000, k)).max(1).clip(None, 33.99).mean() for k in ks[:200]])
        out.append(f'{m:.2f}')
    print(f'{lo}-{hi} | {len(sc)} | {sc.mean():.2f} | ' + ' '.join(out))
