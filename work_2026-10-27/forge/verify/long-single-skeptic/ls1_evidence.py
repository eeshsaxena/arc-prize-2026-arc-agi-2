#!/usr/bin/env python3
"""Skeptic of lever 'long-single-test-first' (r2), step 1: the EVIDENCE.
 (a) every sample we have for single-test outputs with prompts >= 10K templated tokens (any tier), with reach status;
 (b) threshold sensitivity: the in-sample rate of the 'v0 single-test, prompt >= X' group for X = 10K..20K;
 (c) prompt-length trend over ALL traced samples (61K + 45K), finer bins;
 (d) logistic regression on every sample (61K + 45K; tier, single-test, big>=600, cap61, long>=14K) -> is 'long' an
     independent effect, and what rate does the model predict for a hidden long single-test no-candidate output?
 (e) the 11/11 claim (G2 natural-correct -> 61K correct) and the G2c selection.
Read-only on all inputs; writes ls1_evidence_output.txt next to this script."""
import io, os, sys, json, math, contextlib, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
RO = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/routing-order/'
os.environ['BM4_QUIET'] = '1'
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/budget_math/')
with contextlib.redirect_stdout(io.StringIO()):
    import bm4_designs as D
_, REACHED = D.nv_part(dict(D.BASE, S=420, cap=61440, rv=3, sweep_margin=12))
T = json.load(open(RO + 'ro1_table.json'))
out = []
pr = lambda s='': (print(s), out.append(s))


def tier(r):
    v = r['votes'] if REACHED[r['key']] else 0
    return 'v3+' if v >= 3 else ('cand' if v > 0 else 'v0')


def samples(r):
    s = []
    if 'q61' in r:
        s.append(('61K', r['q61']['correct'], r['q61']['mode'], r['q61']['s1']))
    if 'q45' in r:
        s.append(('45K', r['q45']['correct'], r['q45']['mode'], r['q45']['s1']))
    return s


pr('(a) single-test outputs with prompt >= 10,000 (templated), every sample; tier at T420 (unreached -> v0)')
for r in sorted(T, key=lambda r: r['ptok']):
    if r['n_test'] == 1 and r['ptok'] >= 10000 and samples(r):
        ss = '; '.join(f'{c} {"OK" if k else "x "} {m[:3]} {s1 / 1e3:4.1f}K' for c, k, m, s1 in samples(r))
        pr(f'   {r["key"]:11s} ptok {r["ptok"]:6d} {tier(r):4s} reached {str(REACHED[r["key"]]):5s} cells {r["cells"]:5.0f} | {ss}')

pr('\n(b) threshold sensitivity, single-test v0 outputs with prompt >= X: outputs with any sample, '
   'output-level mean of per-output sample rates, all-sample count')
for X in (10000, 11000, 12000, 13000, 13500, 13800, 14000, 15000, 16000, 18000):
    g = [r for r in T if r['n_test'] == 1 and tier(r) == 'v0' and r['ptok'] >= X and samples(r)]
    if not g:
        continue
    per = [sum(k for _, k, _, _ in samples(r)) / len(samples(r)) for r in g]
    allk = sum(k for r in g for _, k, _, _ in samples(r)); alln = sum(len(samples(r)) for r in g)
    s61 = [r['q61']['correct'] for r in g if 'q61' in r]
    pr(f'   X {X:6d}: outputs {len(g)}  output-mean {sum(per) / len(per):.2f}  samples {allk}/{alln}  61K-only {sum(s61)}/{len(s61)}')

pr('\n(c) every traced sample by prompt bin (all tiers), 61K and 45K separately, and single-test v0 only')
bins = [(0, 4000), (4000, 8000), (8000, 11000), (11000, 14000), (14000, 17000), (17000, 99999)]
for lab, sel in (('all tiers', lambda r: True), ('single-test v0', lambda r: r['n_test'] == 1 and tier(r) == 'v0'),
                 ('big>=600, all tiers', lambda r: r['cells'] >= 600)):
    line = f'   {lab:22s}'
    for lo, hi in bins:
        k61 = [r['q61']['correct'] for r in T if sel(r) and lo <= r['ptok'] < hi and 'q61' in r]
        k45 = [r['q45']['correct'] for r in T if sel(r) and lo <= r['ptok'] < hi and 'q45' in r]
        line += f' | {lo // 1000}-{hi // 1000 if hi < 99999 else "+"}K 61K {sum(k61)}/{len(k61)} 45K {sum(k45)}/{len(k45)}'
    pr(line)

# (d) logistic regression on every sample
rows = []
for r in T:
    t = tier(r)
    for c, k, m, s1 in samples(r):
        rows.append(dict(y=int(k), cand=int(t == 'cand'), v3=int(t == 'v3+'), nt1=int(r['n_test'] == 1),
                         big=int(r['cells'] >= 600), c61=int(c == '61K'), long=int(r['ptok'] >= 14000),
                         lp=math.log(r['ptok'] / 6000.0), key=r['key']))


def logit_fit(cols, l2=0.0):
    X = np.array([[1.0] + [row[c] for c in cols] for row in rows])
    y = np.array([row['y'] for row in rows], float)
    b = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ b))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + l2 * np.eye(len(b))
        g = X.T @ (y - p) - l2 * b
        b = b + np.linalg.solve(H, g)
    p = 1 / (1 + np.exp(-X @ b))
    H = X.T @ (X * (p * (1 - p))[:, None]) + l2 * np.eye(len(b))
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    ll = float(np.sum(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)))
    return b, se, ll


pr(f'\n(d) logistic regression on every traced sample (n {len(rows)}; 61K + 45K; samples of one output are NOT independent, '
   f'so SEs are optimistic)')
for cols in (['cand', 'v3', 'nt1', 'big', 'c61'], ['cand', 'v3', 'nt1', 'big', 'c61', 'long'],
             ['cand', 'v3', 'nt1', 'big', 'c61', 'lp']):
    b, se, ll = logit_fit(cols)
    pr('   ' + ', '.join(f'{c} {bb:+.2f}+-{s:.2f}' for c, bb, s in zip(['icpt'] + cols, b, se)) + f' | loglik {ll:.1f}')
    if 'long' in cols:
        x = np.array([1, 0, 0, 1, 1, 1, 1])
        z = x @ b
        Vx = None
        pr(f'      predicted P(correct) hidden long single-test v0, big, 61K: {1 / (1 + math.exp(-z)):.3f}; '
           f'same without long effect: {1 / (1 + math.exp(-(z - b[-1]))):.3f}; small-grid long: '
           f'{1 / (1 + math.exp(-(z - b[4]))):.3f}')
        # profile: 90% interval of the long coefficient (Wald, optimistic)
        lo, hi = b[-1] - 1.645 * se[-1], b[-1] + 1.645 * se[-1]
        pr(f'      long coefficient 90% Wald [{lo:+.2f},{hi:+.2f}] -> P(correct) range '
           f'[{1 / (1 + math.exp(-(z - b[-1] + lo))):.3f}, {1 / (1 + math.exp(-(z - b[-1] + hi))):.3f}]')
    if 'lp' in cols:
        pr('      (lp = log(prompt/6000): a NEGATIVE slope means longer prompts are harder overall)')
# without the 45K samples (the shipped 61K setting only)
rows_all = rows
rows = [r for r in rows_all if r['c61']]
b, se, ll = logit_fit(['cand', 'v3', 'nt1', 'big', 'long'], l2=0.0)
pr(f'   61K samples only (n {len(rows)}): ' + ', '.join(f'{c} {bb:+.2f}+-{s:.2f}' for c, bb, s in
                                                  zip(['icpt', 'cand', 'v3', 'nt1', 'big', 'long'], b, se)))
rows = rows_all

pr('\n(e) G2 natural-correct -> 61K: pairs with both samples, by G2 class')
pairs = collections.defaultdict(list)
for r in T:
    if 'q61' in r and 'q45' in r:
        a = r['q45']
        pairs[(a['mode'], a['correct'])].append((r['key'], r['q61']['correct'], r['q61']['mode'], r['q61']['s1'], a['s1']))
for k, v in sorted(pairs.items()):
    pr(f'   G2 {k[0]:9s} {"correct" if k[1] else "wrong  "}: n {len(v):2d}  61K correct {sum(x[1] for x in v):2d}  '
       f'61K natural {sum(x[2] == "natural" for x in v):2d}  mean 61K tokens(s1) {sum(x[3] for x in v) / len(v) / 1e3:5.1f}K')
nc = pairs[('natural', True)]
pr('   natural-correct pairs: ' + ', '.join(f'{x[0]} 45K {x[4] / 1e3:.1f}K -> 61K {x[3] / 1e3:.1f}K' for x in nc))
pr(f'   G2 natural-correct mean think tokens {sum(x[4] for x in nc) / len(nc) / 1e3:.1f}K; prompts of these: '
   + ', '.join(str(next(r["ptok"] for r in T if r["key"] == x[0])) for x in nc))
n_g2 = sum('q45' in r for r in T); n_g2c = sum('q61' in r and r['q61']['src'] == 'g2c' for r in T)
n_both_g2c = sum('q61' in r and r['q61']['src'] == 'g2c' and 'q45' in r for r in T)
n_both_ho = sum('q61' in r and r['q61']['src'] == 'ho' and 'q45' in r for r in T)
pr(f'   G2 {n_g2}, G2c {n_g2c} (of which in G2: {n_both_g2c}), holdout in G2: {n_both_ho}')
open(os.path.join(HERE, 'ls1_evidence_output.txt'), 'w').write('\n'.join(out))
