#!/usr/bin/env python3
"""routing-order step 6: out-of-sample checks of candidate orders.
(1) bm8-style walks inside each trace set separately (G2c 48 = in-sample for bm8's rules; MEAS-1 holdout 56 = NEW;
    G2 98 at 45K), budget = fraction f of the set's tokens, w-weighted value, paired bootstrap vs v7.
(2) learned score w * p_hat / tok_hat with p_hat from a ridge logistic fit LEAVE-ONE-TASK-OUT on all traced outputs
    (61K preferred, 45K rows carry a cap flag), evaluated in the T420 half-queue walk (ro4) on realized outcomes.
(3) same learned score fitted on G2 45K + G2c ONLY (the 10-08 data) and scored on the holdout (pure OOS)."""
import json, os, sys, random, math, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ro4_sim as S

T = json.load(open(os.path.join(HERE, 'ro1_table.json')))
out = []
pr = lambda s: (print(s), out.append(s))

ORD = {
    'v7': lambda x: (x['v'] == 0, x['v'], x['ptok']),
    'B big last (bm8)': lambda x: (x['v'] == 0, x['cells'] >= 600, x['v'], x['ptok']),
    'W single-test first': lambda x: (x['v'] == 0, x['n_test'] > 1, x['v'], x['ptok']),
    'L v0: ptok>=14K first': lambda x: (x['v'] == 0, not (x['v'] == 0 and x['ptok'] >= 14000), x['v'], x['ptok']),
    'WL': lambda x: (x['v'] == 0, not (x['v'] == 0 and x['ptok'] >= 14000), x['n_test'] > 1, x['v'], x['ptok']),
}


def rows_of(src):
    rs = []
    for r in T:
        if src == 'g2c' and 'q61' in r and r['q61']['src'] == 'g2c':
            q = r['q61']
        elif src == 'ho' and 'q61' in r and r['q61']['src'] == 'ho':
            q = r['q61']
        elif src == 'g2' and 'q45' in r:
            q = r['q45']
        else:
            continue
        rs.append(dict(k=r['key'], task=r['task'], v=r['votes'], w=r['w'], n_test=r['n_test'], ptok=r['ptok'],
                       cells=r['cells'], val=r['w'] * q['correct'], tok=q['s1'] + q['s2']))
    return rs


def walk(rs, key, budget):
    left, g = budget, 0.0
    for x in sorted(rs, key=key):
        if left <= 0:
            break
        f = min(1.0, left / x['tok'])
        left -= f * x['tok']
        g += f * x['val']
    return g


pr('== (1) walks inside each trace set (w-weighted solves; d vs v7, 90% paired bootstrap over tasks)')
for src, name in (('g2c', 'G2c 61K (48)'), ('ho', 'HOLDOUT 61K (56, NEW)'), ('g2', 'G2 45K (98)')):
    rs = rows_of(src)
    tasks = collections.defaultdict(list)
    for x in rs:
        tasks[x['task']].append(x)
    tl = list(tasks)
    pr(f'-- {name}: w-solves {sum(x["val"] for x in rs):.1f}, tokens {sum(x["tok"] for x in rs) / 1e6:.2f}M')
    for f in (0.3, 0.5, 0.7, 0.85):
        tot = sum(x['tok'] for x in rs)
        base = walk(rs, ORD['v7'], f * tot)
        line = f'   f {f:.2f}: v7 {base:5.2f}'
        for on, ok in list(ORD.items())[1:]:
            g = walk(rs, ok, f * tot)
            rng = random.Random(11)
            d = []
            for _ in range(1000):
                rr = [x for t in (rng.choice(tl) for _ in tl) for x in tasks[t]]
                tt = sum(x['tok'] for x in rr)
                d.append(walk(rr, ok, f * tt) - walk(rr, ORD['v7'], f * tt))
            d.sort()
            line += f' | {on[:10]:10s} {g - base:+5.2f} [{d[50]:+.1f},{d[950]:+.1f}]'
        pr(line)

# ---------------------------------------------------------------- (2)/(3) learned score
def feats(r, cap61):
    v = r['votes']
    return [1.0, float(v > 0), float(v == 2), float(r['n_test'] > 1), float(r['ptok'] >= 14000),
            float(r['cells'] >= 600), math.log(r['ptok'] / 6000.0), float(r['shape_kind'] == 'same-as-input'),
            float(cap61)]


def fit(X, y, lam=2.0):
    X, y = np.array(X), np.array(y, float)
    b = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b))
        Wt = p * (1 - p)
        H = X.T @ (X * Wt[:, None]) + lam * np.eye(len(b))
        H[0, 0] -= lam - 1e-6
        g = X.T @ (y - p) - lam * b
        g[0] += lam * b[0]
        b = b + np.linalg.solve(H, g)
    return b


def train_rows(exclude_task=None, sources=('q61', 'q45')):
    X, y = [], []
    for r in T:
        if r['task'] == exclude_task or r['votes'] >= 3:
            continue
        for qk in sources:
            if qk in r:
                X.append(feats(r, qk == 'q61'))
                y.append(r[qk]['correct'])
    return X, y


b_all = fit(*train_rows())
names = ['const', 'cand', 'v2', 'multi-test', 'ptok>=14K', 'cells>=600', 'log ptok', 'same-shape', 'cap61']
pr('\n== (2) ridge-logistic coefficients, all traced votes<3 rows (61K + 45K): ' +
   ', '.join(f'{n} {c:+.2f}' for n, c in zip(names, b_all)))
TOK_NAT, TOK_FRC = 30_000, 63_000


def score_fn(bmap):
    def s(x):
        b = bmap(x['task'])
        r = S.T[x['k']]
        rr = dict(r, votes=x['v'])
        p = 1 / (1 + math.exp(-np.dot(b, feats(rr, True))))
        tok = TOK_FRC - (TOK_FRC - TOK_NAT) * min(1.0, 1.3 * p)
        return -(x['w'] * p / tok)
    return s


cache = {}
def loto(task):
    if task not in cache:
        cache[task] = fit(*train_rows(exclude_task=task))
    return cache[task]


q = S.build_queue()
v7 = S.ORDERS['v7 (cand v asc, nocand; prompt asc)']
learned = score_fn(loto)
pr('   half-queue walk (realized outcomes), learned score LOTO vs v7:')
for mult in (0.85, 1.0, 1.1, 1.2, 1.3):
    B = S.HALF_TOK * mult
    base, cov = S.walk(q, v7, B)
    g, c = S.walk(q, learned, B)
    gw, _ = S.walk(q, S.ORDERS['W: single-test first in tier (w-aware)'], B)
    tasks = collections.defaultdict(list)
    for it in q:
        tasks[it['task']].append(it)
    tl = list(tasks)
    rng = random.Random(5)
    d = []
    for _ in range(600):
        qq = [x for t in (rng.choice(tl) for _ in tl) for x in tasks[t]]
        d.append(S.walk(qq, learned, B)[0] - S.walk(qq, v7, B)[0])
    d.sort()
    pr(f'   x{mult:.2f}: v7 {base:5.2f} | LOTO score {g:5.2f} d {g - base:+5.2f} w = {S.PTS * (g - base):+.2f} pts '
       f'[{S.PTS * d[30]:+.2f},{S.PTS * d[570]:+.2f}] | W {gw - base:+5.2f} w')

# (3) pure OOS: fit on G2 (45K, excluding holdout keys) + G2c, score the holdout
X, y = [], []
for r in T:
    if r['votes'] >= 3:
        continue
    if 'q61' in r and r['q61']['src'] == 'g2c':
        X.append(feats(r, True)); y.append(r['q61']['correct'])
    if 'q45' in r and not ('q61' in r and r['q61']['src'] == 'ho'):
        X.append(feats(r, False)); y.append(r['q45']['correct'])
b_old = fit(X, y)
pr('\n== (3) fit on 10-08 data only (G2c + G2 minus holdout keys, n %d): ' % len(y) +
   ', '.join(f'{n} {c:+.2f}' for n, c in zip(names, b_old)))
ho = [r for r in T if 'q61' in r and r['q61']['src'] == 'ho' and r['votes'] < 3]
ph = [1 / (1 + math.exp(-np.dot(b_old, feats(r, True)))) for r in ho]
yh = [r['q61']['correct'] for r in ho]
# AUC
pos = [p for p, yy in zip(ph, yh) if yy]; neg = [p for p, yy in zip(ph, yh) if not yy]
auc = sum((a > b2) + 0.5 * (a == b2) for a in pos for b2 in neg) / (len(pos) * len(neg))
pr(f'   holdout (votes<3, n {len(ho)}, {sum(yh)} solved): AUC of old-data p_hat = {auc:.2f}; mean p_hat {np.mean(ph):.2f} vs realized {np.mean(yh):.2f}')
for f in (0.5, 0.7, 0.85):
    rs = [dict(k=r['key'], task=r['task'], v=r['votes'], w=r['w'], n_test=r['n_test'], ptok=r['ptok'], cells=r['cells'],
               val=r['w'] * r['q61']['correct'], tok=r['q61']['s1'] + r['q61']['s2'], p=p) for r, p in zip(ho, ph)]
    tot = sum(x['tok'] for x in rs)
    base = walk(rs, ORD['v7'], f * tot)
    g = walk(rs, lambda x: -(x['w'] * x['p'] / (TOK_FRC - (TOK_FRC - TOK_NAT) * min(1, 1.3 * x['p']))), f * tot)
    pr(f'   holdout walk f {f:.2f}: v7 {base:5.2f}  old-data score {g:5.2f}  d {g - base:+.2f} w-solves')
open(os.path.join(HERE, 'ro6_orders_oos_output.txt'), 'w').write('\n'.join(out))
