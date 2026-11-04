#!/usr/bin/env python3
"""Skeptic of lever 'long-single-test-first', step 5: expected R2 - R1 (and LF-only - v7) points, integrating over
  p_long ~ Beta with mean 0.36, sd ~0.10 (ls3: easiness-calibrated rate of an NVARC-unselected single-test eval2
           output 0.33-0.39; long prompts carry no easiness signal, Spearman +0.005; in-sample 0.5-0.7; 61K 1/3),
  count per half {2: 0.25, 3: 0.40, 5: 0.35} (ARC-AGI-2 training 2.2% of tasks vs eval2 4.2%),
  throughput x {0.88: 0.4, 1.0: 0.4, 1.1: 0.2} (v7 observed '47 of 56'; v7.1/v7.2 aim at +10-15%),
SMOOTH model, cost 'tok' and 'det' PW 0.30. Also the lever's own SMOOTH setting (p 0.42, 5/half) for reference."""
import io, os, sys, contextlib, itertools, math, random
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()):
    import ls2_value as V
S = V.S
long1 = V.long1
V.ORD['V0WL'] = lambda x: (x['v'] == 0, x['v'] == 0 and x['n_test'] > 1, not long1(x), x['v'], x['ptok'])
V.ORD['LF'] = lambda x: (not long1(x), x['v'] == 0, x['v'] == 0 and x['n_test'] > 1, x['v'], x['ptok'])
out = []
pr = lambda s='': (print(s), out.append(s))
a_, b_ = 0.36 * 7.5, 0.64 * 7.5          # Beta(2.7, 4.8): mean 0.36, sd 0.165 ... tightened below
m, sd = 0.36, 0.10
k = m * (1 - m) / sd ** 2 - 1
a_, b_ = m * k, (1 - m) * k
rng = random.Random(1)
PS = [rng.betavariate(a_, b_) for _ in range(400)]
CNT = {2: 0.25, 3: 0.40, 5: 0.35}
XS = {0.88: 0.4, 1.0: 0.4, 1.1: 0.2}
cache = {}


def gain(p, n, x, cost, pw, pair):
    key = (round(p, 3), n, x, cost, pw, pair)
    if key in cache:
        return cache[key]
    subs = [None] if n == 5 else list(itertools.combinations(V.LONGK, n))
    acc = []
    for sub in subs:
        QQ = V.with_plong(V.qs, p, set(sub) if sub else None)
        if pw is not None:
            V.set_det(QQ, pw)
        B = V.budget_for(QQ, cost) * x
        a, b = pair
        acc.append(S.PTS * (S.walk(QQ, V.ORD[a], B, cost)[0] - S.walk(QQ, V.ORD[b], B, cost)[0]))
    cache[key] = sum(acc) / len(acc)
    return cache[key]


grid = [i / 40 for i in range(41)]
for lab, pair in (('R2 - R1 (the lever increment)', ('R2', 'R1')), ('LF-only - v7 (if r1 does not ship)', ('LF-only', 'v7')), ('LF - V0WL (no big-last B; ro8 defs)', ('LF', 'V0WL'))):
    for cost, pw in (('tok', None), ('det', 0.30)):
        # precompute on a p grid, interpolate
        tab = {(n, x): [gain(p, n, x, cost, pw, pair) for p in grid] for n in CNT for x in XS}
        interp = lambda n, x, p: (lambda i: tab[(n, x)][i] + (tab[(n, x)][min(i + 1, 40)] - tab[(n, x)][i]) * (p * 40 - i))(min(39, int(p * 40)))
        vals = []
        for p in PS:
            for n, wn in CNT.items():
                for x, wx in XS.items():
                    vals.append((interp(n, x, p), wn * wx))
        E = sum(v * w for v, w in vals) / sum(w for _, w in vals)
        srt = sorted(vals)
        tot = sum(w for _, w in srt)

        def q(f):
            c = 0
            for v, w in srt:
                c += w
                if c >= f * tot:
                    return v
        p20 = sum(w for v, w in vals if v > 0.2) / tot
        p0 = sum(w for v, w in vals if v < 0) / tot
        pr(f'{lab:36s} cost {cost}{"" if pw is None else f" PW {pw}"}: E {E:+.2f} pts  10/50/90% [{q(.1):+.2f}, {q(.5):+.2f}, {q(.9):+.2f}]'
           f'  P(>+0.2) {p20:.2f}  P(<0) {p0:.2f}')
    ref = gain(0.42, 5, 0.88, 'tok', None, pair)
    pr(f'   lever setting (p 0.42, 5/half, x0.88, tok): {ref:+.2f}')
open(os.path.join(HERE, 'ls5_expect_output.txt'), 'w').write('\n'.join(out))
