#!/usr/bin/env python3
"""verify-data v4 [M]: the pre-registerable kill gate for the Flash-Next EXL3 path, in the units the rental A/B
measures. G2c = our 48 routed outputs, 27B baseline 15/48 at cap 61,440 (gold_rental/kit/g2c_traces.jsonl).
deep = FN solves / 27B solves on the same 48 outputs at the same cap + forced commit (already includes truncation);
tok = FN mean tokens per output / 27B's. bm4 (same config as v2) gives the deep needed for +5 at each 4xL4 speed.
Then: how well can 48 outputs separate "deep needed" from "deep = 1.0"? Paired model: FN solves a 27B-solved output
with prob a and a 27B-unsolved output with prob b, a = min(0.95, 0.75 * deep) style coupling (ICC-like), marginal
matched to deep. Run: python -X utf8 v4_decisive_gate.py"""
import math, os, random, sys

R = 'C:/Users/eeshs/Downloads/arc-prize-2026/'
os.environ['BM4_QUIET'] = '1'
sys.path.insert(0, R + 'work_2026-10-23/research2/budget_math')
import bm4_designs as D  # noqa: E402

KW = dict(cap=61440, rv=3, sweep_margin=12, refill=True, S=420)
E0 = D.run(**KW)['E']


def need_deep(tok, sp, target=5.0, hair=1.0):
    lo, hi = 0.5, 3.0
    if hair * (D.run(p_mult=hi, tok_mult=tok, r_mult=sp, **KW)['E'] - E0) < target:
        return None
    for _ in range(40):
        m = (lo + hi) / 2
        if hair * (D.run(p_mult=m, tok_mult=tok, r_mult=sp, **KW)['E'] - E0) >= target:
            hi = m
        else:
            lo = m
    return hi


print('deep (FN/27B solves on G2c, same cap) needed for +5 public pts (bm4 raw | x0.6 haircut):')
for tok in (1.00, 1.10):
    for sp in (0.83, 1.04, 1.30):
        a, b = need_deep(tok, sp), need_deep(tok, sp, hair=0.6)
        fa = f'{a:.2f} (= {15 * a:.1f}/48)' if a else 'unreachable'
        fb = f'{b:.2f} (= {15 * b:.1f}/48)' if b else 'unreachable'
        print(f'   tok {tok:.2f} speed {sp:.2f}: {fa:22s} | {fb}')

N, B = 48, 15
random.seed(1)


def sim(deep, trials=20000):
    target = min(0.95 * N, deep * B)
    a = min(0.95, 0.70 + 0.10 * (deep - 1))       # keeps most 27B solves
    b = max(0.0, (target - a * B) / (N - B))
    out = []
    for _ in range(trials):
        out.append(sum(random.random() < a for _ in range(B)) + sum(random.random() < b for _ in range(N - B)))
    return out


thr = 23
for deep in (0.9, 1.0, 1.2, 1.5, 1.7):
    v = sim(deep)
    print(f'true deep {deep:.1f}: mean {sum(v) / len(v):5.1f}/48, P(observe >= {thr}/48) = {sum(x >= thr for x in v) / len(v):.3f}, '
          f'P(<= 18/48) = {sum(x <= 18 for x in v) / len(v):.3f}')
print(f'\nGate proposal: KILL if FN <= 18/48 or tokens/output > 1.20x; continue to the 4xL4 speed test only if >= {thr}/48.')
