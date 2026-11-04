#!/usr/bin/env python3
"""Wildcard miner, step 1 [M]: how much Qwen-token supply (FAST) and per-token efficiency (DEEP) the calibrated
budget model (work_2026-10-23/research2/budget_math/bm4_designs.py, the model behind bm6) needs for +5 public points
and for the gold line, in the hybrid (T_switch re-optimised) and in pure Qwen (no NVARC).

Reports deltas against the model's own e=1 point and adds them to v7's 34.72 public (the model's absolute level
is ~2.5 above v7). Read-only: imports the existing model, writes nothing but stdout."""
import os, sys, itertools
BM = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   '../../../work_2026-10-23/research2/budget_math'))
sys.path.insert(0, BM)
import bm4_designs as D  # noqa: E402

V7_PUBLIC, GOLD, TOP100 = 34.72, 69.44, 36.11
TS = (240, 300, 330, 360, 390, 420, 450, 480)


def run(alpha, pure, deep, fast):
    kw = dict(cap=61440, rv=3, sweep_margin=12, p_mult=deep, r_mult=fast, refill=True)
    if pure:
        return 0, D.run(alpha=alpha, S=0, **kw)['E']
    best = max(((S, D.run(alpha=alpha, S=S, **kw)['E']) for S in TS), key=lambda x: x[1])
    return best


for alpha, lab in ((None, 'alpha=cal %.3f' % D.ALPHA), (1.0, 'alpha=1.0')):
    base = run(alpha, False, 1.0, 1.0)[1]
    print(f'\n=== {lab}: model hybrid base E={base:.2f}; table = 34.72 + (E - base) ===')
    print('   deep  fast | hybrid [best T]        | pure (no NVARC)')
    for deep, fast in itertools.product((1.0, 1.5, 2.0, 2.5, 3.0), (1.0, 1.5, 2.0, 2.7, 4.0)):
        S, h = run(alpha, False, deep, fast)
        _, p = run(alpha, True, deep, fast)
        hv, pv = V7_PUBLIC + h - base, V7_PUBLIC + p - base
        flag = ' <- gold' if max(hv, pv) >= GOLD else (' <- +5' if max(hv, pv) >= V7_PUBLIC + 5 else '')
        print(f'   {deep:4.1f} {fast:4.1f}  | {hv:6.2f} [T{S}]           | {pv:6.2f}{flag}')
