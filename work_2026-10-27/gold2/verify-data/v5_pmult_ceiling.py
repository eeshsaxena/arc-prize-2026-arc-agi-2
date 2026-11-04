#!/usr/bin/env python3
"""verify-data v5 [M]: ceiling of ANY Qwen-stage model swap inside v7's design (NVARC T420 + routed single-shot
Qwen, cap 61,440), bm4 config as in v2, at the FN token inflation 1.10 and engine p50 speed 1.04.
p_mult = per-output solve multiplier vs the 27B at the same cap (bm4 caps per-output probability at 0.90).
Run: python -X utf8 v5_pmult_ceiling.py"""
import os, sys
os.environ['BM4_QUIET'] = '1'
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/budget_math')
import bm4_designs as D  # noqa: E402
kw = dict(cap=61440, rv=3, sweep_margin=12, refill=True, S=420)
b = D.run(**kw)['E']
for pm in (1.0, 1.24, 1.5, 2.0, 3.0, 5.0):
    r = D.run(p_mult=pm, tok_mult=1.10, r_mult=1.04, **kw)
    print('p_mult', pm, 'tok1.10 sp1.04 delta', round(r['E'] - b, 2))
