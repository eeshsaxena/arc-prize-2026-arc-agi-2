"""commit-quality lens: value of a shorter deadline-sweep margin once the forced commit no longer re-prefills
(prefix caching, v7.2). Reuses the repo's bm4 design model (alpha 0.728, v5/v7 params) unchanged; only sweep_margin moves.
Run: python cq_sweep_bm4.py > cq_sweep_bm4_output.txt"""
import os, sys
os.environ['BM4_QUIET'] = '1'
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/budget_math')
import bm4_designs as D
D.RREL[61440] = 0.91  # as in adv_v5/cap_breakeven.py
base = D.run(S=420, cap=61440, rv=3, sweep_margin=12)
print('v5/v7 design (S420, cap 61440, rv3, sweep 12 min): E', round(base['E'], 2), 'q', round(base.get('q', 0), 2), 'tokens', base['tokens_M'], 'covered/half', base['covered_half'])
for sm in (10, 8, 6, 5, 4, 3):
    r = D.run(S=420, cap=61440, rv=3, sweep_margin=sm)
    print(f'sweep margin {sm:>2} min: E {r["E"]:.2f} ({r["E"] - base["E"]:+.2f})  tokens {r["tokens_M"]}M  covered/half {r["covered_half"]}')
