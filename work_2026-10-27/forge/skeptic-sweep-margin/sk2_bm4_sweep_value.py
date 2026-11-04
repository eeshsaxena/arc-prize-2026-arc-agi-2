"""skeptic: what the deadline sweep itself is worth in the repo's bm4 model (public half, alpha-applied), so a sweep
that times out can be charged.  bm4 credits conc/2 = 12 in-flight outputs per half with sweep_frac x p1.
Also: bm4 delta for the margin cut, and the repo's usual shrink (ENDGAME_ADDENDUM: +3.54 raw -> +2.1 shrunk, x0.59)."""
import os, sys
os.environ['BM4_QUIET'] = '1'
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/budget_math')
import bm4_designs as D
D.RREL[61440] = 0.91
base = D.run(S=420, cap=61440, rv=3, sweep_margin=12)
print('v7 design, margin 12:', base['E'])
for sm in (12, 5):
    for sf in (0.5, 0.35, 0.25, 0.0):
        r = D.run(S=420, cap=61440, rv=3, sweep_margin=sm, sweep_frac=sf)
        print(f'margin {sm:>2} min sweep_frac {sf:.2f}: E {r["E"]:.2f} ({r["E"] - base["E"]:+.2f})')
# linear fit of the noisy margin curve (3..12 min) to get a smoothed per-minute value
xs = [3, 4, 5, 6, 8, 10, 12]
ys = [D.run(S=420, cap=61440, rv=3, sweep_margin=x)['E'] for x in xs]
n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
print(f'smoothed slope {b:+.4f} E/min -> 12->5 min = {-7 * b:+.3f} raw; x0.59 shrink = {-7 * b * 0.59:+.3f}')
