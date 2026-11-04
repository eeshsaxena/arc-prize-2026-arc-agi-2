"""tbx2b: break-even continuation rate r* for a thinking budget above 61,440 under TB, across engine assumptions.
The continuation value is pure bookkeeping in tbx2 (it never changes the dynamics), so one run per arm gives
  d(r) = cost + r x X / 1e6   [sim solves, vs TB 61,440 under the same engine]
where cost = the solve delta at zero continuation value (the run still pays the extension tokens, the longer
contexts, the extra preemptions and the displaced queue tail) and X = tier-mult-weighted extension tokens per run.
r* = -cost / X. Natural closes inside the extension are drawn at 0.6 x 11.4/1M (they only shorten requests).
Points: d x 0.31 x 0.6 (C1 with the x0.6 haircut). kappa 1.059 = tbx2's calibration (v7 arm admits 109.5).
Run: python tbx2b_breakeven.py [seeds] > tbx2b_breakeven_output.txt
"""
import importlib.util, statistics as st, sys

H = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/tbx/budget-gt61k/'
spec = importlib.util.spec_from_file_location('tbx2', H + 'tbx2_tb_budget_sim.py')
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
K = 1.059
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
seeds = range(N)
STEP39 = K * (T.A_MS + T.B_MTP * 7.67)        # ms, 24 x 39K step at the calibrated engine (KV/GPU 7.67 GB)
ENG = [
    ('central: el2 step, +2% TB penalty', dict(kappa=K, step_penalty=0.02)),
    ('no TB step penalty', dict(kappa=K)),
    ('Kaggle KV slope 7.4 ms/GB (33% of a 24x39K step; spec3d v2)', dict(kappa=1.0, step_penalty=0.02,
                                                                         a_ms=0.67 * STEP39, b_ms=0.33 * STEP39 / 7.67)),
    ('engine x1.25', dict(kappa=K / 1.25, step_penalty=0.02)),
    ('engine x0.85', dict(kappa=K / 0.85, step_penalty=0.02)),
    ('no KV limit (pool x10)', dict(kappa=K, step_penalty=0.02, nblocks=9170)),
]
BUD = [('65,536', dict(B=65536, ans_cap=3072)), ('69,632', dict(B=69632, ans_cap=3072)),
       ('max-fit', dict(B=10 ** 9, ans_cap=3072))]
print(f'seeds {N}; kappa {K}; 24x39K step {STEP39:.1f} ms; R_REF {T.R_REF}/1M (tbx1 net late-window rate, 90% CI 3.15-11.93)')
print('engine / budget                                                   cost(solves)   X(M tok)   r*(/1M)  r*/R_REF  '
      'd at m=1.0 / 0.6 / 0.3 (pts, x0.6)')
for en, ekw in ENG:
    ref = [T.run(s, mode='tb', **ekw) for s in seeds]
    for bn, bkw in BUD:
        rs = [T.run(s, mode='tb', m=0.6, r_ref=0.0, **ekw, **bkw) for s in seeds]
        d = [a['solves'] - b['solves'] for a, b in zip(rs, ref)]
        cost = st.mean(d); sem = st.pstdev(d) / len(d) ** 0.5
        X = st.mean(r['ext_val_tok'] for r in rs) / 1e6
        rstar = -cost / X if X else float('nan')
        pts = [0.186 * (cost + mm * T.R_REF * X) for mm in (1.0, 0.6, 0.3)]
        print(f'{en[:52]:52s} {bn:8s}  {cost:+6.2f} +- {sem:.2f}   {X:6.3f}   {rstar:7.2f}   {rstar / T.R_REF:6.2f}    '
              + ' / '.join(f'{p:+.2f}' for p in pts), flush=True)
