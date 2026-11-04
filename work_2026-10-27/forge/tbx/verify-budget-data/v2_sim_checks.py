"""verify-budget-data v2: simulator-input checks on tbx2 (imported read-only, no edits to it).

Questions:
  1. tbx2's central step model is the RENTAL el1 fit (70.8 ms + 11.91 ms/GB: KV term 56% of a 24x39K step). The Kaggle
     engine the submission runs on was measured at 114.8 ms + 6.97 ms/GB (forge/verify/spec3d/v2_out.txt, EXP-T phase 1,
     247 intervals: KV term 32%). tbx2b's "Kaggle KV slope" row changed the slope AND left kappa at 1.0, which makes the
     whole engine slower (fewer admitted outputs, margin deeper in tier 0), so it confounds slope with speed. Here every
     engine is re-anchored the way tbx2 anchors its central engine: kappa fitted so the v7 two-stage arm admits 109.5.
  2. Decomposition of the pure cost of 69,632 (zero continuation value): pool limit on/off x KV slope on/off.
  3. Where the queue margin sits (tier of the displaced outputs) and the implied marginal value per generic token.
Output: r* (break-even continuation solves per 1M extension tokens) per engine and budget; points at R_REF x m.
Run: python v2_sim_checks.py [seeds] > v2_sim_checks_output.txt
"""
import importlib.util, statistics as st, sys

H = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/tbx/budget-gt61k/'
spec = importlib.util.spec_from_file_location('tbx2', H + 'tbx2_tb_budget_sim.py')
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
seeds = range(N)
R_REF = 7.29
PTS = 0.31 * 0.6


def calib(ekw, target=109.5, n=16):
    k = ekw.get('kappa', 1.0)
    for _ in range(6):
        a = st.mean(T.run(s, mode='v7', **dict(ekw, kappa=k))['admitted'] for s in range(n))
        k *= (a / target) ** 1.3
    a = st.mean(T.run(s, mode='v7', **dict(ekw, kappa=k))['admitted'] for s in range(n))
    return k, a


ENG = [
    ('rental el1 (tbx2 central)', dict(a_ms=T.A_MS, b_ms=T.B_MTP, step_penalty=0.02)),
    ('Kaggle EXP-T fit 114.8+6.97/GB, re-anchored', dict(a_ms=114.8, b_ms=6.97, step_penalty=0.02)),
    ('Kaggle fit, NOT re-anchored (kappa 1.0)', dict(a_ms=114.8, b_ms=6.97, step_penalty=0.02, kappa=1.0, fixed=True)),
    ('zero KV slope, re-anchored', dict(a_ms=160.0, b_ms=0.0, step_penalty=0.02)),
    ('Kaggle fit, re-anchored, no pool limit', dict(a_ms=114.8, b_ms=6.97, step_penalty=0.02, nblocks=9170)),
    ('zero slope, re-anchored, no pool limit', dict(a_ms=160.0, b_ms=0.0, step_penalty=0.02, nblocks=9170)),
]
BUD = [('65,536', dict(B=65536, ans_cap=3072)), ('69,632', dict(B=69632, ans_cap=3072)), ('max-fit', dict(B=10 ** 9, ans_cap=3072))]
print(f'seeds {N}; R_REF {R_REF}/1M; points = sim solves x 0.31 x 0.6')
print(f'{"engine":46s} {"kappa":>6s} {"v7adm":>6s} {"TBadm":>6s} {"TBgen":>6s} | budget   cost(solves)  X(Mtok) r*(/1M) r*/R_REF  pts m=1.0/0.6/0.3   pre(TB->bud)')
rows = {}
for en, ekw in ENG:
    ekw = dict(ekw)
    fixed = ekw.pop('fixed', False)
    if fixed:
        k, a7 = ekw.pop('kappa'), None
        a7 = st.mean(T.run(s, mode='v7', kappa=k, **ekw)['admitted'] for s in range(16))
    else:
        k, a7 = calib(ekw)
    ref = [T.run(s, mode='tb', kappa=k, **ekw) for s in seeds]
    tadm = st.mean(r['admitted'] for r in ref); tgen = st.mean(r['gen'] for r in ref) / 1e6
    for bn, bkw in BUD:
        rs = [T.run(s, mode='tb', kappa=k, m=0.6, r_ref=0.0, **ekw, **bkw) for s in seeds]
        d = [x['solves'] - y['solves'] for x, y in zip(rs, ref)]
        cost = st.mean(d); sem = st.pstdev(d) / len(d) ** 0.5
        X = st.mean(r['ext_val_tok'] for r in rs) / 1e6
        rstar = -cost / X
        pts = [PTS * (cost + mm * R_REF * X) for mm in (1.0, 0.6, 0.3)]
        pre = (st.mean(r['pre'] for r in ref), st.mean(r['pre'] for r in rs))
        rows[(en, bn)] = (cost, X, rstar)
        print(f'{en[:46]:46s} {k:6.3f} {a7:6.1f} {tadm:6.1f} {tgen:6.2f} | {bn:8s} {cost:+6.2f} +- {sem:.2f}  {X:6.3f}  {rstar:6.2f}  {rstar / R_REF:6.2f}  '
              + ' / '.join(f'{p:+.2f}' for p in pts) + f'   {pre[0]:4.1f}->{pre[1]:4.1f}', flush=True)

# ---- margin: value of the outputs displaced by the extension (central engine)
print('\n== queue margin under TB 61,440 (central engine): value of outputs at the admission margin')
k = 1.059
vals = {}
for s in seeds:
    import random
    q = T.S.real_queue(random.Random(s))
    for i, pr in enumerate(q[100:130]):
        v = (1.0 if (pr['ok'] and pr['L'] <= 61440) else 0.0) + (0.07 * pr['mult'] if pr['L'] > 61440 else 0.0)
        vals.setdefault(100 + i, []).append((v, pr['tier'], pr['mult'], min(pr['L'], 61440)))
for i in (100, 105, 110, 112, 115, 120, 125):
    v = vals[i]
    print(f'   queue pos {i:3d}: E[value] {st.mean(x[0] for x in v):.3f}  tier-1 share {st.mean(x[1] for x in v):.2f}  '
          f'mean mult {st.mean(x[2] for x in v):.2f}  mean stage-1 tokens {st.mean(x[3] for x in v) / 1e3:.1f}K '
          f'-> {1e6 * st.mean(x[0] for x in v) / st.mean(x[3] for x in v):.2f} solves per 1M tokens')
