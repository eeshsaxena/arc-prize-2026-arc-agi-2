"""verify-budget-data v3: how robust is the sign for 65,536 / 69,632 once the engine is the Kaggle-measured one?

The extension cost in tbx2 is dominated by WHERE the TB admission margin sits relative to the tier-0/tier-1 boundary
of the realistic queue (position 112 of 252: 112 tier-0 outputs at mult 1.0, then tier 1 at 0.57). TB 61,440 admits
~120 (margin in tier 1); 69,632 drops to ~110 (displaces the last tier-0 outputs). So engine speed matters a lot.
Grid: step model {rental el1 70.8+11.91/GB (tbx2 central), Kaggle EXP-T 114.8+6.97/GB} x engine speed
{0.90, 0.95, 1.00, 1.05, 1.10} of the re-anchored engine (kappa fitted so v7 two-stage admits 109.5, as tbx2 does).
EV: d(r) = cost + r x X / 1e6 sim solves (tbx2b identity, the continuation value is bookkeeping); points = d x 0.31 x 0.6.
  r = R x m, R = trace-bootstrap draw of the late-window net rate (v1 B, all alive at c1), m from a prior:
  (a) tbx3's U(0.3, 1.3); (b) data-centred U(0.6, 1.2) (v1: no decline of the net rate with depth: 4.2/1M at 25-45K,
  7.8/1M at >= 41K; survivor-only commit-flip rate 5.7/1M is a floor because it drops natural-close inflow).
Run: python v3_margin_ev.py [seeds] > v3_margin_ev_output.txt
"""
import importlib.util, json, random, statistics as st, sys
from collections import defaultdict

H = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/tbx/budget-gt61k/'
spec = importlib.util.spec_from_file_location('tbx2', H + 'tbx2_tb_budget_sim.py')
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
seeds = range(N)
PTS = 0.31 * 0.6

# ---- R bootstrap (late window, all alive at c1), recomputed from raw files
R0 = 'C:/Users/eeshs/Downloads/arc-prize-2026/'
FILES = {'G2c': (R0 + 'work_2026-10-27/gold_rental/kit/g2c_traces.jsonl', R0 + 'work_2026-10-07/qwen38/g2c_results/g2c_replay.jsonl'),
         'HOLD': (R0 + 'work_2026-10-27/meas1/holdout_traces.jsonl', R0 + 'work_2026-10-27/meas1/holdout_replay.jsonl')}
TR = []
for s, (tp, rp) in FILES.items():
    rep = defaultdict(dict)
    for l in open(rp):
        r = json.loads(l); rep[r['key']][r['cap']] = r
    for l in open(tp, encoding='utf-8'):
        r = json.loads(l)
        TR.append(dict(set=s, nat=r['mode'] == 'natural', ok=int(bool(r['correct'])), n1=r['stage1_tokens'], cap=r['cap'],
                       n2=r.get('stage2_tokens') or 0, rep=rep[r['key']]))
LATE = {'G2c': (49152, 61440), 'HOLD': (45056, 61440)}


def V(t, c):
    if t['nat'] and t['n1'] <= c:
        return t['ok'], t['n1']
    if c >= t['cap']:
        return t['ok'], t['n1'] + t['n2']
    r = t['rep'].get(c)
    return (int(r['correct']), r['tokens']) if r and r['kind'] == 'replay' else None


def contrib(t):
    c1, c2 = LATE[t['set']]
    a, b = V(t, c1), V(t, c2)
    return (0, 0) if a is None or b is None else (b[0] - a[0], b[1] - a[1])


C = [contrib(t) for t in TR]
rng = random.Random(11)
RB = []
for _ in range(4000):
    S = [C[rng.randrange(len(C))] for _ in C]
    RB.append(1e6 * sum(x[0] for x in S) / max(1, sum(x[1] for x in S)))
RB.sort()
print(f'R (late-window net rate) point {1e6 * sum(x[0] for x in C) / sum(x[1] for x in C):.2f}/1M; bootstrap median '
      f'{RB[2000]:.2f}, 90% [{RB[200]:.2f}, {RB[3800]:.2f}]')


def calib(ekw, target=109.5, n=16):
    k = 1.0
    for _ in range(6):
        a = st.mean(T.run(s, mode='v7', **dict(ekw, kappa=k))['admitted'] for s in range(n))
        k *= (a / target) ** 1.3
    return k


STEPS = [('rental el1', dict(a_ms=T.A_MS, b_ms=T.B_MTP, step_penalty=0.02)),
         ('Kaggle EXP-T', dict(a_ms=114.8, b_ms=6.97, step_penalty=0.02))]
SPEED = [0.90, 0.95, 1.00, 1.05, 1.10]
BUD = [('65,536', dict(B=65536, ans_cap=3072)), ('69,632', dict(B=69632, ans_cap=3072))]
res = defaultdict(list)
print(f'\nseeds {N}; cost = solve delta at zero continuation value vs TB 61,440 on the same engine; X = mult-weighted ext tokens (M)')
print(f'{"step model":12s} {"speed":>5s} {"kappa":>6s} {"TBadm":>6s} | ' + ' | '.join(f'{b}: cost      X     r*' for b, _ in BUD))
for sn, skw in STEPS:
    k0 = calib(skw)
    for sp in SPEED:
        k = k0 / sp
        ref = [T.run(s, mode='tb', kappa=k, **skw) for s in seeds]
        line = f'{sn:12s} {sp:5.2f} {k:6.3f} {st.mean(r["admitted"] for r in ref):6.1f} | '
        parts = []
        for bn, bkw in BUD:
            rs = [T.run(s, mode='tb', kappa=k, m=0.6, r_ref=0.0, **skw, **bkw) for s in seeds]
            cost = st.mean(a['solves'] - b['solves'] for a, b in zip(rs, ref))
            X = st.mean(r['ext_val_tok'] for r in rs) / 1e6
            res[(sn, bn)].append((sp, cost, X))
            parts.append(f'{cost:+6.2f} {X:6.3f} {-cost / X:6.2f}')
        print(line + ' | '.join(parts), flush=True)


def ev(cases, mlo, mhi, ndraw=20000, seed=5):
    rg = random.Random(seed)
    out = []
    for _ in range(ndraw):
        sp, cost, X = cases[rg.randrange(len(cases))]
        r = RB[rg.randrange(len(RB))] * rg.uniform(mlo, mhi)
        out.append(PTS * (cost + r * X))
    out.sort()
    return st.mean(out), out[int(0.1 * ndraw)], out[int(0.9 * ndraw)], sum(o > 0 for o in out) / ndraw


print('\n== expected public points vs TB 61,440 (engine speed uniform over the 5 levels; R bootstrap x m prior)')
print('   step model   budget   m~U(0.3,1.3) [tbx3 prior]: mean  80% interval   P(>0)  | m~U(0.6,1.2): mean  80% interval   P(>0)')
for sn, _ in STEPS + [('BOTH', None)]:
    for bn, _ in BUD:
        cases = res[(sn, bn)] if sn != 'BOTH' else res[('rental el1', bn)] + res[('Kaggle EXP-T', bn)]
        a = ev(cases, 0.3, 1.3); b = ev(cases, 0.6, 1.2)
        print(f'   {sn:12s} {bn:8s}  {a[0]:+.3f}  [{a[1]:+.3f}, {a[2]:+.3f}]  {a[3]:.2f}   |  {b[0]:+.3f}  [{b[1]:+.3f}, {b[2]:+.3f}]  {b[3]:.2f}')
