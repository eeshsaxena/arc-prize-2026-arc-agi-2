"""vbm3: tbx3's decision layer re-run with the vLLM 0.27.1-faithful costs (vbm1 block a, parsed from
vbm1_qb_budget_output.txt) instead of tbx2b's el2 costs. Same prior on the continuation rate (tbx1 trace bootstrap of
the net late-window rate x m, m ~ U(0.3, 1.3)), same C1 x0.6 points, same measurement-power model (tbx3
one_measurement), so only the engine mechanism changes.
Also reports the 'flat commit' case: if the 0/63 -> 6/63 jump in forced-commit-right at 61,440 is sampling noise,
only the 2 natural gains remain (2 / 0.960M = 2.08/1M).
Run: python vbm3_decision_faithful.py > vbm3_decision_faithful_output.txt
"""
import importlib.util, io, contextlib, random, re, statistics as st

H = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/tbx/'
txt = open(H + 'verify-budget-mechanism/vbm1_qb_budget_output.txt').read()
blk = txt.split('== ')[1]                       # block a: faithful admission, Kaggle step, native speed
COST = {}
for name in ('65,536', '69,632', 'max-fit'):
    m = re.search(re.escape(name) + r' \(ans 3,072\)\s+solves\(r=0\)\s+[\d.]+ cost\s+([-+\d.]+) \+- [\d.]+\s+X ([\d.]+)M', blk)
    COST[name] = (float(m.group(1)), float(m.group(2)))
with contextlib.redirect_stdout(io.StringIO()):
    spec = importlib.util.spec_from_file_location('tbx3', H + 'budget-gt61k/tbx3_decision.py')
    T3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T3)
PTS, boot = T3.PTS, T3.boot
print('faithful-engine costs (vbm1 block a):', COST)
print(f'prior: net late-window rate bootstrap median {boot[2000]:.2f}/1M, 80% [{boot[400]:.2f}, {boot[3600]:.2f}]')
print('    budget    r*      P(r>=r*) m=1   E[d] pts m=1.0 / 0.6 / 0.3 / m~U(0.3,1.3) / flat-commit 2.08   VOI (m~U)')
rng = random.Random(5)
for b, (cost, X) in COST.items():
    rs = -cost / X
    p1 = sum(r >= rs for r in boot) / len(boot)
    ev = [st.mean(PTS * (cost + m * r * X) for r in boot) for m in (1.0, 0.6, 0.3)]
    mix = [PTS * (cost + rng.uniform(0.3, 1.3) * r * X) for r in boot for _ in range(3)]
    voi = st.mean(max(0.0, d) for d in mix) - max(0.0, st.mean(mix))
    flat = PTS * (cost + 2.08 * X)
    print(f'    {b:8s}  {rs:5.2f}   {p1:5.2f}          ' + ' / '.join(f'{e:+.3f}' for e in ev)
          + f' / {st.mean(mix):+.3f} / {flat:+.3f}                     {voi:.3f}')

# measure-then-gate with the analysis's own gates, priced at the faithful costs
for b, gate, d in (('69,632', lambda rh, lb: rh >= 11.0 and lb >= 7.6, 8192),
                   ('65,536', lambda rh, lb: rh >= 8.0 and lb >= 5.0, 4096)):
    cost, X = COST[b]
    g = random.Random(11)
    evs = []
    for j in range(400):
        r = g.choice(boot) * g.uniform(0.3, 1.3)
        rh, lb = T3.one_measurement(max(r, 0.0), 2, 0.5, d=d, seed=j + 99)
        evs.append(PTS * (cost + r * X) if gate(rh, lb) else 0.0)
    shipped = [e for e in evs if e != 0]
    print(f'    measure-then-gate {b} (analysis gate): E[pts] {st.mean(evs):+.4f}; P(ship) {len(shipped) / len(evs):.2f}; '
          f'E[pts | ship] {st.mean(shipped) if shipped else 0:+.3f}; P(ship and negative) '
          f'{sum(e < 0 for e in evs) / len(evs):.2f}')
