"""tbx3: decision layer for a TB thinking budget above 61,440.
(1) Uncertainty in the continuation rate: trace bootstrap of the NET late-window rate (tbx1 part C) x a decay
    multiplier m, pushed through tbx2b's central cost/X (d = cost + m r X, pts = 0.31 x 0.6 x d) -> P(d > 0), E[d],
    and the value of perfect information.
(2) Power of the proposed rental measurement (continue the 61 traces that reached 61,440 by +8,192, k
    continuations each, checkpoint commits at +4,096 / +8,192, 2 fresh 61K commits per trace) under a two-state
    generative model, and the error rates of the pre-registered gate.
(3) Token, minute and $ budget of that measurement from the real prompt lengths and the MEAS-1 rental throughput
    (work_2026-10-27/meas1/metrics.jsonl: C24 decode 718-774 tok/s with MTP at ~45-55K ctx; replay prefill ~4,500 tok/s).
Run: python tbx3_decision.py > tbx3_decision_output.txt
"""
import importlib.util, json, math, random, statistics as st

H = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/tbx/budget-gt61k/'
spec = importlib.util.spec_from_file_location('tbx1', H + 'tbx1_hazard.py')
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    T1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T1)
PTS = 0.31 * 0.6
# tbx2b central (el2 step, +2% TB penalty, 60 seeds): cost (solves at zero continuation value) and X (M tokens)
CENTRAL = {'65,536': (-0.80, 0.161), '69,632': (-2.24, 0.295), 'max-fit': (-3.31, 0.387)}
RSTAR_RANGE = {'65,536': (3.34, 8.93), '69,632': (6.01, 8.83), 'max-fit': (6.78, 9.29)}   # tbx2b across engines
LATE = {'G2c': [(49152, 61440)], 'HOLD': [(45056, 61440)]}
rng = random.Random(5)
boot = []
for _ in range(4000):
    L = [rng.choice(T1.TR) for _ in T1.TR]
    dv, dt, n = T1.net(L, LATE)
    boot.append(1e6 * dv / max(dt, 1))
boot.sort()
r0 = 1e6 * T1.net(T1.TR, LATE)[0] / T1.net(T1.TR, LATE)[1]
print(f'(1) net late-window rate {r0:.2f}/1M; bootstrap median {boot[2000]:.2f}, 80% [{boot[400]:.2f}, {boot[3600]:.2f}], '
      f'90% [{boot[200]:.2f}, {boot[3800]:.2f}]')
print('    budget    r* central (engine range)   P(r>=r*) at m=1   E[d] pts m=1.0 / 0.6 / 0.3 / m~U(0.3,1.3)   '
      'VOI (perfect info, m~U) pts')
for b, (cost, X) in CENTRAL.items():
    rs = -cost / X
    lo, hi = RSTAR_RANGE[b]
    p1 = sum(r >= rs for r in boot) / len(boot)
    ev = []
    for m in (1.0, 0.6, 0.3):
        ev.append(st.mean(PTS * (cost + m * r * X) for r in boot))
    mix = [PTS * (cost + rng.uniform(0.3, 1.3) * r * X) for r in boot for _ in range(3)]
    voi = st.mean(max(0.0, d) for d in mix) - max(0.0, st.mean(mix))
    print(f'    {b:8s}  {rs:5.2f} ({lo:.2f}-{hi:.2f})            {p1:5.2f}             '
          + ' / '.join(f'{e:+.3f}' for e in ev) + f' / {st.mean(mix):+.3f}                {voi:.3f}')

# ---------------------------------------------------------------- (2) measurement power
caps = [t for t in T1.TR if (not t['nat']) and t['cap'] == 61440]
n = len(caps)
right61 = sum(t['ok'] for t in caps)
print(f'\n(2) measurement set: {n} traces that reached 61,440 (the 2 lower-capped long-prompt traces excluded); '
      f'61K commits right {right61}/{n}')
CF, CN, VF = 0.60, 0.005, 0.75     # commit-right if found at 61K / not found; value of a trace newly found in the +8K
F0 = (right61 / n - CN) / (CF - CN)


def one_measurement(r_true, k, shape, d=8192, seed=0):
    """returns r_hat (per 1M) and an 80% trace-bootstrap lower bound"""
    g = random.Random(seed)
    lam_mean = r_true / 1e6 / (VF - CN) / (1 - F0) * (d + 200) / d   # N -> F hazard: expected net rate ~ r_true
    per = []
    for i in range(n):
        lam = g.gammavariate(shape, lam_mean / shape)
        found = g.random() < F0
        v61 = sum(g.random() < (CF if found else CN) for _ in range(3)) / 3
        v69 = 0.0
        for _ in range(k):
            if found:                                  # found at 61K: same commit quality at 69K
                v69 += (g.random() < CF) / k
                continue
            f2 = g.random() < 1 - math.exp(-lam * d)
            v69 += (g.random() < (VF if f2 else CN)) / k
        per.append((v69 - v61, d + 200))
    dv = sum(p[0] for p in per); dt = sum(p[1] for p in per)
    bs = []
    for _ in range(300):
        s = [per[g.randrange(n)] for _ in range(n)]
        bs.append(1e6 * sum(x[0] for x in s) / sum(x[1] for x in s))
    bs.sort()
    return 1e6 * dv / dt, bs[60]


def gate8(rh, lb):
    return rh >= 11.0 and lb >= 7.6


print('    gate G-BUD (69,632): ship iff r_hat_8 >= 11.0/1M AND 80% trace-bootstrap lower bound >= 7.6 (= r* central)')
print('    true r   d(69,632) pts   P(ship) k=2 shape 0.5 / k=2 shape 2 / k=4 shape 0.5   mean r_hat (k=2, 0.5)')
for r in (2.0, 4.0, 6.0, 7.6, 10.0, 12.0, 15.0, 20.0):
    cost, X = CENTRAL['69,632']
    out = []
    mh = []
    for k, shape in ((2, 0.5), (2, 2.0), (4, 0.5)):
        res = [one_measurement(r, k, shape, seed=1000 * s + 7) for s in range(300)]
        out.append(sum(gate8(a, b) for a, b in res) / len(res))
        if (k, shape) == (2, 0.5):
            mh = [a for a, _ in res]
    print(f'    {r:5.1f}    {PTS * (cost + r * X):+6.2f}          ' + ' / '.join(f'{p:4.2f}' for p in out)
          + f'                         {st.mean(mh):5.2f} (sd {st.pstdev(mh):.2f})')
# expected value of measure-then-gate vs keep 61,440, prior r = boot x m, m ~ U(0.3, 1.3)
cost, X = CENTRAL['69,632']
evs = []
g = random.Random(11)
for j in range(400):
    r = g.choice(boot) * g.uniform(0.3, 1.3)
    rh, lb = one_measurement(max(r, 0.0), 2, 0.5, seed=j + 99)
    evs.append(PTS * (cost + r * X) if gate8(rh, lb) else 0.0)
print(f'    E[pts] of measure-then-gate (k=2, prior boot x U(0.3,1.3)) = {st.mean(evs):+.3f} (vs 0 for keeping 61,440); '
      f'P(ship) {sum(e != 0 for e in evs) / len(evs):.2f}')

# ---------------------------------------------------------------- (3) token / time / $ budget
P = [t['P'] for t in caps]
pre = sum(p + 61440 for p in P)
elig8 = sum(p <= 81920 - 69632 - 3072 - 148 for p in P)
elig4 = sum(p <= 81920 - 65536 - 3072 - 148 for p in P)
print(f'\n(3) {n} traces, mean prompt {st.mean(P):.0f}; Kaggle-eligible at answer cap 3,072: +8,192 {elig8}/{n}, +4,096 {elig4}/{n} '
      f'(the rental runs all {n} at --max-model-len 98,304)')
for k in (2, 4):
    n_cont = n * k
    dec = n_cont * 8192 + (2 * n + 2 * n_cont) * 1300           # continuations + (2 C61 + 2 checkpoint) commits x ~1.3K
    # APC on (align), MTP off: unique prefixes once + ~10% misses; decode ~370 tok/s at ~70K ctx (0.62 x MTP rate)
    pf_apc = pre * 1.1 + n_cont * 8192 * 0.1
    t_apc = pf_apc / 4500 / 60 + dec / 370 / 60 + 10
    # APC off, MTP on (v7 engine flags): every request re-prefills its prefix
    pf_raw = 2 * pre + k * pre + sum(2 * (p + 61440 + 6144) for p in P for _ in range(k))
    t_raw = pf_raw / 4500 / 60 + dec / 600 / 60 + 10
    print(f'    k={k}: {n_cont} continuations, decode {dec / 1e6:.2f}M | APC on / MTP off: prefill {pf_apc / 1e6:.1f}M -> '
          f'{t_apc:.0f} min = ${t_apc / 60 * 1.58:.2f} | APC off / MTP on: prefill {pf_raw / 1e6:.1f}M -> {t_raw:.0f} min = '
          f'${t_raw / 60 * 1.58:.2f}  (incl. 10 min server start)')

# ---------------------------------------------------------------- (2b) the +4,096 readout of the same measurement
print('\n(2b) secondary readout at +4,096 (65,536): ship 65,536 iff r_hat_4 >= 8.0/1M AND 80% lower bound >= 5.0 (r* central)')
print('    true r   d(65,536) pts   P(ship) k=2 shape 0.5 / k=2 shape 2')
cost, X = CENTRAL['65,536']
for r in (2.0, 3.5, 5.0, 7.5, 10.0, 15.0):
    out = []
    for k, shape in ((2, 0.5), (2, 2.0)):
        res = [one_measurement(r, k, shape, d=4096, seed=1000 * s + 13) for s in range(300)]
        out.append(sum(a >= 8.0 and b >= 5.0 for a, b in res) / len(res))
    print(f'    {r:5.1f}    {PTS * (cost + r * X):+6.2f}          ' + ' / '.join(f'{p:4.2f}' for p in out))
print('    by set:', {s: sum(1 for t in caps if t['set'] == s) for s in ('G2c', 'HOLD')})
