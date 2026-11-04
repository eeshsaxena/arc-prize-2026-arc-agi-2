"""F6: R1X - R1 under the cand-big-last skeptics' corrections: SMOOTH static walk with the attempt_2-only artifact
(800d221b_0) spread over the candidate tier (sk3 'N1-neutral', -0.0096 w per cand output), big-candidate rate
p_big = m x p_small with m from sk4's posterior, and the single-test no-candidate rate drawn around its shrunk 0.279
(n 13 traced). Monte Carlo over (m, p_v0nt1), budgets x1.0 / x1.15 / x1.3. Points = 0.607 per w-solve, before
the x0.6 delta haircut."""
import os, sys, random, collections, math
FORGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "forge", "routing-order")
sys.path.insert(0, FORGE)
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import ro4_sim as S
    import ro7_throughput as R7
long1 = lambda x: x['v'] == 0 and x['n_test'] == 1 and x['ptok'] >= 14000
big = lambda x: x['v'] > 0 and x['cells'] >= 600
R1 = lambda x: (x['v'] == 0, big(x), x['v'] == 0 and x['n_test'] > 1, not long1(x), x['v'], x['ptok'])
R1X = lambda x: ((0 if (x['v'] > 0 and not big(x)) else 1 if (x['v'] == 0 and x['n_test'] == 1) else 2 if big(x) else 3),
                 not long1(x), x['v'], x['ptok'])
q = S.build_queue()
with contextlib.redirect_stdout(io.StringIO()):
    par = R7.smooth(q)
    base = R7.apply_smooth(q, par)
P_SMALL = 0.428
print("big candidates in the half queue:", [(x['k'], x['w'], x['nv'], round(x['val'], 2)) for x in base if big(x)])
def gain(m, p_nt1, mult):
    qs = [dict(x) for x in base]
    for x in qs:
        if x['v'] > 0:
            if x['nv'] == 'solved':
                x['val'] = -0.0096 * x['w']           # N1-neutral: the a2-only overwrite loss spread over the tier
            else:
                x['p'] = m * P_SMALL if big(x) else P_SMALL
                x['val'] = x['w'] * x['p']
        elif x['n_test'] == 1 and not long1(x):
            x['p'] = p_nt1
            x['val'] = x['w'] * p_nt1
    B = S.HALF_TOK * mult
    return S.PTS * (S.walk(qs, R1X, B)[0] - S.walk(qs, R1, B)[0])
print("deterministic grid (rows m = p_big/p_small; cols p_v0nt1 0.18 / 0.279 / 0.38) at x1.15:")
for m in (0.2, 0.44, 0.66, 0.8, 1.0):
    print(f"  m {m:.2f}: " + "  ".join(f"{gain(m, p, 1.15):+.2f}" for p in (0.18, 0.279, 0.38)))
rng = random.Random(5)
for mult in (1.0, 1.15, 1.3):
    g = []
    for _ in range(3000):
        m = min(1.6, rng.lognormvariate(math.log(0.42), 0.55))       # sk4: mean ~0.45-0.5, 5% ~0.17, 95% ~1.0
        p = min(0.6, max(0.05, rng.gauss(0.279, 0.08)))
        g.append(gain(m, p, mult))
    g.sort()
    print(f"x{mult:.2f}: mean {sum(g) / len(g):+.3f}  5% {g[150]:+.2f}  50% {g[1500]:+.2f}  95% {g[2850]:+.2f}  P(<0) {sum(v < 0 for v in g) / len(g):.2f}")
