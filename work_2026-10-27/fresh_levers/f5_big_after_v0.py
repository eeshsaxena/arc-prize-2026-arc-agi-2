"""F5: r1 variant 'big candidates after the single-test no-candidate tier' (R1X) vs r1 (= B+V0WL in the forge sims),
with the forge's own queue walk (forge/routing-order/ro4_sim.py, read-only import): REAL (task bootstrap) and SMOOTH
(cand split big/small as ro12). Budgets x1.0..x1.3 of bm4's per-half tokens (TB books about x1.15)."""
import os, sys, random, collections, json
FORGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "forge", "routing-order")
sys.path.insert(0, FORGE)
import ro4_sim as S
import ro7_throughput as R7
long1 = lambda x: x['v'] == 0 and x['n_test'] == 1 and x['ptok'] >= 14000
big = lambda x: x['v'] > 0 and x['cells'] >= 600
v7 = lambda x: (x['v'] == 0, x['v'], x['ptok'])
R1 = lambda x: (x['v'] == 0, big(x), x['v'] == 0 and x['n_test'] > 1, not long1(x), x['v'], x['ptok'])
# R1X: cand small -> v0 single long -> v0 single -> cand big -> v0 multi
R1X = lambda x: ((0 if (x['v'] > 0 and not big(x)) else 1 if (x['v'] == 0 and x['n_test'] == 1) else 2 if big(x) else 3),
                 not long1(x), x['v'], x['ptok'])
q = S.build_queue()
print("queue groups:", collections.Counter((('cand big' if big(x) else 'cand small') if x['v'] > 0 else
                                            ('v0 nt1' if x['n_test'] == 1 else 'v0 multi')) for x in q))
tasks = collections.defaultdict(list)
for it in q:
    tasks[it['task']].append(it)
tl = list(tasks)
mults = (1.0, 1.1, 1.15, 1.2, 1.3)
for name, key in (("R1 vs v7", R1), ("R1X vs v7", R1X)):
    line = f"{name:10s} REAL:"
    for m in mults:
        B = S.HALF_TOK * m
        d0 = S.walk(q, key, B)[0] - S.walk(q, v7, B)[0]
        line += f"  x{m:.2f} {S.PTS * d0:+.2f}"
    print(line)
line = "R1X - R1   REAL (90% task boot):"
for m in mults:
    B = S.HALF_TOK * m
    d0 = S.walk(q, R1X, B)[0] - S.walk(q, R1, B)[0]
    rng = random.Random(11)
    d = []
    for _ in range(800):
        qq = [x for t in (rng.choice(tl) for _ in tl) for x in tasks[t]]
        d.append(S.walk(qq, R1X, B)[0] - S.walk(qq, R1, B)[0])
    d.sort()
    line += f"  x{m:.2f} {S.PTS * d0:+.2f} [{S.PTS * d[40]:+.2f},{S.PTS * d[760]:+.2f}] P>0 {sum(v > 0 for v in d) / len(d):.2f}"
print(line)
par = R7.smooth(q)
cb = [it for it in q if it['v'] > 0 and it['src'] in ('real61', 'imp45')]
mm = sum(it['p'] for it in cb) / len(cb)
grp = {True: [it for it in cb if it['cells'] >= 600], False: [it for it in cb if it['cells'] < 600]}
pb = {k: (sum(it['p'] for it in v) + 4 * mm) / (len(v) + 4) for k, v in grp.items()}
print(f"SMOOTH cand split: big p {pb[True]:.3f} (n {len(grp[True])}), small p {pb[False]:.3f} (n {len(grp[False])}); "
      f"v0 nt1 p {par['v0 nt1'][0]:.3f}, v0 nt1 long p {par['v0 nt1 long'][0]:.3f}")
qs = R7.apply_smooth(q, par)
for x in qs:
    if x['v'] > 0 and not (x['nv'] == 'solved'):
        x['p'] = pb[x['cells'] >= 600]
        x['val'] = x['w'] * x['p']
print("R1X - R1   SMOOTH:" + "".join(f"  x{m:.2f} {S.PTS * (S.walk(qs, R1X, S.HALF_TOK * m)[0] - S.walk(qs, R1, S.HALF_TOK * m)[0]):+.2f}" for m in mults))
# who sits in the reached zone at x1.15 under each order
for name, key in (("R1", R1), ("R1X", R1X)):
    seq = sorted(q, key=key)
    left, n = S.HALF_TOK * 1.15, 0
    for it in seq:
        if left <= 0:
            break
        left -= it['tok']
        n += 1
    c = collections.Counter(R7.group(it) + (' big' if big(it) else '') for it in seq[:n + S.SWEEP_N])
    print(f"  {name:4s} x1.15: {n} full + 12 swept -> " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
