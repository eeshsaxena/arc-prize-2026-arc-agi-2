"""half-cost-skeptic, part 4: paired task-bootstrap of the NVARC side only: q * NVARC_half(T, k) - NVARC_full(420)
(tb4 machinery, anchored x SC). Shows how much of the T420-variant gain rests on the few expensive tail tasks."""
import sys, io, contextlib, random
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/verify/half-cost-skeptic')
with contextlib.redirect_stdout(io.StringIO()):
    import hc1_halfcost_joint as J
N4 = J.N4
rng = random.Random(11); res = {}
for it in range(2000):
    tasks = [rng.choice(N4.keys) for _ in range(240)]
    full = N4.pts_at(J.completions_k(tasks, 1.0), 420) * J.SC
    for k in (0.61, 0.66):
        ev = J.completions_k(tasks, k)
        for T in (260, 340, 420):
            h = N4.pts_at(ev, T) * J.SC
            for q in (0.88, 0.91, 0.95):
                res.setdefault((k, T, q), []).append(q * h - full)
for key in sorted(res):
    v = sorted(res[key]); n = len(v)
    print(f'k {key[0]} T{key[1]} q {key[2]:.2f}: NVARC delta mean {sum(v)/n:+.2f} 90% [{v[int(.05*n)]:+.2f}, {v[int(.95*n)]:+.2f}] P(<0) {sum(x < 0 for x in v)/n:.2f}')
