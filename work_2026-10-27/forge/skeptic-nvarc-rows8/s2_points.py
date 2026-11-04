"""skeptic-nvarc-rows8, step 2: convert the union-model speed-ups (s1) to public points with the same repo model the
proposer used (research2/budget_math/bm4_designs.py via forge/nvarc-stage/n5_points.py's E()), at T_switch 420 (the
proposed first ship) and with the ENDGAME x0.6 shrink. Also the direct eval2 reach result from s1 (+tasks, +tw)
converted at 0.83 pts per public-half task (1/120 x 100)."""
import importlib.util, os, sys, json
sys.stdout.reconfigure(encoding="utf-8")
os.environ["BM4_QUIET"] = "1"
spec = importlib.util.spec_from_file_location("bm4", "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/budget_math/bm4_designs.py")
bm4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(bm4)
D = dict(cap=61440, rv=3, sweep_margin=12)


class n5:  # verbatim copy of forge/nvarc-stage/n5_points.py E() and kcurve() (not imported: n5 writes files on import)
    KC = {5: 0, 330: 26.67, 360: 28.17, 390: 29.67, 420: 30.17, 450: 30.17, 480: 31.17, 540: 32.17, 600: 33.17, 645: 35.17}

    @staticmethod
    def kcurve(S):
        xs = sorted(n5.KC)
        for a, b in zip(xs, xs[1:]):
            if a <= S <= b:
                y = n5.KC[a] + (n5.KC[b] - n5.KC[a]) * (S - a) / (b - a)
                return 28.98 * y / 35.17
        return 28.98

    @staticmethod
    def E(S, k=1.0, nv_curve=None):
        P = dict(bm4.BASE, S=S, **D)
        Pn = dict(P, S=min(645, 5 + (S - 5) * k))
        nv, reached = bm4.nv_part(Pn)
        if nv_curve is not None:
            nv = nv_curve(Pn["S"])
        qp, var, info = bm4.qwen_part(P, reached)
        return nv + bm4.ALPHA * qp, nv, bm4.ALPHA * qp


base, *_ = n5.E(420)
kb, *_ = n5.E(420, nv_curve=n5.kcurve)
S1 = json.load(open("C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/skeptic-nvarc-rows8/s1_union_model.json"))
print("scenario (c4 ms per 4-row call, delta = extra cost of an 8-row call, cross-class branch sharing)")
for key, v in S1.items():
    if "c4=120" in key:
        continue
    k = v["k"]
    d = n5.E(420, k)[0] - base
    dk = n5.E(420, k, n5.kcurve)[0] - kb
    print(f"  {key:40s} DFS x{v['dfs_ratio']:.2f} k {k:.3f} | bm4 S420 raw {d:+.2f} (Kaggle nv curve {dk:+.2f}) -> x0.6 {0.6 * d:+.2f} ({0.6 * dk:+.2f}) "
          f"| eval2 reach +{v['d_reached']} tasks, tw {v['d_sw']:+.2f} = {0.833 * v['d_sw']:+.2f} raw NVARC-only")
print("\nfine k grid (bm4 S420 raw / Kaggle-curve raw):")
for k in (1.04, 1.06, 1.08, 1.10, 1.12, 1.14, 1.16, 1.18, 1.20, 1.22, 1.24, 1.26, 1.30):
    print(f"  k {k:.2f}: {n5.E(420, k)[0] - base:+.2f} / {n5.E(420, k, n5.kcurve)[0] - kb:+.2f}")
