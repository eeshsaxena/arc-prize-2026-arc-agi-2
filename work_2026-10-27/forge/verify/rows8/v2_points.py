"""Re-convert the CORRECTED rows8 speed-up (v1_tree_zip: k 1.095..1.177) to public points with the same bm4 machinery
the lever used (E() copied from forge/nvarc-stage/n5_points.py; not imported, because that script rewrites its json),
plus the gold-plan calibrated NVARC slope (NVARC(300) 28.1 -> NVARC(420) 29.0, GOLD_TRACK_PLAN section 3.4)."""
import importlib.util, json, sys, os
sys.stdout.reconfigure(encoding="utf-8")
os.environ["BM4_QUIET"] = "1"
spec = importlib.util.spec_from_file_location("bm4", "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/budget_math/bm4_designs.py")
bm4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(bm4)
D = dict(cap=61440, rv=3, sweep_margin=12)
KC = {5: 0, 330: 26.67, 360: 28.17, 390: 29.67, 420: 30.17, 450: 30.17, 480: 31.17, 540: 32.17, 600: 33.17, 645: 35.17}


def kcurve(S):
    xs = sorted(KC)
    for a, b in zip(xs, xs[1:]):
        if a <= S <= b:
            return 28.98 * (KC[a] + (KC[b] - KC[a]) * (S - a) / (b - a)) / 35.17
    return 28.98


def E(S, k=1.0, nv_curve=None):
    P = dict(bm4.BASE, S=S, **D)
    Pn = dict(P, S=min(645, 5 + (S - 5) * k))
    nv, reached = bm4.nv_part(Pn)
    if nv_curve is not None:
        nv = nv_curve(Pn["S"])
    qp, var, info = bm4.qwen_part(P, reached)
    return nv + bm4.ALPHA * qp


base = E(420); kb = E(420, nv_curve=kcurve)
V = json.load(open("C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/verify/rows8/v1_tree_zip.json"))
print(f"baseline E(420) {base:.2f}, Kaggle-label curve {kb:.2f}")
for key, v in V.items():
    k = v["k"]
    d = E(420, k) - base
    dk = E(420, k, kcurve) - kb
    extra_min = (420 - 5) * (k - 1)
    g = 0.9 / 120 * extra_min
    print(f"c4_c8/c4 {key:10s} k {k:.3f}: bm4 dE {d:+.2f} (Kaggle-label curve {dk:+.2f}) -> x0.6 {0.6 * d:+.2f} / {0.6 * dk:+.2f} | "
          f"gold-plan NVARC slope 0.0075 pts/min x {extra_min:.0f} extra NVARC-min -> {g:+.2f}")
for k in (1.05, 1.10, 1.14, 1.18, 1.25, 1.33):
    print(f"  k {k:.2f}: bm4 dE {E(420, k) - base:+.2f}  Kaggle-curve {E(420, k, kcurve) - kb:+.2f}")
