"""nvarc-stage lens, step 5: convert an NVARC-stage speed-up into public points with the repo's own budget model
(research2/budget_math/bm4_designs.py: nv_part + alpha * qwen_part, alpha calibrated so v3 = 33.0; ENDGAME convention
shrinks model deltas x0.6). A speed-up factor k (NVARC needs k x the old time for the same work) means NVARC with
T_switch S covers what the old NVARC covered at S_eff = 5 + (S - 5) * k. Qwen keeps its own budget from S.
Design = v5/v7 family: cap 61,440, rv 3, sweep margin 12 (bm4 'v5: T420 true 60K rv3 sweep 12').
Also reports the Kaggle-label NVARC curve (n3) as an alternative nv_part."""
import importlib.util, os, sys, json
sys.stdout.reconfigure(encoding="utf-8")
os.environ["BM4_QUIET"] = "1"
spec = importlib.util.spec_from_file_location("bm4", "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/budget_math/bm4_designs.py")
bm4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(bm4)
D = dict(cap=61440, rv=3, sweep_margin=12)


def E(S, k=1.0, nv_curve=None):
    P = dict(bm4.BASE, S=S, **D)
    Pn = dict(P, S=min(645, 5 + (S - 5) * k))
    nv, reached = bm4.nv_part(Pn)
    if nv_curve is not None:
        nv = nv_curve(Pn["S"])
    qp, var, info = bm4.qwen_part(P, reached)
    return nv + bm4.ALPHA * qp, nv, bm4.ALPHA * qp


# Kaggle-label NVARC curve (n3 output: solved task-wt reached vs T; full 35.17), scaled to nv_mean 28.98
KC = {5: 0, 330: 26.67, 360: 28.17, 390: 29.67, 420: 30.17, 450: 30.17, 480: 31.17, 540: 32.17, 600: 33.17, 645: 35.17}


def kcurve(S):
    xs = sorted(KC)
    for a, b in zip(xs, xs[1:]):
        if a <= S <= b:
            y = KC[a] + (KC[b] - KC[a]) * (S - a) / (b - a)
            return 28.98 * y / 35.17
    return 28.98


base, nv0, q0 = E(420)
kb, knv0, kq0 = E(420, nv_curve=kcurve)
print(f"alpha {bm4.ALPHA:.3f}; baseline v5/v7 design T420: E {base:.2f} (nv {nv0:.2f} q {q0:.2f}); with Kaggle-label nv curve E {kb:.2f}")
print("k = NVARC speed-up (old time / new time); best S scanned 300..450")
res = {}
for k in (1.1, 1.2, 1.35, 1.5, 1.8):
    e420, nv, q = E(420, k)
    ke420, *_ = E(420, k, kcurve)
    best = max(((E(S, k)[0], S) for S in range(300, 451, 10)))
    kbest = max(((E(S, k, kcurve)[0], S) for S in range(300, 451, 10)))
    res[k] = dict(d420=e420 - base, dbest=best[0] - base, Sbest=best[1], kd420=ke420 - kb, kdbest=kbest[0] - kb, kSbest=kbest[1])
    print(f"  k {k:4.2f}: keep T420 -> dE {e420 - base:+.2f} (Kaggle curve {ke420 - kb:+.2f}) | best S {best[1]} dE {best[0] - base:+.2f} "
          f"(Kaggle curve best S {kbest[1]} {kbest[0] - kb:+.2f})  | x0.6 shrink: {0.6 * (e420 - base):+.2f}..{0.6 * max(best[0] - base, kbest[0] - kb):+.2f}")
json.dump(res, open("C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/nvarc-stage/n5_points.json", "w"), indent=1)
# marginal value of one NVARC minute / one Qwen minute around T420 (model)
e1 = E(430)[0]; e0 = E(410)[0]
print(f"model dE/dS around 420 (more NVARC, less Qwen): {(e1 - e0) / 20:+.4f} pts/min")

print("\n=== rows8 speed-up range from n3 (DFS x0.8 / x0.65 / x0.55 on ctx<=3600 -> k 1.14 / 1.25 / 1.33) ===")
for k in (1.0, 1.06, 1.14, 1.25, 1.33):
    cols = []
    for S in (360, 390, 420):
        e, nv, q = E(S, k); ke, *_ = E(S, k, kcurve)
        cols.append(f"S{S}: {e - base:+.2f} (Kag {ke - kb:+.2f})")
    print(f"  k {k:4.2f}: " + " | ".join(cols))
