"""P(GO) of the X1-T gate designs at n = 48 (X1T_PREREG.md, 'Why the design matters'). Laptop only, CPU, ~1 min.

Model [M]: per-output solve probability p_i ~ Beta(0.47 + b_i, 1.03 + 1 - b_i), i.e. a heterogeneous prior with mean
15/48 conditioned on the observed baseline outcome b_i. The rental host multiplies both rental arms' p by `host`, and
T 1.0 multiplies the T-arm's p by `effect` (capped at 1). DET is assumed equal per output in every arm, so rho is the
solve ratio. The gates are x1t_score.py's, with lb80 over 1,000 paired task resamples.
  python x1t_power.py [--sims 2000]
"""
import argparse, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default=os.path.join(HERE, "g2c_baseline_per_output.json"))
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    base = json.load(open(a.baseline))["outputs"]
    keys = list(base)
    tasks = sorted({base[k]["task"] for k in keys})
    n, nt = len(keys), len(tasks)
    bh = np.array([float(base[k]["correct"]) for k in keys])
    M = np.zeros((n, nt))
    M[np.arange(n), [tasks.index(base[k]["task"]) for k in keys]] = 1
    rng = np.random.default_rng(20261028)
    boot = rng.multinomial(nt, [1 / nt] * nt, size=a.boot)

    def passes(h1, hr, rel_floor):
        H1, Hr = h1.sum(), hr.sum()
        if H1 < 14 or (rel_floor and H1 < Hr - 1) or Hr == 0 or H1 / Hr < 1.25:
            return False
        a1, ar = boot @ (h1 @ M), boot @ (hr @ M)
        r = np.where(ar > 0, a1 / np.maximum(ar, 1e-9), np.inf)
        return np.sort(r)[int(0.2 * a.boot)] >= 1.0

    print("host  effect   P(GO) A (vs 10-07)  AB (vs same-box ctl)  pooled T0.6 (not used)")
    for host in (1.0, 0.85, 1.15):
        for eff in (0.8, 1.0, 1.25):
            go = {"A": 0, "AB": 0, "pooled": 0}
            for _ in range(a.sims):
                p = rng.beta(0.47 + bh, 1.03 + 1 - bh)
                h1 = (rng.random(n) < np.minimum(1, host * eff * p)).astype(float)
                hc = (rng.random(n) < np.minimum(1, host * p)).astype(float)
                go["A"] += passes(h1, bh, False)
                go["AB"] += passes(h1, hc, True)
                go["pooled"] += passes(h1, (bh + hc) / 2, True)
            print("x%.2f  x%.2f    %.2f                %.2f                  %.2f" % (
                host, eff, go["A"] / a.sims, go["AB"] / a.sims, go["pooled"] / a.sims))


if __name__ == "__main__":
    main()
