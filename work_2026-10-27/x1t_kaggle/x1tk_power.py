"""P(GO) of the X1-T-K gate (X1TK_PREREG.md, 'Power'). Laptop only, CPU, ~2 min.

x1t_power.py's model, unchanged (per-output p_i ~ Beta(0.47 + b_i, 1.03 + 1 - b_i) conditioned on the 10-07 baseline
outcome b_i; the T arm multiplies p by `effect`; DET equal per output, so rho is the solve ratio; lb80 over 1,000
paired task resamples), applied to the X1-T-K designs:
  AB-48  same-box A/B, both arms complete (the default; = x1t_power's AB column at host x1.00)
  AB-44  a cut: 4 random keys missing in each arm independently; gates on the paired keys AND on the union with the
         missing records imputed as unsolved (the pre-registered union check)
  A-48   the T 1.0 arm alone against the 15/48 historical baseline (the fallback considered and NOT chosen), at a
         Kaggle-vs-rental host factor of x0.85 / x1.00 / x1.15
  python x1tk_power.py [--sims 2000]   (output kept in x1tk_power_output.txt)
"""
import argparse, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "..", "gold_rental", "kit_x1t", "g2c_baseline_per_output.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    base = json.load(open(BASE))["outputs"]
    keys = list(base)
    tasks = sorted({base[k]["task"] for k in keys})
    n, nt = len(keys), len(tasks)
    bh = np.array([float(base[k]["correct"]) for k in keys])
    M = np.zeros((n, nt))
    M[np.arange(n), [tasks.index(base[k]["task"]) for k in keys]] = 1
    rng = np.random.default_rng(20261028)
    boot = rng.multinomial(nt, [1 / nt] * nt, size=a.boot)

    def passes(h1, hr, mask, rel_floor=True):
        h1, hr = h1 * mask, hr * mask
        H1, Hr = h1.sum(), hr.sum()
        if H1 < 14 or (rel_floor and H1 < Hr - 1) or Hr == 0 or H1 / Hr < 1.25:
            return False
        a1, ar = boot @ (h1 @ M), boot @ (hr @ M)
        r = np.where(ar > 0, a1 / np.maximum(ar, 1e-9), np.inf)
        return np.sort(r)[int(0.2 * a.boot)] >= 1.0

    print("effect  AB-48 (default)  AB-44 (cut: paired + union)  | A-48 vs 10-07, host x0.85 / x1.00 / x1.15")
    for eff in (0.8, 1.0, 1.25, 1.5):
        go = {"ab48": 0, "ab44": 0, "a85": 0, "a100": 0, "a115": 0}
        for _ in range(a.sims):
            p = rng.beta(0.47 + bh, 1.03 + 1 - bh)
            u1, uc = rng.random(n), rng.random(n)
            h1 = (u1 < np.minimum(1, eff * p)).astype(float)
            hc = (uc < p).astype(float)
            go["ab48"] += passes(h1, hc, np.ones(n))
            mT, mC = np.ones(n), np.ones(n)
            mT[rng.choice(n, 4, replace=False)] = 0
            mC[rng.choice(n, 4, replace=False)] = 0
            pair = mT * mC
            union = np.maximum(mT, mC)
            go["ab44"] += passes(h1, hc, pair) and passes(h1 * mT, hc * mC, union)  # missing = imputed unsolved
            for host, kk in ((0.85, "a85"), (1.0, "a100"), (1.15, "a115")):
                ht = (u1 < np.minimum(1, host * eff * p)).astype(float)
                go[kk] += passes(ht, bh, np.ones(n), rel_floor=False)
        s = a.sims
        print("x%.2f   %.2f             %.2f                         | %.2f / %.2f / %.2f" % (
            eff, go["ab48"] / s, go["ab44"] / s, go["a85"] / s, go["a100"] / s, go["a115"] / s))


if __name__ == "__main__":
    main()
