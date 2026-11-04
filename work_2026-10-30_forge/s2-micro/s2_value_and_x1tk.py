"""S2 micro-levers: (1) what a lever that only reaches S2 is worth in the FINAL score, (2) X1-T-K keep vs drop.

(1) Final = max(private of pick 1, pick 2). With S1 = v7.4 and S2 = v7.4 + lever (gain d per draw), both healthy and
    both picked, the final gains E[max(A, B + d)] - E[max(A, B)] over S2 = another v7.4 draw (A, B iid N(0, sd)).
    For d << sd this is ~0.5 d (dE/dd = P(B > A) = 1/2). A broken S2 (below the pick floor) falls back to
    {S1, v7 draw 2}: cost = E[max(A, B)] - E[max(A, V7)], V7 = a v7 draw, mean -(0.53 + R) below v7.4.
(2) X1-T-K: prior over the true token-efficiency multiplier m of T 1.0, P(GO | m) from x1t_kaggle/x1tk_power_output.txt
    (AB-48), speed factor Q_true ~ U(0.89, 0.96) (fresh-lever hunt: MTP acceptance 2.54 -> 2.26-2.42), the speed rule
    rho_meas x Q_meas >= 1.10 with Q_meas = Q_true x host ratio (tok/s path: lognormal sd 0.12 between two Kaggle hosts;
    acceptance path: no host term), twin G-C pass 0.9, per-draw points 0.7 x (m Q - 1) / 0.25 (GOLD2 5.2.1 / C2).
Run: python -I s2_value_and_x1tk.py   (CPU, a few seconds)
"""
import math
import random

rng = random.Random(11)
N = 200_000

print("(1) final-score value of a per-draw gain d that reaches S2 only (S1 = v7.4 draw, both picked)")
for sd in (0.3, 0.8, 1.65):
    row = []
    for d in (0.05, 0.10, 0.25, 0.50):
        s = 0.0
        for _ in range(N // 4):
            a, b = rng.gauss(0, sd), rng.gauss(0, sd)
            s += max(a, b + d) - max(a, b)
        row.append(f"d {d:.2f} -> {s / (N // 4):+.3f} ({s / (N // 4) / d:.2f} d)")
    print(f"  private draw sd {sd:4.2f}: " + "; ".join(row))
for sd in (0.3, 0.8):
    for gap in (0.53, 0.98):
        s = 0.0
        for _ in range(N // 4):
            a, b, v = rng.gauss(0, sd), rng.gauss(0, sd), rng.gauss(-gap, sd)
            s += max(a, b) - max(a, v)
        print(f"  broken S2 (falls back to a v7 draw {gap:.2f} below v7.4), sd {sd}: cost {s / (N // 4):.3f} pts")

print("\n(2) X1-T-K per-draw EV of its T twin in S2 (then x0.5 for the final, as in (1))")
POWER = {0.8: 0.03, 1.0: 0.16, 1.25: 0.45, 1.5: 0.68}   # P(GO | true effect), AB-48
PRIORS = {"skeptical": {0.8: 0.30, 1.0: 0.50, 1.25: 0.15, 1.5: 0.05},
          "neutral": {0.8: 0.20, 1.0: 0.40, 1.25: 0.25, 1.5: 0.15}}


def rho_meas_given_go(m):
    # crude: a GO reads rho >= 1.25; a true effect above that reads near m (+ noise), below it near the threshold
    return max(1.25, m) + abs(rng.gauss(0, 0.10))


for pname, prior in PRIORS.items():
    for path, host_sd in (("tok/s Q (two hosts)", 0.12), ("acceptance Q (host-free)", 0.0)):
        ev = pgo = pship = 0.0
        for m, p in prior.items():
            n_pass = 0
            pts = 0.0
            K = 20_000
            for _ in range(K):
                q = rng.uniform(0.89, 0.96)
                qm = q * math.exp(rng.gauss(0, host_sd)) if host_sd else q
                if rho_meas_given_go(m) * qm >= 1.10:
                    n_pass += 1
                    pts += 0.7 * (m * q - 1) / 0.25
            ps = n_pass / K
            pgo += p * POWER[m]
            pship += p * POWER[m] * ps * 0.9
            ev += p * POWER[m] * 0.9 * (pts / K)
        print(f"  prior {pname:9s} | {path:26s}: P(GO) {pgo:.2f}, P(twin ships) {pship:.2f}, per-draw EV {ev:+.3f}, "
              f"final (S2 only, x0.5) {ev / 2:+.3f}")
