"""Critic c1: value of making S1 the strongest gated config (v7.4 when G-R passes) instead of v7.3 by default.

Kaggle scores the better of the 2 final picks on the private LB. Picks are set by Eesh before 11-02 23:59 UTC
(05:29 IST 11-03), so in practice only draws that have LANDED and been health-checked by the pick time count.
All numbers are [M]; inputs are the GOLD2 plan's own: v7.3 +0.53, v7.4 +0.98 (vs v7), P(G-R pass) 0.6,
per-draw sd 0.80 (our two v7 draws, 34.72 / 34.86) or 1.65 (FORGE, NVARC-dominated).
"""
import math, random

def emax2(m1, m2, s):
    # E[max(X, Y)], X ~ N(m1, s), Y ~ N(m2, s), independent
    th = s * math.sqrt(2.0)
    d = m1 - m2
    z = d / th
    Phi = 0.5 * (1 + math.erf(z / math.sqrt(2)))
    phi = math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    return m1 * Phi + m2 * (1 - Phi) + th * phi

V73, V74, PGR = 0.53, 0.98, 0.60
print("E[max of the 2 picks] relative to v7's mean, public-LB points [M]")
for s in (0.80, 1.65):
    plan = emax2(V73, V74, s)        # plan, G-R pass branch: S1 v7.3, S2 v7.4
    crit = emax2(V74, V74, s)        # critic: S1 v7.4, S2 v7.4 draw 2
    fail = emax2(V73, V73, s)        # G-R fails: both plans give 2 x v7.3
    print(f"  sd {s:.2f}: G-R pass: plan {{v7.3, v7.4}} {plan:.3f}  critic {{v7.4, v7.4}} {crit:.3f}  delta {crit-plan:+.3f}"
          f" | G-R fail: both {fail:.3f}")
    print(f"           weighted gain of the critic order = P(G-R) x delta = {PGR*(crit-plan):+.3f} pts")

# Calendar: pending limit (one scoring at a time, staff post 747515) + 1/day (UTC) + picks set by ~17:00 UTC 11-02.
print()
print("Calendar [M]: S1 push time t1 (h after Sat 00:00 UTC), turnaround T ~ U(14, 25) h; S2 at max(Sun 00:00, S1 land);")
print("S3 at max(Mon 00:00, S2 land); a draw counts for picks only if it lands by Mon 17:00 UTC (Eesh awake) or 23:00 (session).")
random.seed(7)
N = 200000
for t1 in (1.5, 2.5, 4.0, 6.0, 9.0):
    for pick_h in (17.0, 23.0):
        cnt = [0, 0, 0]
        for _ in range(N):
            T = [random.uniform(14, 25) for _ in range(3)]
            l1 = t1 + T[0]
            s2 = max(24.0, l1); l2 = s2 + T[1]
            if s2 >= 48.0:  # S2 pushed into Monday: then S3 is lost
                s3 = None
            else:
                s3 = max(48.0, l2)
            l3 = s3 + T[2] if (s3 is not None and s3 < 72.0) else 1e9
            deadline_pick = 48.0 + pick_h
            n = sum(x <= deadline_pick for x in (l1, l2, l3))
            if l1 <= deadline_pick: cnt[0] += 1
            if l2 <= deadline_pick: cnt[1] += 1
            if l3 <= deadline_pick: cnt[2] += 1
        print(f"  S1 at Sat {t1:4.1f} h, picks by Mon {pick_h:4.1f} UTC: P(S1 landed) {cnt[0]/N:.2f}  P(S2) {cnt[1]/N:.2f}  P(S3) {cnt[2]/N:.2f}")

print()
print("Sensitivity [M]: reset hour R (h after Sat 00:00 UTC), S1 at R + 2.5 h (v7.3) or R + 4.0 h (v7.4 after the serial")
print("K1 -> K4 path); T ~ U(14, Tmax). Columns: P(S2 lands by Mon 17:00 / 23:00 UTC) and P(S3 lands by 17:00 / 23:00).")
def cal(R, lag, Tmax, N=100000):
    out = {17.0: [0, 0, 0], 23.0: [0, 0, 0]}
    for _ in range(N):
        T = [random.uniform(14, Tmax) for _ in range(3)]
        t1 = R + lag
        day1 = 24.0 * math.floor(t1 / 24.0)
        l1 = t1 + T[0]
        s2 = max(day1 + 24.0, l1); l2 = s2 + T[1] if s2 < 72.0 else 1e9
        s3 = max(math.floor(s2 / 24.0) * 24.0 + 24.0, l2) if s2 < 72.0 else 1e9
        l3 = s3 + T[2] if s3 < 72.0 else 1e9
        for ph in out:
            dl = 48.0 + ph
            out[ph][0] += l1 <= dl; out[ph][1] += l2 <= dl; out[ph][2] += l3 <= dl
    return {ph: [x / N for x in v] for ph, v in out.items()}
for R in (0.0, 12.0, 24.0):
    for Tmax in (25.0, 30.0):
        for lag in (2.5, 4.0):
            r = cal(R, lag, Tmax)
            print(f"  R {R:4.1f} h  Tmax {Tmax:4.1f}  S1 at R+{lag:.1f}: P(S1) {r[17.0][0]:.2f}/{r[23.0][0]:.2f}  P(S2) {r[17.0][1]:.2f}/{r[23.0][1]:.2f}  P(S3) {r[17.0][2]:.2f}/{r[23.0][2]:.2f}")

print()
print("If only S1 surely counts (late reset or long queue), the other pick is a v7 draw (mean 0, same sd) [M]:")
for s in (0.80, 1.65):
    a = emax2(V73, 0.0, s); b = emax2(V74, 0.0, s)
    print(f"  sd {s:.2f}: E[max(v7.3, v7)] {a:.3f}  E[max(v7.4, v7)] {b:.3f}  delta {b-a:+.3f}  x P(G-R) {PGR*(b-a):+.3f}")
