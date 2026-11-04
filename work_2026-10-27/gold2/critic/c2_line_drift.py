"""Critic c2: the top-100 line is a moving target. [M] from [V] snapshots:
forum2/lb/lb_compare_2026-10-27T0449.txt (rank 100: 10-24T05:57 34.86, 10-26T18:59 36.11, 10-27T04:49 36.11) and
gold2/lb-evidence/raw/arc-prize-2026-arc-agi-2-publicleaderboard-2026-10-27T20_06_15.csv (ranks 98-100 at 36.25).
Means as in gold2/planner/plan_math.py: v7 34.79 (mean of 34.72 / 34.86), v7.3 +0.53, v7.4 +0.98."""
import math
snaps = [("10-24T05:57", 0.0, 34.86), ("10-26T18:59", 2.54, 36.11), ("10-27T04:49", 2.95, 36.11), ("10-27T20:06", 3.59, 36.25)]
full = (snaps[-1][2] - snaps[0][2]) / (snaps[-1][1] - snaps[0][1])
recent = (snaps[-1][2] - snaps[1][2]) / (snaps[-1][1] - snaps[1][1])
days_left = 6.16  # 10-27 20:06 -> 11-02 23:59
print(f"rank-100 drift: {full:.2f}/day over 3.6 days, {recent:.2f}/day over the last 1.05 days")
print(f"projected rank-100 line at 11-02 23:59: {36.25 + recent*days_left:.2f} (recent rate) .. {36.25 + full*days_left:.2f} (3.6-day rate)")
def p_gt(m, s, L, k):
    z = (L - m) / s
    p1 = 0.5 * math.erfc(z / math.sqrt(2))
    return 1 - (1 - p1) ** k
base = 34.79
print("P(best public of k new draws > L) [M]")
for name, g in (("v7.3", 0.53), ("v7.4", 0.98)):
    for s in (0.80, 1.65):
        row = "  ".join(f"L {L:.2f}: k1 {p_gt(base+g, s, L, 1):.2f} k2 {p_gt(base+g, s, L, 2):.2f}" for L in (36.25, 37.0, 37.5, 38.0))
        print(f"  {name} sd {s:.2f} | {row}")
