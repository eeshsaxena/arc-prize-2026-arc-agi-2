"""What a degraded Kaggle host costs v7.4, in public LB points, and what each mitigation could return.
CPU only, standard library. Inputs are cited inline; NOTES.md explains them.

Usage: python -X utf8 infra_ev.py
"""
import math

# ---- conversions (FORGE_PLAN section 1 + tb5_joint_tswitch_output.txt)
PTS_PER_SOLVE = 0.31             # C1, both halves, model scale
HAIRCUT = 0.6                    # C1 haircut on deltas
# Qwen solves vs Qwen engine minutes at v7 speed (tb5: T_SWITCH 360/420/480 -> 35.9/30.7/26.9 solves; engine min = 720-20-T-7)
pts = [(720 - 20 - 360 - 7, 35.9), (720 - 20 - 420 - 7, 30.7), (720 - 20 - 480 - 7, 26.9)]
ALPHA = math.log(pts[0][1] / pts[2][1]) / math.log(pts[0][0] / pts[2][0])
Q_SOLVES, Q_MIN = pts[1][1], pts[1][0]
NVARC_PTS_PER_MIN = (0.0142, 0.0203)   # tb5 NVARC marginal at 420 (model scale), 420->450 and 390->420
QWEN_PTS_PER_MIN = (0.0138, 0.0229)    # tb5 Qwen marginal at v7 speed (haircut, model scale)


def qwen_loss_pts(token_frac_lost, haircut=True):
    s = Q_SOLVES * (1 - (1 - token_frac_lost) ** ALPHA)
    return s * PTS_PER_SOLVE * (HAIRCUT if haircut else 1.0) * (C2_SCALE if haircut else 1.0)


# this curve gives +0.36/10% tokens with the haircut; C2's central is 0.28, so haircut losses are scaled to C2
C2_SCALE = 0.28 / (Q_SOLVES * (1.1 ** ALPHA - 1) * PTS_PER_SOLVE * HAIRCUT)


print(f"Qwen solves ~ minutes^{ALPHA:.2f} (tb5 fit); 30.7 solves at {Q_MIN} engine min")
print(f"check: +10% tokens -> +{Q_SOLVES * (1.1 ** ALPHA - 1) * PTS_PER_SOLVE:.2f} pts unhaircut / "
      f"+{Q_SOLVES * (1.1 ** ALPHA - 1) * PTS_PER_SOLVE * HAIRCUT:.2f} haircut (C2 says 0.20-0.38, central 0.28)\n")

# ---- 1. slow inter-GPU link (Qwen phase only; NVARC is one GPU per rank and never all-reduces)
STEP = 162.1                      # ms, 24 x 39K decode step on Kaggle-like L4 (el1 fit, forge/engine-layout/el1_output.txt)
print("1. Slow inter-GPU link: decode step = STEP + (s - 1) x comm, tokens scale 1/step")
print("   comm ms/step (skeptic-nccl: 10 low / 16 mid / 25 high)")
rows = {}
for slow in (3, 10):
    for comm in (10, 16, 25):
        f = 1 - STEP / (STEP + (slow - 1) * comm)
        rows[(slow, comm)] = f
        print(f"   link {slow:2d}x slower, comm {comm:2d} ms: step {STEP + (slow - 1) * comm:5.0f} ms, tokens -{f:.0%} -> "
              f"{-qwen_loss_pts(f):.2f} pts (C2 central) / {-qwen_loss_pts(f, False):.2f} (model scale, no haircut)")
central_link = qwen_loss_pts(rows[(10, 16)])
print(f"   central (10x, 16 ms, C2 central): {-central_link:.2f} pts; the forum's 'decode >3x slower in extreme cases' needs "
      f"comm share >= {(3 - 1) / (10 - 1):.0%} at 10x")

# ---- 2. slow storage
print("\n2. Slow storage IO")
COPY_GIB, NVARC4B_GB = 28.77, 7.27
for mbs in (400, 100, 25, 10, 2, 1.2):
    print(f"   NFS {mbs:5.1f} MB/s aggregate: 27B copy {COPY_GIB * 2**30 / 1e6 / mbs / 60:6.1f} min "
          f"(rerun window ~413 min; commit window ~20 min) | 4B rank-0 read {NVARC4B_GB * 1e3 / mbs / 60:5.1f} min")
# 4B cold read: only rank 0 waits (ranks 1-3 hit the page cache in 1-3 s): GPU-min lost = delay; NVARC phase-min = delay/4
for delay_min in (1, 5, 11):
    lo, hi = (delay_min / 4) * NVARC_PTS_PER_MIN[0] * HAIRCUT, (delay_min / 4) * NVARC_PTS_PER_MIN[1]
    print(f"   rank-0 start {delay_min:2d} min late -> NVARC loses {delay_min / 4:.2f} phase-min -> -{lo:.3f}..-{hi:.3f} pts")
# serialized imports from the gcsfuse utility script (healthy: main 47-51 s, rank gaps 41-55 s; v4 61-66 s)
HEALTHY_STARTS = [122, 177, 222, 264]
for k in (1.5, 3, 10):
    main = 50 * k
    starts = [83 - 50 + main + 38 * k]
    for _ in range(3):
        starts.append(starts[-1] + 45 * k)
    lost_gpu_s = sum(starts) - sum(HEALTHY_STARTS)
    phase_min = lost_gpu_s / 4 / 60
    print(f"   gcsfuse imports {k:4.1f}x slower (all IO-bound): rank 3 starts at {starts[-1]:5.0f} s; NVARC loses "
          f"{phase_min:5.1f} phase-min -> -{phase_min * NVARC_PTS_PER_MIN[0] * HAIRCUT:.2f}..-{phase_min * NVARC_PTS_PER_MIN[1]:.2f} pts")

# ---- 3. expected cost per v7.4 draw and mitigation EVs
print("\n3. Expected cost per v7.4 draw (P = per-run probability of the degraded regime)")
P_LINK, P_FUSE10, P_FUSE_EXTREME, P_NFS_SLOW = 0.07, 0.04, 0.01, 0.03
link = P_LINK * central_link
fuse = P_FUSE10 * 0.3 + P_FUSE_EXTREME * 1.5
nfs = P_NFS_SLOW * 0.03
print(f"   slow link   P {P_LINK:.2f} x {central_link:.2f} = {link:.3f}")
print(f"   gcsfuse     P {P_FUSE10:.2f} x 0.30 + P {P_FUSE_EXTREME:.2f} x 1.5 = {fuse:.3f}")
print(f"   slow NFS    P {P_NFS_SLOW:.2f} x 0.03 = {nfs:.3f} (the v6 copy already moves the 27B read off the switch)")
print(f"   total expected cost vs a perfect host: {link + fuse + nfs:.2f} pts per draw (already inside v7's 34.44-34.86 draws "
      f"to the extent hosts were like this then)")

print("\n4. Mitigation EV per shipped draw (before P(ship by S2))")
nccl_adapt = P_LINK * 0.3 * 0.8 * central_link - 0.01          # fixable share 0.3, recovers 80%, minus ~30 s probe/run
print(f"   adaptive NCCL probe+choose: {P_LINK} x 0.3 fixable x 0.8 recovered x {central_link:.2f} - 0.01 = {nccl_adapt:+.3f}")
print(f"   venv-install defer (gcsfuse contention at NVARC start): ~{P_FUSE10 * 0.15 * 0.3 + P_FUSE_EXTREME * 0.3 * 1.5:+.3f}")
print(f"   install/copy retry loops (transient EIO kills the Qwen phase, -{Q_SOLVES * PTS_PER_SOLVE * HAIRCUT:.1f} pts): "
      f"P 0.005 x 0.7 x {Q_SOLVES * PTS_PER_SOLVE * HAIRCUT:.1f} = {0.005 * 0.7 * Q_SOLVES * PTS_PER_SOLVE * HAIRCUT:+.3f}")
print(f"   4B prefetch at cell 1: healthy +55 s rank-0 = {55 / 4 / 60 * 0.017:+.3f}; slow-NFS share {P_NFS_SLOW * 0.03:+.3f}")
print(f"   /tmp/qwen page-cache re-warm before T_SWITCH: P(evicted) 0.1 x <=2 min x 0.018 = {0.1 * 2 * 0.018:+.3f}")
print(f"   warm compile cache (constant, not infra): +5.1 min Qwen = {5.1 * 0.0138:+.3f}..{5.1 * 0.0229:+.3f}")
print(f"   10 more min of end margin (pre-cell-1 overhead): cost {-10 * 0.0138:.2f}..{-10 * 0.0229:.2f} vs protection ~+0.003")
