"""verify/spec3d V3: re-run the lever's own engine sim (forge/engine-layout/el2_kv_pressure_sim.py, imported read-only)
with the step model MEASURED ON KAGGLE (v2: EXP-T phase 1, 247 intervals, step = 114.8 + 6.97 ms/GB) instead of the
rental 2-point fit (70.8 + 11.91 ms/GB, then x kappa 0.78).
Scenarios for the patched slope b_fix (unknown on Kaggle; the microbenchmark would measure it):
  S0  lever's absolute claim: one 3D pass at the rental no-spec rate x1.125 = 7.94 ms/GB  (>= Kaggle 6.97 -> no gain)
  S1  the rental MTP/no-spec RATIO transfers: 6.97 x 1.125/1.69 = 4.64 ms/GB (lever's mechanism, full effect)
  S2  half of S1: 5.80 ms/GB
  S3  physical floor: one KV pass at 80% of L4's 300 GB/s (4.17 ms/GB) x1.125 = 4.69 ms/GB (~ S1)
"""
import sys, statistics as st
sys.path.insert(0, "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/engine-layout")
import el2_kv_pressure_sim as S

seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 16)
S.A_MS = 114.8
B0 = 6.97
for calib in (False, True):
    k = 1.0
    if calib:
        for _ in range(3):
            tps = st.mean(S.run(s, kappa=k, b=B0)["tps"] for s in range(6))
            k *= tps / 355.0
    base = [S.run(s, kappa=k, b=B0) for s in seeds]
    print(f"\n=== Kaggle step model a=114.8 b={B0}, kappa={k:.3f} ({'recalibrated to 355 tok/s' if calib else 'raw Kaggle'})")
    S.summarize("v7 baseline", base)
    for name, bf in (("S0 fix = 7.94 (lever absolute)", min(7.94, B0)), ("S1 ratio transfer 4.64", B0 * 1.125 / 1.69),
                     ("S2 half of S1 5.80", B0 - 0.5 * (B0 - B0 * 1.125 / 1.69)), ("S3 80%-of-peak floor 4.69", 4.69)):
        res = [S.run(s, kappa=k, b=bf) for s in seeds]
        S.summarize(name, res, base)
# the lever's own setting for reference (rental model, kappa calibrated)
S.A_MS = 70.8
k = 1.0
for _ in range(3):
    tps = st.mean(S.run(s, kappa=k, b=11.91)["tps"] for s in range(6))
    k *= tps / 355.0
base = [S.run(s, kappa=k, b=11.91) for s in seeds]
print(f"\n=== lever's rental model a=70.8 b=11.91 kappa={k:.3f} (reproduction)")
S.summarize("v7 baseline", base)
S.summarize("fix 7.94", [S.run(s, kappa=k, b=7.94) for s in seeds], base)
print(f"   implied decode step at 24 x 39K: {k*(70.8+11.91*7.67):.1f} ms (Kaggle measured {114.8+6.97*7.67:.1f}); "
      f"KV share {11.91*7.67/(70.8+11.91*7.67):.0%} vs Kaggle {6.97*7.67/(114.8+6.97*7.67):.0%}")
