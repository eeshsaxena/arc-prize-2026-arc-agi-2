"""Skeptic SK3: (1) validate the KV-GB scale on Kaggle (usage-derived KV growth vs generated tokens x 8,192 B/token/GPU),
(2) re-price the spec-verify 3D lever with the Kaggle-measured local slope instead of the rental two-point chord."""
import re
B = "C:/Users/eeshs/Downloads/arc-prize-2026/"
RE_T = re.compile(r"(\d\d:\d\d:\d\d) \[loggers.py:\d+\] Engine 000: Avg prompt throughput: ([0-9.]+) tokens/s, Avg generation throughput: ([0-9.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([0-9.]+)%")
N = 917.5
for p in ["server_A_untuned.log", "server_A3_tuned.log", "server_A_untuned_2.log"]:
    rows = []
    for l in open(B + "work_2026-10-27/exp_f_kaggle/out2/expf/" + p, errors="ignore"):
        m = RE_T.search(l)
        if m and float(m[2]) == 0 and int(m[4]) == 24 and int(m[5]) == 0 and float(m[3]) > 300:
            h, mi, s = map(int, m[1].split(":"))
            rows.append((h * 3600 + mi * 60 + s, float(m[3]), float(m[6]) / 100 * N * 1600 * 8192 / 1e9))
    dt = rows[-1][0] - rows[0][0]
    dkv = rows[-1][2] - rows[0][2]
    gen = sum(r[1] for r in rows) / len(rows)
    print(f"{p:24s} {dt / 60:4.1f} min: usage-derived KV growth {dkv / dt * 60:.3f} GB/min vs gen {gen:.0f} tok/s x 8192 B = "
          f"{gen * 8192 * 60 / 1e9:.3f} GB/min  (ratio {dkv / dt / (gen * 8192 / 1e9):.2f}; block rounding makes usage step in 1,600-token blocks)")

print("\nRe-pricing at the operating point 24 x 39K (KV/GPU 7.67 GB):")
KV = 24 * 39000 * 8192 / 1e9
kag_a, kag_b = 103.3, 7.19          # SK2: mean of the three EXP-F v2 Kaggle fits (7.03 / 7.23 / 7.32 ms/GB, +-0.8)
ren_a, ren_b, fix_b = 70.8, 11.91, 7.94
s_k = kag_a + kag_b * KV
print(f"  Kaggle v7 engine (EXP-F v2 fit): step {s_k:.1f} ms, KV term {kag_b * KV:.1f} ms = {kag_b * KV / s_k:.0%} of the step "
      f"(lever assumed {ren_b * KV:.1f} ms = {ren_b * KV / (ren_a + ren_b * KV):.0%})")
print(f"  lever's own 'fixed' slope {fix_b} ms/GB is ABOVE the Kaggle-measured current slope {kag_b} -> its own fix model predicts "
      f"{(kag_a + kag_b * KV) / (kag_a + fix_b * KV) - 1:+.1%} on Kaggle")
print("  scenarios for the Kaggle patched slope (kernel ratio r = patched/stock KV-term time):")
for r in (1.0, 0.85, 0.70, 0.60, 0.50):
    s1 = kag_a + kag_b * r * KV
    dec = s_k / s1 - 1
    run_lo, run_hi = dec * 0.55, dec * 0.65
    print(f"    r {r:.2f}: decode {dec:+5.1%} -> run tokens {run_lo:+5.1%}..{run_hi:+5.1%} -> pts {run_lo * 100 * 0.020:+.2f}..{run_hi * 100 * 0.038:+.2f} "
          f"(central {dec * 0.6 * 100 * 0.028:+.2f})")
# implied DRAM passes: per-pass time (drafter removed) vs L4 bandwidth
per_pass = kag_b / 1.125
print(f"\n  Kaggle per-target-pass cost {per_pass:.2f} ms/GB = {1000 / per_pass:.0f} GB/s per KV pass-equivalent.")
for bw in (200, 240, 270, 300):
    print(f"    if DRAM ran at {bw} GB/s the 2D path could be reading at most {per_pass * bw / 1000:.2f} KV passes")
print(f"  rental no-spec 3D q_len-1 decode: {1000 / 7.05:.0f} GB/s per pass (el1). The patched path must beat {1000 / per_pass:.0f} GB/s to gain at all.")
