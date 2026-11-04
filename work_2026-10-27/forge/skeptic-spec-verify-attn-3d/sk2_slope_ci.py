"""Skeptic SK2: slope confidence intervals per EXP-F v2 server (Kaggle 4xL4, pure decode C24) + binned view,
and the same for the v7 commit short-context cluster. Also checks time drift (throttling) as a confounder."""
import re, math
B = "C:/Users/eeshs/Downloads/arc-prize-2026/"
RE_T = re.compile(r"(\d\d:\d\d:\d\d) \[loggers.py:\d+\] Engine 000: Avg prompt throughput: ([0-9.]+) tokens/s, Avg generation throughput: ([0-9.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([0-9.]+)%")
RE_S = re.compile(r"Mean acceptance length: ([0-9.]+)")
N, G = 917.5, 9
def pts(p):
    out = []; last = None
    L = open(B + p, errors="ignore").read().splitlines()
    for i, l in enumerate(L):
        m = RE_T.search(l)
        if not m: continue
        hh, mm, ss = map(int, m[1].split(":")); t = hh * 3600 + mm * 60 + ss
        pr, gen, run, wait, kv = float(m[2]), float(m[3]), int(m[4]), int(m[5]), float(m[6]) / 100
        acc = next((float(RE_S.search(x)[1]) for x in L[i + 1:i + 4] if RE_S.search(x)), None)
        if pr == 0 and run == 24 and wait == 0 and acc and gen > 50 and last and last[0] == 0 and last[2] == 24:
            ctx = (kv * N - run * G) * 1600 / run
            out.append((t, run * ctx * 8192 / 1e9, run * acc / gen * 1000, acc, gen))
        last = (pr, gen, run)
    return out
def ols(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs); sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx; a = my - b * mx
    res = [y - a - b * x for x, y in zip(xs, ys)]
    s2 = sum(r * r for r in res) / (n - 2)
    return a, b, math.sqrt(s2 / sxx), math.sqrt(s2)
for p in ["work_2026-10-27/exp_f_kaggle/out2/expf/server_A_untuned.log", "work_2026-10-27/exp_f_kaggle/out2/expf/server_A3_tuned.log",
          "work_2026-10-27/exp_f_kaggle/out2/expf/server_A_untuned_2.log"]:
    P = pts(p)
    a, b, se, sd = ols([x[1] for x in P], [x[2] for x in P])
    # tokens-per-second form: does gen tok/s per accepted length fall with KV as predicted?
    t0 = P[0][0]
    a2, b2, se2, _ = ols([x[0] - t0 for x in P], [x[2] for x in P])
    print(f"{p.split('/')[-1]:24s} n {len(P)} slope {b:5.2f} +- {1.96 * se:4.2f} ms/GB (95%), resid sd {sd:4.1f} ms; "
          f"intercept {a:6.1f}; step drift vs time {b2 * 60:+.2f} ms/min over {(P[-1][0] - t0) / 60:.1f} min")
    bins = {}
    for x in P:
        k = round(x[1] * 2) / 2
        bins.setdefault(k, []).append(x[2])
    print("   binned KV GB -> mean step ms (n): " + "  ".join(f"{k:.1f}:{sum(v) / len(v):.1f}({len(v)})" for k, v in sorted(bins.items())))
P = pts("work_2026-10-23/v4b_v7_commit/vllm_server.log")
print(f"v7 commit short-ctx cluster: n {len(P)}, KV {min(x[1] for x in P):.2f}-{max(x[1] for x in P):.2f} GB, step mean {sum(x[2] for x in P) / len(P):.1f} ms, "
      f"acc {sum(x[3] for x in P) / len(P):.2f}; rental el1 MTP2 model at that KV: {70.8 + 11.91 * sum(x[1] for x in P) / len(P):.1f} ms")
