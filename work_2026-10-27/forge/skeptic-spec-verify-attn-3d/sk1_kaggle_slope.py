"""Skeptic SK1: independent Kaggle-L4 refit of the MTP2 decode step vs KV, from pure-decode 10 s log intervals
(prompt 0 tok/s, Running 24, Waiting 0) in EXP-F v2 server logs (3 servers) and the v7 commit log.
step_ms = 24 * mean_acceptance_length / gen_tok_s * 1000;  ctx from KV usage (N=917.5 blocks, G=9 GDN blocks/seq)."""
import re, sys
B = "C:/Users/eeshs/Downloads/arc-prize-2026/"
logs = ["work_2026-10-27/exp_f_kaggle/out2/expf/server_A_untuned.log", "work_2026-10-27/exp_f_kaggle/out2/expf/server_A3_tuned.log",
        "work_2026-10-27/exp_f_kaggle/out2/expf/server_A_untuned_2.log", "work_2026-10-23/v4b_v7_commit/vllm_server.log"]
RE_T = re.compile(r"Avg prompt throughput: ([0-9.]+) tokens/s, Avg generation throughput: ([0-9.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([0-9.]+)%")
RE_S = re.compile(r"Mean acceptance length: ([0-9.]+)")
N, G = 917.5, 9
allpts = []
for p in logs:
    pts = []; last = None
    lines = open(B + p, errors="ignore").read().splitlines()
    for i, l in enumerate(lines):
        m = RE_T.search(l)
        if not m: continue
        pr, gen, run, wait, kv = float(m[1]), float(m[2]), int(m[3]), int(m[4]), float(m[5]) / 100
        acc = None
        for l2 in lines[i + 1:i + 4]:
            s = RE_S.search(l2)
            if s: acc = float(s[1]); break
        prev_ok = last is not None and last[0] == 0 and last[2] == 24
        if pr == 0 and run == 24 and wait == 0 and acc and gen > 50 and prev_ok:
            ctx = (kv * N - run * G) * 1600 / run
            kvgb = run * ctx * 8192 / 1e9
            step = run * acc / gen * 1000
            pts.append((kvgb, step, acc, gen, kv))
        last = (pr, gen, run)
    allpts += [(p,) + x for x in pts]
    if pts:
        xs = [x[0] for x in pts]; ys = [x[1] for x in pts]
        n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs); sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        b = sxy / sxx if sxx > 0 else float("nan"); a = my - b * mx
        print(f"{p.split('/')[-1]:26s} n={n:3d} KV/GPU {min(xs):4.2f}-{max(xs):4.2f} GB  step mean {my:6.1f} ms  acc {sum(x[2] for x in pts)/n:.2f}  "
              f"OLS step = {a:6.1f} + {b:5.2f} ms/GB   el1-model at mean KV {70.8 + 11.91 * mx:6.1f} ms")
xs = [x[1] for x in allpts]; ys = [x[2] for x in allpts]
n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
sxx = sum((x - mx) ** 2 for x in xs); sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
b = sxy / sxx; a = my - b * mx
print(f"POOLED n={n} OLS step = {a:.1f} + {b:.2f} ms/GB (KV range {min(xs):.2f}-{max(xs):.2f} GB) ; el1 rental fit 70.8 + 11.91")
# what the el1 model predicts vs observed at the pooled mean, and what the 'fix' slope would give
print(f"pooled mean KV {mx:.2f} GB: observed {my:.1f} ms; el1 today {70.8 + 11.91 * mx:.1f}; el1 fix {70.8 + 7.94 * mx:.1f} -> decode gain {(70.8 + 11.91 * mx) / (70.8 + 7.94 * mx) - 1:+.1%}")
# share of step in the KV term if intercept anchored at el1's 70.8 ms (Kaggle observed step)
print(f"if intercept = 70.8 ms, the Kaggle KV term at {mx:.2f} GB = {my - 70.8:.1f} ms = {(my - 70.8) / mx:.2f} ms/GB")
