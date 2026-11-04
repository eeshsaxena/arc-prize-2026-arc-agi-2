"""QB1: Kaggle 4xL4 decode step-time fit from the measured vLLM logs (no rental numbers).

Inputs (read-only):
  work_2026-10-27/exp_t_kaggle/out/expt/vllm_server.log  (EXP-T, C24, real caps 61,440, 908 blocks: 1,219,399 tokens)
  work_2026-10-23/v4b_v7_commit/vllm_server.log          (v7 commit, C24, short traces, 917 blocks: 1,231,485 tokens)
Clean decode rows: prompt 0 in the row and its 2 neighbours on each side (vLLM V1 credits prompt tokens only in the
row where a prefill completes, critic c4), waiting 0, running >= 9, gen > 150 tok/s.
step_ms = running x acceptance_length / gen; attention tokens from KV% (blocks used - 9 GDN blocks per running
request) x 1600 - 800 per request (half-full last block); KV_GB = tokens x 8192 B / 1e9 (FP8, 16 attention layers,
1 KV head per GPU at TP4, el1).
Fits: step = a + b * KV_GB, and step = a + c * R + b * KV_GB.
"""
import re, statistics as st

B = "C:/Users/eeshs/Downloads/arc-prize-2026/"
PAT = re.compile(r"(\d\d):(\d\d):(\d\d) \[loggers.py:\d+\] Engine 000: Avg prompt throughput: ([\d.]+) tokens/s, Avg "
                 r"generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache "
                 r"usage: ([\d.]+)%")
SPEC = re.compile(r"(\d\d):(\d\d):(\d\d) \[metrics.py:\d+\] SpecDecoding metrics: Mean acceptance length: ([\d.]+)")


def load(path, nblocks):
    rows, acc = [], []
    for l in open(path, encoding="utf-8", errors="ignore"):
        m = PAT.search(l)
        if m:
            h, mi, s = map(int, m.groups()[:3])
            p, g, r, w, kv = map(float, m.groups()[3:])
            rows.append(dict(t=h * 3600 + mi * 60 + s, P=p, G=g, R=r, W=w, KV=kv))
        m = SPEC.search(l)
        if m:
            h, mi, s = map(int, m.groups()[:3])
            acc.append((h * 3600 + mi * 60 + s, float(m.group(4))))
    out = []
    for i, r in enumerate(rows):
        if i < 2 or i + 2 >= len(rows):
            continue
        if any(rows[j]["P"] > 0 for j in range(i - 2, i + 3)):
            continue
        if r["W"] > 0 or r["R"] < 9 or r["G"] < 150:
            continue
        a = min(acc, key=lambda x: abs(x[0] - r["t"]))[1] if acc else 2.5
        used = r["KV"] / 100 * nblocks
        tok = max(0.0, (used - 9 * r["R"]) * 1600 - 800 * r["R"])
        kvgb = tok * 8192 / 1e9
        out.append(dict(r, acc=a, step=r["R"] * a / r["G"] * 1000, kvgb=kvgb, ctx=tok / r["R"]))
    return rows, out


def ols(X, y):
    # tiny normal-equation solver (2 or 3 columns)
    n = len(X[0])
    A = [[sum(x[i] * x[j] for x in X) for j in range(n)] for i in range(n)]
    v = [sum(x[i] * yy for x, yy in zip(X, y)) for i in range(n)]
    for i in range(n):
        piv = A[i][i]
        for j in range(i + 1, n):
            f = A[j][i] / piv
            A[j] = [a - f * b for a, b in zip(A[j], A[i])]
            v[j] -= f * v[i]
    beta = [0.0] * n
    for i in reversed(range(n)):
        beta[i] = (v[i] - sum(A[i][j] * beta[j] for j in range(i + 1, n))) / A[i][i]
    res = [yy - sum(b * x for b, x in zip(beta, xx)) for xx, yy in zip(X, y)]
    return beta, (sum(r * r for r in res) / max(1, len(y) - n)) ** 0.5


if __name__ == "__main__":
    allpts = []
    for name, p, nb in (("EXP-T", B + "work_2026-10-27/exp_t_kaggle/out/expt/vllm_server.log", 908),
                        ("v7 commit", B + "work_2026-10-23/v4b_v7_commit/vllm_server.log", 917)):
        rows, pts = load(p, nb)
        allpts += [dict(x, src=name) for x in pts]
        print(f"== {name}: {len(rows)} rows, {len(pts)} clean decode rows; acceptance median "
              f"{st.median(x['acc'] for x in pts):.2f}")
        for lo, hi in ((0, 2), (2, 4), (4, 6), (6, 8), (8, 9.5)):
            s = [x for x in pts if lo <= x["kvgb"] < hi]
            for R in sorted({int(x["R"]) for x in s}):
                ss = [x for x in s if x["R"] == R]
                if len(ss) >= 3:
                    print(f"   KV {lo}-{hi} GB  R {R:2d}  n {len(ss):3d}  ctx {st.median(x['ctx'] for x in ss) / 1e3:5.1f}K  "
                          f"gen {st.median(x['G'] for x in ss):5.0f} tok/s  step {st.median(x['step'] for x in ss):6.1f} ms")
    for name, sel in (("EXP-T only", [x for x in allpts if x["src"] == "EXP-T"]), ("both logs", allpts)):
        b2, e2 = ols([[1, x["kvgb"]] for x in sel], [x["step"] for x in sel])
        b3, e3 = ols([[1, x["R"], x["kvgb"]] for x in sel], [x["step"] for x in sel])
        print(f"fit {name:10s} (n {len(sel)}): step = {b2[0]:5.1f} + {b2[1]:5.2f}*KV_GB  (rmse {e2:4.1f} ms);   "
              f"step = {b3[0]:5.1f} + {b3[1]:4.2f}*R + {b3[2]:5.2f}*KV_GB  (rmse {e3:4.1f} ms)")
    sel = [x for x in allpts if x["src"] == "EXP-T"]
    b3, _ = ols([[1, x["R"], x["kvgb"]] for x in sel], [x["step"] for x in sel])
    print("el1/el2 model at kappa 0.782 for comparison: step = 55.4 + 9.31*KV_GB")
    for R, ctx in ((24, 12e3), (24, 30e3), (24, 46e3), (20, 46e3), (16, 40e3)):
        kv = R * ctx * 8192 / 1e9
        s = b3[0] + b3[1] * R + b3[2] * kv
        print(f"   R {R} ctx {ctx / 1e3:.0f}K: Kaggle fit step {s:6.1f} ms -> {R * 2.5 / s * 1e3:5.0f} tok/s;  "
              f"el2 {0.782 * (70.8 + 11.91 * kv):6.1f} ms -> {R * 2.6 / (0.782 * (70.8 + 11.91 * kv)) * 1e3:5.0f} tok/s")
