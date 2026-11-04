"""V1 (verify-admission-data): independent re-derivation of the Kaggle 4xL4 decode step model and the prefill cost CPF
from the raw EXP-T vLLM log, to check the qb-admission inputs (qb_engine: step = 62.0 + 2.33 R + 6.12 KV_GB ms,
CPF 0.72 ms/token, ACC 2.5).

Independent choices (not copied from qb1):
  * step time from the SpecDecoding counters, not from gen tok/s: request-steps in a 10 s row = Drafted / 2
    (num_speculative_tokens 2), so step_ms = 10,000 x R / (Drafted / 2). Pairs a loggers row with the metrics row of
    the same timestamp only.
  * clean rows: prompt 0 from 2 rows before to 8 rows after (vLLM V1 credits prompt tokens in the row where a prefill
    COMPLETES, so a row up to ~80 s before a credited spike can be mid-prefill), waiting 0, R unchanged over rows i-2..i+2
    (no admission or completion inside), R >= 9. No filter on gen tok/s (qb1 used gen > 150, a cut on the dependent
    variable); a gen > 150 variant is printed for comparison.
  * moving-block bootstrap (blocks of 12 rows) of the R and KV coefficients (rows are autocorrelated).
  * CPF from whole-run accounting: for every row, the engine time not explained by decode at the fitted step is
    charged to the prompt tokens credited in that row and the preceding depressed rows (critic c4 logic), and,
    separately, a global least-squares fit of 10 s = steps x step + CPF x prompt_tokens over all R >= 9 rows.
"""
import re, random, statistics as st

LOG = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/exp_t_kaggle/out/expt/vllm_server.log"
NB, BLK, G = 908, 1600, 9
LR = re.compile(r"(\d\d):(\d\d):(\d\d) \[loggers.py:\d+\] Engine 000: Avg prompt throughput: ([\d.]+) tokens/s, Avg "
                r"generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache "
                r"usage: ([\d.]+)%")
SR = re.compile(r"(\d\d):(\d\d):(\d\d) \[metrics.py:\d+\] SpecDecoding metrics: Mean acceptance length: ([\d.]+), "
                r"Accepted throughput: [\d.]+ tokens/s, Drafted throughput: [\d.]+ tokens/s, Accepted: (\d+) tokens, "
                r"Drafted: (\d+) tokens")

rows, spec = [], {}
for l in open(LOG, encoding="utf-8", errors="ignore"):
    m = LR.search(l)
    if m:
        h, mi, s = map(int, m.groups()[:3])
        P, Gt, R, W, KV = map(float, m.groups()[3:])
        rows.append(dict(t=h * 3600 + mi * 60 + s, P=P, G=Gt, R=R, W=W, KV=KV))
        continue
    m = SR.search(l)
    if m:
        h, mi, s = map(int, m.groups()[:3])
        spec[h * 3600 + mi * 60 + s] = (float(m.group(4)), int(m.group(5)), int(m.group(6)))
for r in rows:
    sp = spec.get(r["t"])
    r["acc"], r["drafts"] = (sp[0], sp[2] / 2) if sp else (None, None)
    used = r["KV"] / 100 * NB
    tok = max(0.0, (used - G * r["R"]) * BLK - 800 * r["R"])
    r["kvgb"] = tok * 8192 / 1e9
print(f"rows {len(rows)}, with a same-timestamp SpecDecoding row {sum(1 for r in rows if r['acc'] is not None)}")

clean = []
for i in range(2, len(rows) - 8):
    w = rows[i - 2:i + 3]
    r = rows[i]
    if any(x["P"] > 0 for x in rows[i - 2:i + 9]) or r["W"] > 0 or r["R"] < 9 or r["drafts"] in (None, 0):
        continue
    if len({x["R"] for x in w}) != 1:
        continue
    r = dict(r, step=10000.0 * r["R"] / r["drafts"], i=i)
    clean.append(r)
print(f"clean rows (stricter than qb1: R constant over 5 rows): {len(clean)}; acceptance median "
      f"{st.median(r['acc'] for r in clean):.3f}, mean {st.mean(r['acc'] for r in clean):.3f}")
# consistency of the two step estimates
alt = [r["R"] * r["acc"] / r["G"] * 1000 for r in clean]
print(f"step from Drafted vs from gen x acc: median ratio {st.median(a / r['step'] for a, r in zip(alt, clean)):.3f}")


def ols(X, y):
    n = len(X[0])
    A = [[sum(x[i] * x[j] for x in X) for j in range(n)] for i in range(n)]
    v = [sum(x[i] * yy for x, yy in zip(X, y)) for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            f = A[j][i] / A[i][i]
            A[j] = [a - f * b for a, b in zip(A[j], A[i])]
            v[j] -= f * v[i]
    b = [0.0] * n
    for i in reversed(range(n)):
        b[i] = (v[i] - sum(A[i][j] * b[j] for j in range(i + 1, n))) / A[i][i]
    res = [yy - sum(bb * x for bb, x in zip(b, xx)) for xx, yy in zip(X, y)]
    return b, (sum(e * e for e in res) / max(1, len(y) - n)) ** 0.5


X = [[1, r["R"], r["kvgb"]] for r in clean]
y = [r["step"] for r in clean]
b, e = ols(X, y)
print(f"fit: step = {b[0]:.1f} + {b[1]:.2f} R + {b[2]:.2f} KV_GB  (rmse {e:.1f} ms)   [qb1: 62.0 + 2.33 R + 6.12 KV]")
cg = [r for r in clean if r["G"] > 150]
bG, eG = ols([[1, r["R"], r["kvgb"]] for r in cg], [r["step"] for r in cg])
print(f"   same rows with gen > 150 (n {len(cg)}): step = {bG[0]:.1f} + {bG[1]:.2f} R + {bG[2]:.2f} KV_GB (rmse {eG:.1f} ms)")
b2, e2 = ols([[1, r["kvgb"]] for r in clean], y)
print(f"   no-R fit: step = {b2[0]:.1f} + {b2[1]:.2f} KV_GB (rmse {e2:.1f} ms)")
rng = random.Random(7)
L = 12
bs = []
for _ in range(1000):
    idx = []
    while len(idx) < len(clean):
        s0 = rng.randrange(0, len(clean) - L)
        idx += list(range(s0, s0 + L))
    sel = [clean[k] for k in idx[:len(clean)]]
    bb, _ = ols([[1, r["R"], r["kvgb"]] for r in sel], [r["step"] for r in sel])
    bs.append(bb)
for k, nm in ((0, "intercept"), (1, "R"), (2, "KV_GB")):
    v = sorted(x[k] for x in bs)
    print(f"   block-bootstrap 90% CI {nm:9s}: {v[50]:7.2f} .. {v[949]:7.2f}")
# nonlinearity in R: residual by R bucket
print("   residual by R (fit above):")
for R in sorted({int(r["R"]) for r in clean}):
    rs = [r for r in clean if int(r["R"]) == R]
    if len(rs) >= 4:
        res = [r["step"] - (b[0] + b[1] * r["R"] + b[2] * r["kvgb"]) for r in rs]
        print(f"     R {R:2d}  n {len(rs):3d}  mean residual {st.mean(res):+6.1f} ms  median KV {st.median(r['kvgb'] for r in rs):4.1f} GB")
# what C=22 vs C=24 buys per step if NOT KV-bound (same per-request context) and if KV-bound (same total KV)
for ctx in (20e3, 35e3, 46e3):
    out = []
    for R in (24, 22, 20):
        s = b[0] + b[1] * R + b[2] * R * ctx * 8192 / 1e9
        out.append(R / s)
    print(f"   same per-request ctx {ctx / 1e3:.0f}K: decode tok/s ratio C22/C24 {out[1] / out[0]:.3f}, C20/C24 {out[2] / out[0]:.3f}")

# ---------------- CPF: global least squares over all R >= 9 rows with drafts available
# 10 s = n_steps x step(R, KV) + CPF x prompt_tokens_row; n_steps = drafts / R. Prompt tokens are credited only in the
# completion row, so pool rows into 60 s windows to smear the crediting lag.
win = []
for i in range(0, len(rows) - 6, 6):
    w = rows[i:i + 6]
    if any(x["drafts"] is None or x["R"] < 9 for x in w):
        continue
    dec = sum((x["drafts"] / x["R"]) * (b[0] + b[1] * x["R"] + b[2] * x["kvgb"]) / 1000.0 for x in w)
    pt = sum(x["P"] * 10 for x in w)
    win.append((60.0 - dec, pt))
num = sum(a * p for a, p in win)
den = sum(p * p for a, p in win)
tot_unexpl = sum(a for a, p in win)
tot_p = sum(p for a, p in win)
print(f"CPF, 60 s windows (n {len(win)}): LSQ through origin {1000 * num / den:.3f} ms/token; ratio of sums "
      f"{1000 * tot_unexpl / tot_p:.3f} ms/token over {tot_p / 1e6:.2f}M prompt tokens   [qb_engine 0.72]")
big = [(a, p) for a, p in win if p > 50e3]
print(f"   windows with > 50K prompt tokens (re-prefill stalls), n {len(big)}: ratio of sums "
      f"{1000 * sum(a for a, p in big) / sum(p for a, p in big):.3f} ms/token")
# the 06:58-07:17 stall alone
t0 = 6 * 3600 + 58 * 60
t1 = 7 * 3600 + 17 * 60 + 10
sw = [x for x in rows if t0 <= x["t"] < t1]
dec = sum((x["drafts"] / x["R"]) * (b[0] + b[1] * x["R"] + b[2] * x["kvgb"]) / 1000.0 for x in sw if x["drafts"])
pt = sum(x["P"] * 10 for x in sw)
print(f"   06:58-07:17 stall: {len(sw) * 10} s, prompt {pt / 1e6:.2f}M tokens, decode time {dec:.0f} s -> "
      f"CPF {(len(sw) * 10 - dec) / pt * 1000:.3f} ms/token (includes the crediting edge effects)")
