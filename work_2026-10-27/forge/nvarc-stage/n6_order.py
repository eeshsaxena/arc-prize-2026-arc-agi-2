"""nvarc-stage lens, step 6: is the cheap-first ORDER leaving NVARC solves on the table at T420?
Upper bounds on the eval2 Kaggle full-cost run (labels = the log's kgmon solved set):
  proxy  = our cheap-first ew() order (v3..v7),
  oracle-time = sorted by the TRUE Kaggle seconds (best any cost model could do),
  oracle-value = sorted by solved-weight per second (not achievable; ceiling),
  feature models = a few pre-run predictors of seconds (DFS-aware) fitted by leave-one-out on the 120 tasks."""
import json, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
B = "C:/Users/eeshs/Downloads/arc-prize-2026/"
F = B + "work_2026-10-27/forge/nvarc-stage/"
ch = json.load(open(B + "work_2026-10-27/quant/kit/arc-agi_evaluation2_challenges.json"))
rows = json.load(open(F + "n3_rows.json"))
TOT = sum(r["total"] for r in rows)
f420 = (420 - 5) / 640


def solved_at(order_rows, f=f420):
    c = sw = 0.0; n = 0
    for r in order_rows:
        c += r["total"]
        if c > f * TOT:
            break
        sw += r["sw"]; n += 1
    return sw, n


def ntok(g):
    return len(g) * (len(g[0]) + 1) if len(g) else 0


def feats(t):
    task = ch[t]
    tr = sum(ntok(p["input"]) + ntok(p["output"]) for p in task["train"])
    rr = sorted(ntok(p["output"]) / max(1, ntok(p["input"])) for p in task["train"])
    ratio = rr[len(rr) // 2]
    outs = [ntok(x["input"]) * ratio for x in task["test"]]
    ctxs = [min(7260, tr + 8 * len(task["train"]) + ntok(x["input"])) for x in task["test"]]
    return dict(tr=tr, out=sum(outs), ctx=np.mean(ctxs), n=len(task["test"]), npairs=len(task["train"]))


print(f"T420 f={f420:.3f}; total solved tw {sum(r['sw'] for r in rows):.2f}")
print("proxy (cheap-first ew, as shipped):  solved tw %.2f, tasks %d" % solved_at(rows))
print("oracle-time (true seconds ascending): solved tw %.2f, tasks %d" % solved_at(sorted(rows, key=lambda r: r["total"])))
print("oracle-value (solved tw / s, ceiling): solved tw %.2f, tasks %d" % solved_at(sorted(rows, key=lambda r: -r["sw"] / r["total"])))
# DFS-aware cost model: seconds ~ a*tr*16 (TTT tokens) + b*out*16*n (DFS steps ~ output tokens x 16 views) + c*n ; LOO
X = np.array([[feats(r["t"])["tr"] * 16, feats(r["t"])["out"] * 16, feats(r["t"])["n"], 1.0] for r in rows])
y = np.array([r["total"] for r in rows])
pred = np.zeros(len(y))
for i in range(len(y)):
    m = np.ones(len(y), bool); m[i] = False
    c, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
    pred[i] = X[i] @ c
from scipy.stats import spearmanr
ew_rank = np.arange(len(rows))
print("spearman(proxy order, true s) = %.3f; spearman(LOO linear model, true s) = %.3f" %
      (spearmanr(ew_rank, y).correlation, spearmanr(pred, y).correlation))
print("LOO linear cost model order:          solved tw %.2f, tasks %d" % solved_at([rows[i] for i in np.argsort(pred)]))
# per-quintile solve rate along the proxy order (does NVARC solve rate fall with cost?)
q = np.array_split(np.arange(len(rows)), 5)
for j, idx in enumerate(q):
    print(f"  proxy quintile {j}: tasks {len(idx)} solved tw {sum(rows[i]['sw'] for i in idx):.2f}  sum s {sum(rows[i]['total'] for i in idx):.0f}")
