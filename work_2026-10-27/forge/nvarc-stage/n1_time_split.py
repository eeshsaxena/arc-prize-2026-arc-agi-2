"""nvarc-stage lens, step 1: per-task NVARC time split on Kaggle 4xL4 (stock v38 perfpatch NVARC = our pass A config).
Source: rendered Kaggle log argszeroreg/arc-agi2-ruler-dev120 (eval2, 120 tasks, full cost, file order).
Per task: TTT train_runtime (trainer.train loop), total 'finished in' time (from queue.get), #decode batches,
#scoring calls (unique candidate grids scored with 8 augmented teacher-forced passes), timeouts.
"""
import re, json, statistics as st, collections, sys
sys.stdout.reconfigure(encoding="utf-8")
LOG = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/notebooks_new/raw/rendered_argszeroreg_arc-agi2-ruler-dev120.txt"
CH = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/quant/kit/arc-agi_evaluation2_challenges.json"
ch = json.load(open(CH))
lines = open(LOG, encoding="utf-8", errors="replace").read().splitlines()
rx = re.compile(r"^\[Rank (\d)\] (.*)$")
cur = {}
tasks = {}
for ln in lines:
    m = rx.match(ln.strip())
    if not m:
        continue
    r, msg = int(m.group(1)), m.group(2)
    if msg.startswith("training stats for puzzle"):
        k = msg.split()[4].rstrip(":")
        tr = float(re.search(r"'train_runtime': ([0-9.]+)", msg).group(1))
        flos = float(re.search(r"'total_flos': ([0-9.e+]+)", msg).group(1))
        cur[r] = k
        tasks[k] = dict(rank=r, train=tr, flos=flos, dec=0, score=0, total=None, timeout=False, mem_inf=None)
    elif msg.startswith("decoding"):
        tasks[cur[r]]["dec"] += 1
    elif msg.startswith("scoring"):
        tasks[cur[r]]["score"] += 1
    elif msg.startswith("timeout after"):
        tasks[cur[r]]["timeout"] = True
        tasks[cur[r]]["total"] = float(re.search(r"after ([0-9.]+)s", msg).group(1))
    elif msg.startswith("finished"):
        k = msg.split()[1]
        tasks[k]["total"] = float(re.search(r"in ([0-9.]+)s", msg).group(1))
    elif msg.startswith("allocated") and "inference" in msg:
        tasks[cur[r]]["mem_inf"] = int(msg.split()[1].rstrip("MB"))

done = {k: v for k, v in tasks.items() if v["total"] is not None}
print("tasks with training stats", len(tasks), "with total", len(done), "timeouts", sum(v["timeout"] for v in done.values()))
T = sum(v["total"] for v in done.values()); TR = sum(v["train"] for v in done.values())
print(f"sum task-seconds {T:.0f} (= {T/4/60:.0f} wall-min on 4 GPUs); TTT train_runtime {TR:.0f} = {TR/T:.1%}; rest (setup+decode+scoring) {T-TR:.0f} = {(T-TR)/T:.1%}")
nout = {k: len(ch[k]["test"]) for k in done}
print("decode batches", sum(v["dec"] for v in done.values()), "expected 4/output =", 4 * sum(nout.values()))
print("scoring calls", sum(v["score"] for v in done.values()))
# per-task rest time vs counts: regress rest = a*dec + b*score + c
import numpy as np
X = np.array([[v["dec"], v["score"], 1.0] for k, v in done.items() if not v["timeout"]])
y = np.array([v["total"] - v["train"] for k, v in done.items() if not v["timeout"]])
coef, *_ = np.linalg.lstsq(X, y, rcond=None)
print(f"fit (non-timeout, n={len(y)}): rest = {coef[0]:.1f} s/decode-batch + {coef[1]:.1f} s/scoring + {coef[2]:.1f} s/task")
pred = X @ coef
print("  R^2", 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
# time spent in scoring vs decode
sc = coef[1] * sum(v["score"] for v in done.values() if not v["timeout"])
dc = coef[0] * sum(v["dec"] for v in done.values() if not v["timeout"])
print(f"  implied: decode {dc:.0f} s, scoring {sc:.0f} s, per-task fixed {coef[2]*len(y):.0f} s of rest {y.sum():.0f}")
# timeouts
print("\ntimeout tasks:")
for k, v in done.items():
    if v["timeout"]:
        print(f"  {k} n_out {nout[k]} train {v['train']:.0f} total {v['total']:.0f} dec {v['dec']} score {v['score']}")
# distribution
tot = sorted(v["total"] for v in done.values())
print("\ntask total sec: median %.0f p90 %.0f max %.0f" % (st.median(tot), tot[int(.9 * len(tot))], tot[-1]))
trn = sorted(v["train"] for v in done.values())
print("train sec: median %.0f p90 %.0f max %.0f" % (st.median(trn), trn[int(.9 * len(trn))], trn[-1]))
# per output decode time = rest/n_out
json.dump(done, open("C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/nvarc-stage/n1_task_times.json", "w"), indent=1)
# Shares by bucket of total
print("\nshare of time in tasks taking > 1000 s:", sum(v['total'] for v in done.values() if v['total'] > 1000) / T)
print("rest/out per task: median", st.median((v['total'] - v['train']) / nout[k] for k, v in done.items()))
# rank wall times
rw = collections.defaultdict(float)
for v in done.values():
    rw[v["rank"]] += v["total"]
print("rank busy minutes", {r: round(s / 60) for r, s in sorted(rw.items())})
