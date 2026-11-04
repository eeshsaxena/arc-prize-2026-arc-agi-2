"""nvarc-stage lens, step 2: timestamped NVARC phase times from our own Kaggle commit logs (v4..v7 of
eeshsaxena/arc-agi2-hybrid-v4b; commit mode runs NVARC pass A on 4 eval tasks: 0934a4d8 36a08778 981571dc aa4ec2a5).
Per [Rank r] line stream: DFS time of each decode batch (decoding -> first following line of that rank),
time of each augmented-scoring call (scoring -> next line of that rank), TTT time (train_runtime), setup time.
Then a per-call scoring cost model vs tokens, applied to the 120-task eval2 full-cost log (n1_task_times.json)."""
import json, re, sys, collections, glob, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
B = "C:/Users/eeshs/Downloads/arc-prize-2026/"
CH = json.load(open(B + "work_2026-10-27/quant/kit/arc-agi_evaluation2_challenges.json"))
rx = re.compile(r"\[Rank (\d)\] (.*)")


def ntok(g):  # NVARC formatter: 1 token per cell + 1 newline per row (last newline stripped) ~ rows*(cols+1)
    return len(g) * (len(g[0]) + 1) if len(g) else 0


def prompt_tokens(task, ti):
    # fmt_train: per pair "<|im_start|>user\n" grid "<|im_end|><|im_start|>assistant\n" grid "<|im_end|>" ~ +8 special/role tokens
    t = sum(ntok(p["input"]) + ntok(p["output"]) + 8 for p in task["train"])
    return t + ntok(task["test"][ti]["input"]) + 4


rows = []
per_task = {}
for ver in ("v4", "v5", "v6", "v7"):
    fp = B + f"work_2026-10-23/v4b_{ver}_commit/arc-agi2-hybrid-v4b.log"
    if not os.path.exists(fp):
        continue
    L = json.load(open(fp))
    ev = collections.defaultdict(list)
    for e in L:
        for ln in e.get("data", "").splitlines():
            m = rx.search(ln)
            if m:
                ev[int(m.group(1))].append((e["time"], m.group(2)))
    for r, seq in ev.items():
        key = None
        for j, (t, msg) in enumerate(seq):
            if msg.startswith("training stats for puzzle"):
                key = msg.split()[4].rstrip(":")
                tr = float(re.search(r"'train_runtime': ([0-9.]+)", msg).group(1))
                per_task.setdefault((ver, key), dict(train=tr, t_train_end=t, dfs=[], score=[]))
            nxt = seq[j + 1][0] if j + 1 < len(seq) else None
            if key is None or nxt is None:
                continue
            if msg.startswith("decoding"):
                per_task[(ver, key)]["dfs"].append(nxt - t)
            elif msg.startswith("scoring"):
                bk = msg.split()[1].split(".")[0]
                tid, ti = bk.split("_")
                per_task[(ver, key)]["score"].append((nxt - t, bk))
            elif msg.startswith("finished"):
                per_task[(ver, key)]["total"] = float(re.search(r"in ([0-9.]+)s", msg).group(1))

print("version task       train   dfs(n, sum)    scoring(n, sum, per-call)  total   setup+other")
X, Y = [], []
for (ver, key), d in sorted(per_task.items()):
    sd = sum(x for x, _ in d["score"]); dd = sum(d["dfs"])
    tot = d.get("total", float("nan"))
    print(f"{ver} {key}  {d['train']:6.0f}  {len(d['dfs']):2d} {dd:6.0f}   {len(d['score']):3d} {sd:6.0f} {sd / max(1, len(d['score'])):5.1f}   {tot:6.0f}  {tot - d['train'] - sd - dd:6.0f}")
    for s, bk in d["score"]:
        tid, ti = bk.split("_")
        task = CH[tid]
        q = prompt_tokens(task, int(ti))
        a = max(ntok(p["output"]) for p in task["train"])  # rough answer size
        X.append(8 * (q + a)); Y.append(s)
X = np.array(X, float); Y = np.array(Y)
# robust: per-call time vs 8*(q+a) tokens, through-origin + intercept
A = np.vstack([X, np.ones_like(X)]).T
coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
print(f"\nscoring call model (n={len(Y)}): sec = {coef[0] * 1e3:.3f} ms per 1k scored tokens * tokens + {coef[1]:.2f}  "
      f"(=> {1 / coef[0] / 1e3:.1f}k tok/s)")
# Apply to the 120-task eval2 full-cost log
T = json.load(open(B + "work_2026-10-27/forge/nvarc-stage/n1_task_times.json"))
tot = sum(v["total"] for v in T.values()); trn = sum(v["train"] for v in T.values())
sc = 0.0; sc_by = {}
for tid, v in T.items():
    task = CH[tid]
    n_out = len(task["test"])
    q = np.mean([min(prompt_tokens(task, i), 8192 - 932) for i in range(n_out)])
    a = max(ntok(p["output"]) for p in task["train"])
    per = coef[0] * 8 * (q + a) + coef[1]
    sc_by[tid] = per * v["score"]
    sc += sc_by[tid]
print(f"\neval2 full-cost log: total {tot:.0f} task-s, TTT {trn:.0f} ({trn / tot:.1%}), est. scoring {sc:.0f} ({sc / tot:.1%}), "
      f"DFS+setup {tot - trn - sc:.0f} ({(tot - trn - sc) / tot:.1%})")
json.dump(dict(coef=list(coef), sc_by=sc_by), open(B + "work_2026-10-27/forge/nvarc-stage/n2_scoring_model.json", "w"), indent=1)
