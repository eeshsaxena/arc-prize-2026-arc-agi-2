"""nvarc-stage lens, step 3: what-if scenarios for NVARC-stage time levers on the eval2 Kaggle full-cost run
(argszeroreg/arc-agi2-ruler-dev120: stock NVARC = our pass A config, 4xL4, 120 tasks; per-task times from n1, scoring
model from n2; Kaggle labels = the log's own score_kgmon solved set (48 outputs) and ALL_CORRECT lines (in-pool)).

eval2 = one public half. Reach model (as model_v4h / bm4): NVARC processes tasks in OUR cheap-first order (ew proxy),
4 workers ~ load-balanced, so a task is reached iff its cumulative task-seconds <= f * total, f = (T_switch - 5) / 640
(T420 -> f 0.648).  A lever changes per-task seconds; we report (a) NVARC solved task-weight reached at T420, (b) the
T_switch that keeps the baseline's T420 coverage (= minutes handed to Qwen), both vs baseline."""
import json, re, html, sys, importlib.util
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
B = "C:/Users/eeshs/Downloads/arc-prize-2026/"
F = B + "work_2026-10-27/forge/nvarc-stage/"
ch = json.load(open(B + "work_2026-10-27/quant/kit/arc-agi_evaluation2_challenges.json"))
T = json.load(open(F + "n1_task_times.json"))
SM = json.load(open(F + "n2_scoring_model.json"))
s = html.unescape(open(B + "work_2026-10-23/research2/notebooks_new/raw/rendered_argszeroreg_arc-agi2-ruler-dev120.txt",
                       encoding="utf-8", errors="replace").read())
sets = [eval(x) for x in re.findall(r"\{'[0-9a-f]{8}_[0-9][^}]*\}", s)]
solved_kg = sets[1]  # printed in order probmul, kgmon
inpool = set(m.split(".")[0] for m in re.findall(r"ALL_CORRECT:[^\[]*\[([^\]]+)\]", s))
corr_views = {}
for m in re.findall(r"ALL_CORRECT:[^\[]*\[([^\]]+)\]", s):
    bk = m.split(".")[0]
    corr_views.setdefault(bk, set()).add(m.rsplit(".out", 1)[0])


def ntok(g):
    return len(g) * (len(g[0]) + 1) if len(g) else 0


def ew(task):
    tt = sum(ntok(p['input']) + ntok(p['output']) for p in task['train'])
    r = sorted(ntok(p['output']) / max(1, ntok(p['input'])) for p in task['train'])
    te = sum(ntok(t['input']) * (1 + r[len(r) // 2]) for t in task['test'])
    return tt * 16 + te * 8 * len(task['test'])


def ctx(task, i):  # decode prompt tokens after cut_to_len (max 8192 - 932)
    t = sum(ntok(p["input"]) + ntok(p["output"]) + 8 for p in task["train"]) + ntok(task["test"][i]["input"]) + 4
    return min(t, 7260)


order = sorted(ch, key=lambda k: ew(ch[k]))
rows = []
for t in order:
    v = T[t]
    n = len(ch[t]["test"])
    q = np.mean([ctx(ch[t], i) for i in range(n)])
    a = max(ntok(p["output"]) for p in ch[t]["train"])
    sc = (SM["coef"][0] * 8 * (q + a) + SM["coef"][1]) * v["score"]
    dfs = max(0.0, v["total"] - v["train"] - sc - 7)
    sw = sum(1.0 / n for i in range(n) if f"{t}_{i}" in solved_kg)
    pw = sum(1.0 / n for i in range(n) if f"{t}_{i}" in inpool)
    rows.append(dict(t=t, n=n, total=v["total"], train=v["train"], sc=sc, dfs=dfs, ctx=q, timeout=v["timeout"], sw=sw, pw=pw))
TOT = sum(r["total"] for r in rows)
print(f"eval2 Kaggle full-cost: {TOT:.0f} task-s; TTT {sum(r['train'] for r in rows) / TOT:.1%}  scoring {sum(r['sc'] for r in rows) / TOT:.1%}  "
      f"DFS {sum(r['dfs'] for r in rows) / TOT:.1%}  fixed {7 * len(rows) / TOT:.1%}")
print(f"kgmon solved outputs {len(solved_kg)} (task-wt {sum(r['sw'] for r in rows):.2f}); in-pool outputs {len(inpool)} (task-wt {sum(r['pw'] for r in rows):.2f})")


def reach(times, f):
    c = 0.0; out = []
    tot0 = TOT
    for r, x in zip(rows, times):
        c += x
        out.append(c <= f * tot0 + 1e-9)
    return out


def f_of(S):
    return (S - 5) / 640


base_t = [r["total"] for r in rows]
f420 = f_of(420)
R0 = reach(base_t, f420)
sw0 = sum(r["sw"] for r, ok in zip(rows, R0) if ok)
n0 = sum(R0)
cum0 = sum(x for x, ok in zip(base_t, R0) if ok)
print(f"\nbaseline T420 (f {f420:.3f}): reached {n0}/120 tasks, solved task-wt {sw0:.2f} of {sum(r['sw'] for r in rows):.2f}; "
      f"in reached set: TTT {sum(r['train'] for r, ok in zip(rows, R0) if ok) / cum0:.1%}, DFS {sum(r['dfs'] for r, ok in zip(rows, R0) if ok) / cum0:.1%}, "
      f"scoring {sum(r['sc'] for r, ok in zip(rows, R0) if ok) / cum0:.1%}")
sh = [r for r, ok in zip(rows, R0) if ok and r["ctx"] <= 3600]
print(f"  reached tasks with mean decode ctx <= 3600: {len(sh)}; their DFS = {sum(r['dfs'] for r in sh) / cum0:.1%} of reached time")
for S in (330, 360, 390, 450, 480, 540, 600, 715):
    R = reach(base_t, f_of(S))
    print(f"  T{S}: reached {sum(R)} tasks, solved tw {sum(r['sw'] for r, ok in zip(rows, R) if ok):.2f}")


def scen(name, times, risk=None):
    R = reach(times, f420)
    sw = sum(r["sw"] for r, ok in zip(rows, R) if ok)
    # time needed to cover the baseline's reached set
    need = sum(x for x, ok in zip(times, R0) if ok)
    S_eq = 5 + 640 * need / TOT
    lost = sum(r["sw"] for r, ok in zip(rows, R) if ok and risk and risk(r))
    print(f"{name:58s} T420: reached {sum(R):3d} (+{sum(R) - n0:2d}) solved tw {sw:5.2f} ({sw - sw0:+.2f}; at-risk {lost:.2f}) | "
          f"same coverage at T_switch {S_eq:5.1f} (frees {420 - S_eq:4.1f} min)")


print("\n=== scenarios (per-task seconds changed; labels unchanged unless 'at-risk') ===")
for r8 in (0.55, 0.65, 0.8):
    scen(f"8-row DFS for ctx<=3600, DFS x{r8}", [r["total"] - r["dfs"] * (1 - r8) if r["ctx"] <= 3600 else r["total"] for r in rows])
for rm in (0.65, 0.75, 0.85):
    scen(f"merged-LoRA decode: all DFS x{rm}, scoring x0.87",
         [r["total"] - r["dfs"] * (1 - rm) - r["sc"] * 0.13 for r in rows])
scen("both: 8-row(x0.65 ctx<=3600) then merge x0.8",
     [r["train"] + r["sc"] * 0.87 + 7 + r["dfs"] * (0.65 if r["ctx"] <= 3600 else 1.0) * 0.8 for r in rows])
for cap in (1000, 900, 800, 700):
    scen(f"task cap {cap} s (overrun +60 s)", [min(r["total"], cap + 60) for r in rows], risk=lambda r, c=cap: r["total"] > c + 60)
scen("scoring 50% cheaper (prefix-shared aug scoring)", [r["total"] - 0.5 * r["sc"] for r in rows])
json.dump(rows, open(F + "n3_rows.json", "w"), indent=0)
# table of reached tasks near the cut + expensive solved ones
print("\nreached-set solved tasks sorted by seconds (top 12):")
for r in sorted([r for r, ok in zip(rows, R0) if ok and r["sw"] > 0], key=lambda r: -r["total"])[:12]:
    print(f"  {r['t']} total {r['total']:5.0f} train {r['train']:4.0f} dfs {r['dfs']:5.0f} sc {r['sc']:4.0f} ctx {r['ctx']:5.0f} solved tw {r['sw']:.2f} timeout {r['timeout']}")
print("unreached (T420) tasks with Kaggle solves:")
for r, ok in zip(rows, R0):
    if not ok and r["sw"] > 0:
        print(f"  {r['t']} total {r['total']:5.0f} ctx {r['ctx']:5.0f} solved tw {r['sw']:.2f} timeout {r['timeout']}")
