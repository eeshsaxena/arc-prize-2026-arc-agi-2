"""F7: deployable NVARC features in the 1-2-vote tier (n_grids, kg_top, kg_margin, expected cells) vs Qwen outcome
and vs the hidden near-miss property (NVARC attempt within 5% of gold). Every Qwen sample we hold per output."""
import json, collections, sys
sys.path.insert(0, "../../work_2026-10-07/hybrid")
from qwen_phase import expected_shape
K = "../gold_rental/kit/"
sub = json.load(open(K + "nvarc_submission.json"))
sol = json.load(open("../../kaggle/combined/arc-agi_evaluation2_solutions.json"))
ch = json.load(open("../../kaggle/combined/arc-agi_evaluation2_challenges.json"))
feats = {e["key"]: e for e in json.load(open(K + "route_feats_eval2.json"))}
q = collections.defaultdict(list)
for f in ("../../work_2026-10-07/qwen38/g2_results/g2.jsonl", K + "g2c_traces.jsonl", "../meas1/holdout_traces.jsonl"):
    for l in open(f):
        r = json.loads(l)
        q[r["key"]].append(bool(r.get("correct")))
def dist(a, g):
    if not a or len(a) != len(g) or len(a[0]) != len(g[0]):
        return None
    return sum(x != y for ra, rg in zip(a, g) for x, y in zip(ra, rg)) / (len(g) * len(g[0]))
rows = []
for k, e in feats.items():
    if not 1 <= e["top_votes"] <= 2 or e["status"] == "solved" or not q[k]:
        continue
    tid, i = k.rsplit("_", 1)
    if int(i) >= len(sol.get(tid, [])):
        continue
    g = sol[tid][int(i)]
    ds = [d for d in (dist(sub[tid][int(i)]["attempt_1"], g), dist(sub[tid][int(i)]["attempt_2"], g)) if d is not None]
    near = bool(ds) and min(ds) <= 0.05
    exp, _ = expected_shape(ch[tid], int(i))
    cells = exp[0] * exp[1] if exp else 0
    rows.append(dict(k=k, near=near, ng=e["n_grids"], kt=e["kg_top"], km=e["kg_margin"], cells=cells,
                     n=len(q[k]), r=sum(q[k])))
def split(name, f):
    a = [x for x in rows if f(x)]
    b = [x for x in rows if not f(x)]
    rate = lambda s: f"{sum(x['r'] for x in s)}/{sum(x['n'] for x in s)}"
    nm = lambda s: f"{sum(x['near'] for x in s)}/{len(s)}"
    print(f"  {name:22s} yes: qwen {rate(a):7s} near-miss {nm(a):6s} | no: qwen {rate(b):7s} near-miss {nm(b)}")
print(f"1-2-vote NVARC-failed outputs with Qwen samples: {len(rows)}; near-miss {sum(x['near'] for x in rows)}")
med = lambda key: sorted(x[key] for x in rows)[len(rows) // 2]
split("near-miss (hidden)", lambda x: x["near"])
split("cells >= 600", lambda x: x["cells"] >= 600)
split("cells >= 300", lambda x: x["cells"] >= 300)
split(f"n_grids <= {med('ng')}", lambda x: x["ng"] <= med("ng"))
split(f"kg_top >= {med('kt'):.2f}", lambda x: x["kt"] >= med("kt"))
split(f"kg_margin >= {med('km'):.2f}", lambda x: x["km"] >= med("km"))
