"""F2b: F2 on all 172 eval2 outputs (full solutions file), with every Qwen sample we hold per output
(G2 45K, G2c 61K, MEAS-1 holdout 61K): NVARC attempt distance to gold vs Qwen's outcome."""
import json, collections
K = "../gold_rental/kit/"
sub = json.load(open(K + "nvarc_submission.json"))
sol = json.load(open("../../kaggle/combined/arc-agi_evaluation2_solutions.json"))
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
tab = collections.defaultdict(lambda: [0, 0, 0])  # outputs, qwen samples, qwen right
for k, e in feats.items():
    v = e["top_votes"]
    if e["status"] == "solved" or v == 0:
        continue
    tid, i = k.rsplit("_", 1)
    if int(i) >= len(sol.get(tid, [])):
        continue  # 5 keys from an older eval2 version (more test inputs than this solutions file)
    g = sol[tid][int(i)]
    ds = [d for d in (dist(sub[tid][int(i)]["attempt_1"], g), dist(sub[tid][int(i)]["attempt_2"], g)) if d is not None]
    best = min(ds) if ds else None
    b = "wrong shape" if best is None else "<=2%" if best <= 0.02 else "2-5%" if best <= 0.05 else "5-15%" if best <= 0.15 else ">15%"
    t = tab[("votes 1-2" if v <= 2 else "votes 3+", b)]
    t[0] += 1
    t[1] += len(q[k])
    t[2] += sum(q[k])
print("NVARC-failed outputs with a candidate: closest NVARC attempt to gold -> outputs, Qwen samples, Qwen right")
for k in sorted(tab):
    o, n, r = tab[k]
    print(f"  {k[0]:9s} {k[1]:12s} outputs {o:3d}   qwen {r}/{n}" + (f" ({r / n:.0%})" if n else ""))
