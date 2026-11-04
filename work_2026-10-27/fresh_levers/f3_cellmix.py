"""F3: is gold a cell-wise mix of NVARC's two attempts (every cell where attempt_1 is wrong has attempt_2 right)?
If so, a cell-wise vote over NVARC's candidate pool could recover it with zero Qwen tokens."""
import json, collections
K = "../gold_rental/kit/"
sub = json.load(open(K + "nvarc_submission.json"))
sol = json.load(open("../../kaggle/combined/arc-agi_evaluation2_solutions.json"))
feats = {e["key"]: e for e in json.load(open(K + "route_feats_eval2.json"))}
out = collections.Counter()
detail = []
for k, e in feats.items():
    if e["status"] == "solved" or e["top_votes"] == 0:
        continue
    tid, i = k.rsplit("_", 1)
    if int(i) >= len(sol.get(tid, [])):
        continue
    g, a1, a2 = sol[tid][int(i)], sub[tid][int(i)]["attempt_1"], sub[tid][int(i)]["attempt_2"]
    same = lambda a: a and len(a) == len(g) and len(a[0]) == len(g[0])
    if not (same(a1) and same(a2)):
        out["shape differs"] += 1
        continue
    cells = [(r, c) for r in range(len(g)) for c in range(len(g[0]))]
    w1 = [p for p in cells if a1[p[0]][p[1]] != g[p[0]][p[1]]]
    w2 = [p for p in cells if a2[p[0]][p[1]] != g[p[0]][p[1]]]
    both = [p for p in w1 if p in set(w2)]
    diff = sum(a1[r][c] != a2[r][c] for r, c in cells)
    tier = "v1-2" if e["top_votes"] <= 2 else "v3+"
    out[(tier, "mixable" if not both else "not mixable")] += 1
    detail.append((tier, k, len(cells), len(w1), len(w2), len(both), diff))
for k in sorted(out, key=str):
    print(k, out[k])
print("tier key cells a1_wrong a2_wrong both_wrong a1!=a2")
for d in sorted(detail):
    if d[5] == 0 or d[3] <= 0.05 * d[2]:
        print(*d)
