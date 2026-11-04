"""F8: zero-token cell-wise majority of (NVARC attempt_1, NVARC attempt_2, Qwen answer) when all three share a shape.
Does it ever produce gold where none of the three is gold, and how often does it break a right answer?
Qwen answers: the post-</think> grid of every G2c / MEAS-1 holdout / EXP-T trace that holds one (natural finishes;
forced commit answers are not stored), plus G2's answer_tail when it parses to a full grid."""
import json, collections, sys
sys.path.insert(0, "../../work_2026-10-07/hybrid")
from qwen_phase import parse_grid
K = "../gold_rental/kit/"
sub = json.load(open(K + "nvarc_submission.json"))
sol = json.load(open("../../kaggle/combined/arc-agi_evaluation2_solutions.json"))
feats = {e["key"]: e for e in json.load(open(K + "route_feats_eval2.json"))}
ans = collections.defaultdict(list)
for f in (K + "g2c_traces.jsonl", "../meas1/holdout_traces.jsonl", "../exp_t_kaggle/out/expt/g2c_traces_T.jsonl"):
    for l in open(f):
        r = json.loads(l)
        t = r.get("stage1_text") or ""
        if "</think>" in t:
            g = parse_grid(t.rsplit("</think>", 1)[-1])
            if g:
                ans[r["key"]].append((f.split("/")[-1][:8], r.get("mode"), g))
for l in open("../../work_2026-10-07/qwen38/g2_results/g2.jsonl"):
    r = json.loads(l)
    g = parse_grid(r.get("answer_tail") or "")
    if g:
        ans[r["key"]].append(("g2", r.get("mode"), g))
c = collections.Counter()
for k, lst in ans.items():
    tid, i = k.rsplit("_", 1)
    if k not in feats or int(i) >= len(sol.get(tid, [])) or feats[k]["top_votes"] == 0:
        continue
    gold = sol[tid][int(i)]
    a1, a2 = sub[tid][int(i)]["attempt_1"], sub[tid][int(i)]["attempt_2"]
    for src, mode, qg in lst:
        shp = lambda g: (len(g), len(g[0])) if g else None
        if not (shp(a1) == shp(a2) == shp(qg) == shp(gold)):
            c["shape mismatch"] += 1
            continue
        H, W = shp(gold)
        maj = [[None] * W for _ in range(H)]
        for y in range(H):
            for x in range(W):
                vals = [a1[y][x], a2[y][x], qg[y][x]]
                m = max(set(vals), key=vals.count)
                maj[y][x] = m if vals.count(m) >= 2 else qg[y][x]   # 3-way split: keep Qwen's cell
        new = maj not in (a1, a2, qg)
        any_right = gold in (a1, a2, qg)
        key = ("new grid" if new else "equals an input") + (" | some input right" if any_right else " | none right")
        c[(key, "MAJ RIGHT" if maj == gold else "maj wrong", mode)] += 1
for k in sorted(c, key=str):
    print(k, c[k])
