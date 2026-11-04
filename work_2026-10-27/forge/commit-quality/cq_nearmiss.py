"""commit-quality lens: how far from gold are the WRONG natural answers (the only answers whose grids are saved)?
Near-misses (a few cells) would hint at sampling-level transcription errors that a low-temperature or cell-wise
majority re-answer could fix. Run: python -I cq_nearmiss.py (writes cq_nearmiss_output.txt)"""
import json, os, sys
ROOT = "C:/Users/eeshs/Downloads/arc-prize-2026/"
sys.path.insert(0, ROOT + "work_2026-10-23/research2/trace_mining")
from grid_extract import parse_grid
SO = json.load(open(ROOT + "work_2026-10-27/quant/kit/arc-agi_evaluation2_solutions.json"))
SETS = {"G2c": ROOT + "work_2026-10-27/gold_rental/kit/g2c_traces.jsonl", "HOLD": ROOT + "work_2026-10-27/meas1/holdout_traces.jsonl",
        "EXPT": ROOT + "work_2026-10-27/exp_t_kaggle/out/expt/g2c_traces_T.jsonl"}
out = []
for s, p in SETS.items():
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        if r["mode"] != "natural" or r["correct"]:
            continue
        tid, ti = r["key"].rsplit("_", 1)
        gold = SO[tid][int(ti)]
        t = r["stage1_text"]
        e = t.find("</think>")
        g = parse_grid(t[e:]) if e >= 0 else None
        if g is None:
            out.append(f"{s:4s} {r['key']:12s} unparsed"); continue
        if (len(g), len(g[0])) != (len(gold), len(gold[0])):
            out.append(f"{s:4s} {r['key']:12s} wrong shape {len(g)}x{len(g[0])} vs {len(gold)}x{len(gold[0])}"); continue
        d = sum(a != b for ra, rb in zip(g, gold) for a, b in zip(ra, rb))
        out.append(f"{s:4s} {r['key']:12s} same shape {len(g)}x{len(g[0])}: {d} cells off ({100 * d / (len(g) * len(g[0])):.1f}%)")
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cq_nearmiss_output.txt"), "w").write("\n".join(out) + "\n")
print("\n".join(out))

# For near-misses (<= 7 cells): are the wrong cells transcription slips (thinking wrote the gold row, answer differs)
# or computation/rule errors (thinking wrote the same wrong row)?
from grid_extract import parse_row_line, json_grids
out2 = []
for s, p in SETS.items():
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        if r["mode"] != "natural" or r["correct"]:
            continue
        tid, ti = r["key"].rsplit("_", 1)
        gold = [tuple(x) for x in SO[tid][int(ti)]]
        t = r["stage1_text"]
        e = t.find("</think>")
        g = parse_grid(t[e:]) if e >= 0 else None
        if not g or (len(g), len(g[0])) != (len(gold), len(gold[0])):
            continue
        g = [tuple(x) for x in g]
        d = sum(a != b for ra, rb in zip(g, gold) for a, b in zip(ra, rb))
        if d > 7:
            continue
        rows = set()
        for ln in t[:e].split("\n"):
            pr = parse_row_line(ln)
            if pr:
                rows.add(tuple(pr[2]))
        for gg, _, _ in json_grids(t[:e]):
            rows.update(gg)
        bad = [i for i in range(len(g)) if g[i] != gold[i]]
        info = [f"row{i}: gold-row-in-thinking={gold[i] in rows} answer-row-in-thinking={g[i] in rows}" for i in bad]
        out2.append(f"{s:4s} {r['key']:12s} {d} cells off in {len(bad)} rows | " + "; ".join(info))
print("\n".join(out2))
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cq_nearmiss_output.txt"), "a") as f:
    f.write("\n# near-miss diagnosis\n" + "\n".join(out2) + "\n")
