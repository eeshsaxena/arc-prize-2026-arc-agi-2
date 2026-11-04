"""NVARC (V100 eval2 dumps) correctness by top-vote tier: attempt_1 right, attempt_2-only right, or failed.
Used to decide whether a Qwen FORCED commit (9-12% precise) should replace NVARC's attempt_2."""
import collections, json
R = json.load(open("C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/qwen38/route_feats_eval2.json"))
c = collections.Counter()
for r in R:
    v = r.get("top_votes", 0)
    b = str(v) if v < 4 else "4+"
    c[(b, "a1_ok" if r.get("a1_ok") else ("a2_only" if r.get("a2_only") else "fail"))] += 1
lines = []
for b in ["0", "1", "2", "3", "4+"]:
    n = sum(v for k, v in c.items() if k[0] == b)
    lines.append(f"votes {b:>2}: n {n:3d}  attempt_1 right {c[(b, 'a1_ok')]:2d}  attempt_2-only right {c[(b, 'a2_only')]:2d}"
                 f"  ({100 * c[(b, 'a2_only')] / n:.1f}%)  failed {c[(b, 'fail')]:2d}")
print("\n".join(lines))
open("nvarc_a2_by_votes_output.txt", "w").write("\n".join(lines) + "\n")
