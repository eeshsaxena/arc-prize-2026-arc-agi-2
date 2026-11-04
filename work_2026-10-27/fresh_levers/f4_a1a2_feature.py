"""F4: a deployable near-miss signature for the 1-2-vote tier: how much NVARC's two attempts differ (share of cells,
same shape). Qwen outcome per bucket over every sample we hold (G2 45K, G2c 61K, MEAS-1 holdout 61K), plus the
output size (r1's cand-big-last key) so the signal can be checked for being more than 'big grid'."""
import json, collections, sys
sys.path.insert(0, "../../work_2026-10-07/hybrid")
from qwen_phase import expected_shape
K = "../gold_rental/kit/"
sub = json.load(open(K + "nvarc_submission.json"))
ch = json.load(open("../../kaggle/combined/arc-agi_evaluation2_challenges.json"))
feats = {e["key"]: e for e in json.load(open(K + "route_feats_eval2.json"))}
q = collections.defaultdict(list)
toks = collections.defaultdict(list)
for f in ("../../work_2026-10-07/qwen38/g2_results/g2.jsonl", K + "g2c_traces.jsonl", "../meas1/holdout_traces.jsonl"):
    for l in open(f):
        r = json.loads(l)
        q[r["key"]].append(bool(r.get("correct")))
        toks[r["key"]].append((r.get("stage1_tokens") or 0) + (r.get("stage2_tokens") or 0))
def diff(a, b):
    if not a or not b or len(a) != len(b) or len(a[0]) != len(b[0]):
        return None
    return sum(x != y for ra, rb in zip(a, b) for x, y in zip(ra, rb)) / (len(a) * len(a[0]))
tab = collections.defaultdict(lambda: [0, 0, 0, 0, 0])
rows = []
for k, e in feats.items():
    v = e["top_votes"]
    if not 1 <= v <= 2:
        continue
    tid, i = k.rsplit("_", 1)
    a1, a2 = sub[tid][int(i)]["attempt_1"], sub[tid][int(i)]["attempt_2"]
    d = diff(a1, a2)
    try:
        exp, _ = expected_shape(ch[tid], int(i))
        big = exp is not None and exp[0] * exp[1] >= 600
    except Exception:
        big = False
    b = "a1==a2/none" if (d == 0 or a2 is None) else "shape differs" if d is None else "<=2%" if d <= 0.02 else "2-10%" if d <= 0.10 else ">10%"
    for key in ((b, "all"), (b, "big" if big else "small")):
        t = tab[key]
        t[0] += 1
        t[1] += len(q[k])
        t[2] += sum(q[k])
        t[3] += sum(toks[k])
        t[4] += e["status"] == "solved"
    rows.append((k, v, b, big, d, len(q[k]), sum(q[k])))
print("1-2-vote tier (incl. NVARC-solved): bucket of a1-vs-a2 cell difference -> outputs, NVARC solved, Qwen right/samples, Qwen tokens per sample")
for key in sorted(tab):
    o, n, r, tk, s = tab[key]
    print(f"  {key[0]:14s} {key[1]:6s} outputs {o:3d}  nvarc-solved {s}  qwen {r:2d}/{n:2d}" + (f" ({r / n:.0%}, {tk / n / 1000:.1f}K tok)" if n else ""))
