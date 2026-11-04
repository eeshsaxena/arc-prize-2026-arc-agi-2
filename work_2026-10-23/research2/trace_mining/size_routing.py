#!/usr/bin/env python3
"""Solves per token by (deployable) expected output size, on G2 (98 NVARC-failed eval2 outputs, 45K cap) and
G2c (48 outputs, 60K cap). Expected size uses only the train pairs + test input (no gold)."""
import json, collections, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ROOT = "C:/Users/eeshs/Downloads/arc-prize-2026/"
CH = json.load(open(ROOT + "kaggle/combined/arc-agi_evaluation2_challenges.json"))
SO = json.load(open(ROOT + "kaggle/combined/arc-agi_evaluation2_solutions.json"))
VOTES = {r["key"]: r.get("top_votes", 0) for r in json.load(open(ROOT + "work_2026-10-07/qwen38/route_feats_eval2.json"))}
shape = lambda g: (len(g), len(g[0]))
OUT = []
def P(*a):
    s = " ".join(map(str, a)); OUT.append(s); print(s)

def exp_cells(tid, ti):
    t = CH[tid]; tr = t["train"]; tin = t["test"][ti]["input"]
    if all(shape(p["input"]) == shape(p["output"]) for p in tr):
        return shape(tin)[0] * shape(tin)[1], "same"
    outs = {shape(p["output"]) for p in tr}
    if len(outs) == 1:
        h, w = outs.pop(); return h * w, "const"
    rh = {shape(p["output"])[0] / shape(p["input"])[0] for p in tr}; rw = {shape(p["output"])[1] / shape(p["input"])[1] for p in tr}
    if len(rh) == 1 and len(rw) == 1:
        h, w = shape(tin)[0] * rh.pop(), shape(tin)[1] * rw.pop()
        if h == int(h) and w == int(w) and 0 < h <= 30 and 0 < w <= 30:
            return int(h * w), "ratio"
    # unknown: max train output cells scaled by nothing (conservative proxy)
    return max(shape(p["output"])[0] * shape(p["output"])[1] for p in tr), "unk(max-train-out)"

def load(path, s1, s2, cap_field):
    R = []
    for l in open(path):
        r = json.loads(l); tid, ti = r["key"].rsplit("_", 1); ti = int(ti)
        ec, rule = exp_cells(tid, ti); g = SO[tid][ti]
        R.append(dict(key=r["key"], ok=bool(r["correct"]), tok=r.get(s1, 0) + int(r.get(s2, 0) or 0), pt=r["prompt_tokens"],
                      ec=ec, rule=rule, gc=len(g) * len(g[0]), v=VOTES.get(r["key"], 0), mode=r.get("mode")))
    return R

def table(R, name):
    P("=" * 90); P(f"{name}: n={len(R)}, solves {sum(r['ok'] for r in R)}, tokens {sum(r['tok'] for r in R) / 1e6:.2f}M, "
                   f"{1e6 * sum(r['ok'] for r in R) / sum(r['tok'] for r in R):.2f} solves/1M")
    acc = sum(1 for r in R if (r['ec'] >= 600) == (r['gc'] >= 600))
    P(f"  expected-cells>=600 flag agrees with gold-cells>=600 on {acc}/{len(R)}")
    for lab, key, bins in (("expected output cells (deployable)", "ec", ((0, 100), (100, 300), (300, 600), (600, 901))),
                           ("gold output cells (oracle)", "gc", ((0, 100), (100, 300), (300, 600), (600, 901))),
                           ("prompt tokens", "pt", ((0, 4000), (4000, 7000), (7000, 10000), (10000, 100000)))):
        P(f"  by {lab}:")
        for lo, hi in bins:
            S = [r for r in R if lo <= r[key] < hi]
            if not S: continue
            s, t = sum(r["ok"] for r in S), sum(r["tok"] for r in S)
            P(f"    [{lo:>5},{hi:>6}) n={len(S):>3} solves {s:>3} ({100 * s / len(S):>4.0f}%)  tokens {t / 1e6:>5.2f}M  "
              f"tok/out {t / len(S) / 1e3:>5.1f}K  {1e6 * s / t:>5.2f} solves/1M   votes0 {sum(1 for r in S if r['v'] == 0):>2}")
    for thr in (600, 400):
        S = [r for r in R if r["ec"] < thr]; X = [r for r in R if r["ec"] >= thr]
        P(f"  skip expected>= {thr} cells: keep n={len(S)} solves {sum(r['ok'] for r in S)} at "
          f"{1e6 * sum(r['ok'] for r in S) / sum(r['tok'] for r in S):.2f}/M; dropped n={len(X)} solves {sum(r['ok'] for r in X)} "
          f"using {100 * sum(r['tok'] for r in X) / sum(r['tok'] for r in R):.0f}% of tokens ({1e6 * sum(r['ok'] for r in X) / max(1, sum(r['tok'] for r in X)):.2f}/M)")

g2 = load(ROOT + "work_2026-10-07/qwen38/g2_results/g2.jsonl", "stage1_tokens", "stage2_tokens", "think_cap")
table(g2, "G2 (45K cap, 98 outputs)")
table([r for r in g2 if r["v"] < 4], "G2 routable (votes<4)")
g2c = load(ROOT + "work_2026-10-07/qwen38/g2c_results/g2c_traces.jsonl", "stage1_tokens", "stage2_tokens", "cap")
table(g2c, "G2c (60K cap, 48 outputs)")
open(os.path.join(HERE, "size_routing_output.txt"), "w").write("\n".join(OUT) + "\n")

# pooled: G2 (all 98) + G2c outputs not in G2 (36), by tier (votes 1-3 vs votes 0) x deployable expected size
P("=" * 90)
g2k = {r["key"] for r in g2}
pool = [dict(r, src="G2") for r in g2] + [dict(r, src="G2c") for r in g2c if r["key"] not in g2k]
P(f"POOLED G2 + G2c-only: n={len(pool)}, solves {sum(r['ok'] for r in pool)}, {1e6 * sum(r['ok'] for r in pool) / sum(r['tok'] for r in pool):.2f}/M")
for tier, f in (("tier0 votes1-3", lambda r: 1 <= r["v"] <= 3), ("tier1 votes0", lambda r: r["v"] == 0), ("votes>=4", lambda r: r["v"] >= 4)):
    for lab, g in (("exp<300", lambda r: r["ec"] < 300), ("300-599", lambda r: 300 <= r["ec"] < 600), ("exp>=600", lambda r: r["ec"] >= 600)):
        S = [r for r in pool if f(r) and g(r)]
        if S:
            s, t = sum(r["ok"] for r in S), sum(r["tok"] for r in S)
            P(f"  {tier:<15} {lab:<8} n={len(S):>3} solves {s:>2} ({100 * s / len(S):>3.0f}%) {1e6 * s / t:>5.2f}/M")
open(os.path.join(HERE, "size_routing_output.txt"), "w").write("\n".join(OUT) + "\n")
