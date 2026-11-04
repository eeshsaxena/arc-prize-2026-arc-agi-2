#!/usr/bin/env python3
"""commit-quality lens, part (b): what do the saved multi-checkpoint commits say about sampling k commit answers?

Each replay row is an independent forced commit (temperature 0.6, top_p 0.95, top_k 20) from the same trace
truncated at an earlier cap. G2c: caps 24576..55296 + the original 61440 run; MEAS-1 holdout: 32768, 45056 + 61440.
We estimate per-key commit success probability p from the LATE checkpoints (trace content nearly frozen) and
price k same-point samples with plurality selection under two wrong-answer models.
Run: python -I cq_replay.py   (writes cq_replay_output.txt)
"""
import collections, json, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "C:/Users/eeshs/Downloads/arc-prize-2026/"
VOTES = {r["key"]: r.get("top_votes", 0) for r in json.load(open(ROOT + "work_2026-10-07/qwen38/route_feats_eval2.json"))}
SETS = {
    "G2c": (ROOT + "work_2026-10-27/gold_rental/kit/g2c_traces.jsonl", ROOT + "work_2026-10-07/qwen38/g2c_results/g2c_replay.jsonl"),
    "HOLD": (ROOT + "work_2026-10-27/meas1/holdout_traces.jsonl", ROOT + "work_2026-10-27/meas1/holdout_replay.jsonl"),
}
OUT = []


def P(*a):
    s = " ".join(str(x) for x in a)
    OUT.append(s)
    print(s)


per = {}
for s, (tp, rp) in SETS.items():
    tr = {json.loads(l)["key"]: json.loads(l) for l in open(tp, encoding="utf-8")}
    rep = collections.defaultdict(dict)
    for l in open(rp):
        r = json.loads(l)
        rep[r["key"]][r["cap"]] = r
    for k, t in tr.items():
        v = {c: (x["kind"], bool(x["correct"]), x.get("parsed")) for c, x in rep[k].items()}
        v[61440] = ("natural" if t["mode"] == "natural" else "replay", bool(t["correct"]), t.get("parsed"))
        per[(s, k)] = dict(set=s, key=k, mode=t["mode"], final=bool(t["correct"]), stage1=t["stage1_tokens"], ck=v,
                           votes=VOTES.get(k, 0))

P("== per-key commit outcomes across checkpoints (forced-at-61K keys); 1 = commit right, 0 = wrong, '-' = finished naturally before")
for s in SETS:
    rows = [p for p in per.values() if p["set"] == s and p["mode"] != "natural"]
    caps = sorted({c for p in rows for c in p["ck"]})
    P(f"  {s}: caps {caps}")
    for p in rows:
        pat = "".join("-" if p["ck"].get(c, ("", None))[0] == "natural" else ("1" if p["ck"].get(c, ("", False))[1] else "0") if c in p["ck"] else "." for c in caps)
        if "1" in pat:
            P(f"    {p['key']:12s} v{p['votes']} {pat}")
    pats = collections.Counter("".join("1" if p["ck"].get(c, ("", False))[1] else "0" for c in caps) for p in rows)
    P(f"    {len(rows)} forced keys; all-zero patterns {pats.get('0' * len(caps), 0)}; keys with >=1 right commit "
      f"{sum(1 for p in rows if any(x[1] for x in p['ck'].values()))}; right at 61K {sum(p['final'] for p in rows)}")

# Natural-finish traces: how good is a forced commit taken BEFORE the natural close? (the soft-landing question)
P("\n== natural finishes: forced commits at earlier checkpoints (replay rows) vs the natural answer")
for s in SETS:
    rows = [p for p in per.values() if p["set"] == s and p["mode"] == "natural"]
    agg = collections.Counter()
    for p in rows:
        for c, (kind, ok, _) in p["ck"].items():
            if kind == "replay":
                gap = p["stage1"] - c
                b = "<=8K before close" if gap <= 8192 else ("8-16K before" if gap <= 16384 else ">16K before")
                agg[(p["final"], b, ok)] += 1
    for fin in (True, False):
        for b in ("<=8K before close", "8-16K before", ">16K before"):
            n1, n0 = agg[(fin, b, True)], agg[(fin, b, False)]
            if n1 + n0:
                P(f"  {s} natural-{'RIGHT' if fin else 'WRONG'} traces, commit {b:17s}: {n1}/{n1 + n0} right")

# ---------------------------------------------------------------- k-sample model
# p per forced key: Beta(0.5,0.5)-smoothed rate over late checkpoints (>= 45056) where the trace was still thinking
P("\n== k same-point commit samples, plurality pick (one Qwen slot = attempt_2, votes 1-2 tier)")
late = {}
for (s, k), p in per.items():
    if p["mode"] == "natural":
        continue
    obs = [ok for c, (kind, ok, _) in p["ck"].items() if c >= 45056 and kind != "natural"]
    late[(s, k)] = (sum(obs), len(obs))
P(f"  forced keys {len(late)}; late-checkpoint observations {sum(n for _, n in late.values())}, right {sum(a for a, _ in late.values())}")


def binom(n, j, p):
    return math.comb(n, j) * p ** j * (1 - p) ** (n - j)


def p_plural(p, k, q_wrong):
    """P(gold is the unique plurality of k samples) when every wrong sample is one specific wrong grid with
    probability q_wrong*(1-p) (the most popular wrong answer) and the rest are distinct singletons. Ties lose half."""
    tot = 0.0
    for j in range(k + 1):          # gold count
        pg = binom(k, j, p)
        if j == 0 or pg == 0:
            continue
        rest = k - j
        qw = q_wrong  # share of the (1-p) wrong mass on the most popular wrong grid
        # distribution of the popular-wrong count m among the rest
        for m in range(rest + 1):
            pm = binom(rest, m, qw)
            others = rest - m      # singletons (count 1 each) when (1-qw) mass is spread thin
            mx = max(m, 1 if others else 0)
            if j > mx:
                tot += pg * pm
            elif j == mx:
                tot += 0.5 * pg * pm
    return tot


for label, est in (("MLE late rate", lambda a, n: a / n if n else 0.0), ("Jeffreys-smoothed", lambda a, n: (a + 0.5) / (n + 1))):
    ps = [est(a, n) for a, n in late.values()]
    base = sum(ps)
    P(f"  [{label}] E[solves] single commit {base:.2f} of {len(ps)}")
    for qw in (0.0, 0.5, 0.9):
        line = []
        for k in (2, 3, 4, 6, 8):
            line.append(f"k={k}: {sum(p_plural(p, k, qw) for p in ps):.2f}")
        P(f"     popular-wrong share {qw:.1f}: " + "  ".join(line))
# deterministic view: for each key how many late checkpoints agree
P("  late-checkpoint patterns (right/obs): " + str(sorted(collections.Counter(f"{a}/{n}" for a, n in late.values()).items())))
with open(os.path.join(HERE, "cq_replay_output.txt"), "w") as f:
    f.write("\n".join(OUT) + "\n")
