#!/usr/bin/env python3
"""commit-quality lens, part (a): does the reasoning trace already contain the gold grid, and is there a free
extraction rule that beats or complements the forced commit?

Inputs (read-only): the 152 saved Qwen3.8 traces with stage1_text (G2c 48, MEAS-1 holdout 56, EXP-T 48),
eval2 challenges/solutions, NVARC route features (top_votes) and NVARC eval2 submission.
Reuses research2/trace_mining/grid_extract.py (extract, parse_grid) and trace_mining.expected_shape (copied).
Run: python -I cq_extract.py   (writes cq_extract_output.txt and cq_per_trace.jsonl next to itself)
"""
import collections, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "C:/Users/eeshs/Downloads/arc-prize-2026/"
sys.path.insert(0, ROOT + "work_2026-10-23/research2/trace_mining")
from grid_extract import extract, parse_grid  # noqa: E402

CH = json.load(open(ROOT + "work_2026-10-27/quant/kit/arc-agi_evaluation2_challenges.json"))
SO = json.load(open(ROOT + "work_2026-10-27/quant/kit/arc-agi_evaluation2_solutions.json"))
VOTES = {r["key"]: r.get("top_votes", 0) for r in json.load(open(ROOT + "work_2026-10-07/qwen38/route_feats_eval2.json"))}
NV = json.load(open(ROOT + "work_2026-10-07/hybrid/rehearsal/nvarc_submission.json"))
SETS = {
    "G2c": ROOT + "work_2026-10-27/gold_rental/kit/g2c_traces.jsonl",
    "HOLD": ROOT + "work_2026-10-27/meas1/holdout_traces.jsonl",
    "EXPT": ROOT + "work_2026-10-27/exp_t_kaggle/out/expt/g2c_traces_T.jsonl",
}
OUT = []


def P(*a):
    s = " ".join(str(x) for x in a)
    OUT.append(s)
    print(s)


T = lambda g: tuple(map(tuple, g))
shape = lambda g: (len(g), len(g[0]))


def expected_shape(task, ti):
    tr = task["train"]
    tin = task["test"][ti]["input"]
    if all(shape(p["input"]) == shape(p["output"]) for p in tr):
        return shape(tin), "same-as-input"
    outs = {shape(p["output"]) for p in tr}
    if len(outs) == 1:
        return outs.pop(), "constant"
    rh = {(shape(p["output"])[0] / shape(p["input"])[0]) for p in tr}
    rw = {(shape(p["output"])[1] / shape(p["input"])[1]) for p in tr}
    if len(rh) == 1 and len(rw) == 1:
        h, w = shape(tin)[0] * rh.pop(), shape(tin)[1] * rw.pop()
        if h == int(h) and w == int(w) and 0 < h <= 30 and 0 < w <= 30:
            return (int(h), int(w)), "ratio"
    return None, "unknown"


def diff(a, b):
    if shape(a) != shape(b):
        return None
    return sum(x != y for ra, rb in zip(a, b) for x, y in zip(ra, rb))


recs = []
for sname, path in SETS.items():
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        key = r["key"]
        tid, ti = key.rsplit("_", 1)
        ti = int(ti)
        task, gold = CH[tid], T(SO[tid][ti])
        text = r["stage1_text"]
        te = text.find("</think>")
        think_end = te if te >= 0 else len(text)
        pg = {T(p["input"]) for p in task["train"]} | {T(p["output"]) for p in task["train"]} | {T(p["input"]) for p in task["test"]}
        ev = extract(text)
        reason = [(g, e) for g, e, _ in ev if e <= think_end and g not in pg]
        exp, rule = expected_shape(task, ti)
        tin = T(task["test"][ti]["input"])
        # deployable candidate filter: expected shape when the rule knows it, else grids >= 2x2 that are not prompt grids
        if exp:
            cand = [g for g, _ in reason if shape(g) == exp]
        else:
            cand = [g for g, _ in reason if len(g) >= 2 and len(g[0]) >= 2]
        orc = [g for g, _ in reason if shape(g) == shape(gold)]
        cnt = collections.Counter(cand)
        last = cand[-1] if cand else None
        # most frequent, ties broken by the latest write
        mf = None
        if cand:
            best = max(cnt.values())
            mf = [g for g in cand if cnt[g] == best][-1]
        final = None
        if te >= 0:
            fg = parse_grid(text[te:])
            final = T(fg) if fg else None
        a1 = NV[tid][ti].get("attempt_1")
        a1 = T(a1) if a1 else None
        rec = dict(set=sname, key=key, votes=VOTES.get(key, 0), mode=r["mode"], correct=bool(r["correct"]),
                   parsed=bool(r.get("parsed")), stage1=r["stage1_tokens"], stage2=r.get("stage2_tokens", 0),
                   prompt_tokens=r["prompt_tokens"], rule=rule, exp_ok=(exp == shape(gold)) if exp else None,
                   n_cand=len(cand), n_cand_distinct=len(cnt), gold_in_trace=any(g == gold for g, _ in reason),
                   gold_writes=sum(1 for g, _ in reason if g == gold),
                   last_ok=last == gold if last else False, mf_ok=mf == gold if mf else False,
                   last_is_input=(last == tin) if last else None,
                   last_eq_nv_a1=(last == a1) if last else None,
                   oracle_last_ok=(orc[-1] == gold) if orc else False,
                   best_diff=min((diff(g, gold) for g in orc), default=None),
                   last_diff=diff(last, gold) if last else None,
                   final_ok=(final == gold) if final else None, final_in_trace_cand=(final in cnt) if final else None,
                   last_eq_final=(last == final) if (last and final) else None,
                   # natural traces: best alternative = last candidate different from the final answer
                   alt_ok=(([g for g in cand if g != final] or [None])[-1] == gold) if final else None)
        recs.append(rec)

with open(os.path.join(HERE, "cq_per_trace.jsonl"), "w") as f:
    for r in recs:
        f.write(json.dumps(r) + "\n")


def summarize(name, R):
    nat = [r for r in R if r["mode"] == "natural"]
    frc = [r for r in R if r["mode"] != "natural"]
    P(f"== {name}: n={len(R)}  natural {len(nat)} (correct {sum(r['correct'] for r in nat)})  "
      f"forced {len(frc)} (correct {sum(r['correct'] for r in frc)}, parsed {sum(r['parsed'] for r in frc)})")
    for lab, S in (("forced", frc), ("natural", nat)):
        if not S:
            continue
        g_in = [r for r in S if r["gold_in_trace"]]
        P(f"  {lab:7s}: gold written in reasoning {len(g_in)}/{len(S)}; of those, answer correct {sum(r['correct'] for r in g_in)}"
          f"; answer correct WITHOUT gold in trace {sum(r['correct'] and not r['gold_in_trace'] for r in S)}")
        P(f"           any deployable candidate {sum(r['n_cand'] > 0 for r in S)}/{len(S)};  last-cand ok {sum(r['last_ok'] for r in S)}"
          f"  most-freq ok {sum(r['mf_ok'] for r in S)}  oracle-shape-last ok {sum(r['oracle_last_ok'] for r in S)}")
        P(f"           complement (answer wrong, last-cand gold) {sum((not r['correct']) and r['last_ok'] for r in S)}; "
          f"(answer wrong, most-freq gold) {sum((not r['correct']) and r['mf_ok'] for r in S)}; "
          f"(answer right, last-cand NOT gold) {sum(r['correct'] and not r['last_ok'] for r in S)}")
        bd = sorted(r["best_diff"] for r in S if r["best_diff"] is not None and not r["correct"])
        P(f"           wrong answers: closest full-size write to gold, cells off: {bd}")
    if nat:
        P(f"  natural: final answer in trace candidates {sum(bool(r['final_in_trace_cand']) for r in nat)}/{len(nat)}; "
          f"last-cand == final {sum(bool(r['last_eq_final']) for r in nat)}; natural-wrong with gold as an alternative grid "
          f"{sum((not r['correct']) and bool(r['alt_ok']) for r in nat)}")
    unp = [r for r in frc if not r["parsed"]]
    P(f"  forced unparsed {len(unp)}: fallback last-cand would be right {sum(r['last_ok'] for r in unp)}")
    lowv = [r for r in R if r["votes"] < 3]
    P(f"  routable (votes<3) n={len(lowv)}: correct {sum(r['correct'] for r in lowv)}; forced {sum(r['mode'] != 'natural' for r in lowv)} "
      f"forced-correct {sum(r['correct'] for r in lowv if r['mode'] != 'natural')}; gold-in-trace forced {sum(r['gold_in_trace'] for r in lowv if r['mode'] != 'natural')}")


for s in SETS:
    summarize(s, [r for r in recs if r["set"] == s])
summarize("ALL152", recs)
summarize("BASE104 (G2c+HOLD, base model)", [r for r in recs if r["set"] != "EXPT"])

P("\n== forced traces whose reasoning contains the gold, or whose commit is right")
for r in recs:
    if r["mode"] != "natural" and (r["gold_in_trace"] or r["correct"] or r["last_ok"] or r["mf_ok"]):
        P(f"  {r['set']:4s} {r['key']:12s} v{r['votes']} commit_ok={int(r['correct'])} gold_writes={r['gold_writes']} last_ok={int(r['last_ok'])} "
          f"mf_ok={int(r['mf_ok'])} n_cand={r['n_cand']}/{r['n_cand_distinct']} best_diff={r['best_diff']} rule={r['rule']}")
P("\n== natural-wrong traces")
for r in recs:
    if r["mode"] == "natural" and not r["correct"]:
        P(f"  {r['set']:4s} {r['key']:12s} v{r['votes']} gold_in_trace={int(r['gold_in_trace'])} final_in_cand={r['final_in_trace_cand']} "
          f"alt_ok={r['alt_ok']} best_diff={r['best_diff']} n_cand={r['n_cand']}/{r['n_cand_distinct']}")

# EXP-T and G2c share keys: agreement of two independent traces
g = {r["key"]: r for r in recs if r["set"] == "G2c"}
t = {r["key"]: r for r in recs if r["set"] == "EXPT"}
both = sorted(set(g) & set(t))
P(f"\n== G2c vs EXP-T on {len(both)} shared keys: G2c correct {sum(g[k]['correct'] for k in both)}, EXP-T {sum(t[k]['correct'] for k in both)}, "
  f"union {sum(g[k]['correct'] or t[k]['correct'] for k in both)}, both {sum(g[k]['correct'] and t[k]['correct'] for k in both)}")
for m in ("forced", "natural"):
    ks = [k for k in both if g[k]["mode"] == m]
    P(f"  G2c-{m} keys {len(ks)}: G2c ok {sum(g[k]['correct'] for k in ks)}  EXP-T ok {sum(t[k]['correct'] for k in ks)} "
      f"(EXP-T modes {collections.Counter(t[k]['mode'] for k in ks)})")
with open(os.path.join(HERE, "cq_extract_output.txt"), "w") as f:
    f.write("\n".join(OUT) + "\n")
