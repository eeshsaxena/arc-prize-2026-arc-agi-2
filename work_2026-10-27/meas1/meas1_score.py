"""MEAS-1 offline scoring (ENDGAME_ADDENDUM_R2_2026-10-23 3.1 + 3.6), CPU only.

A1 rule, frozen: at c0 = 32,768 thinking tokens a trace that has neither closed </think> nor written >= M = 1 new row
of the expected output width is aborted. The check is version 7's own watch (qwen_phase.expected_shape /
prompt_rows / new_rows), applied to the first c0 tokens of each saved trace.

An abort keeps NVARC's attempts (votes >= 1) or force-commits a blank output (votes 0). Conservatively, an aborted
output is scored as lost, and the blank-tier commit is charged 3,072 tokens.

Adopt A1 if ALL of:
  (1) holdout false aborts (shadow aborts that were right) <= 2;
  (2) >= 15% of the holdout's generated tokens are saved;
  (3) the pooled G2c + holdout net at lambda = 3 solves per 1M tokens is > 0.

Cap: 45,056 vs 61,440 on the holdout (replay at 45,056), by solves per 1M generated tokens; ties keep 61,440.

  python meas1_score.py --holdout holdout_traces.jsonl --replay holdout_replay.jsonl --g2c ../gold_rental/kit/g2c_traces.jsonl
"""
import argparse, json, os, sys

ROOT = "C:/Users/eeshs/Downloads/arc-prize-2026"
sys.path.insert(0, ROOT + "/work_2026-10-27/v7_snapshot")
import qwen_phase as Q  # noqa: E402  (the shipped A1 watch)
from tokenizers import Tokenizer  # noqa: E402

C0, M_ROWS, LAMBDA, COMMIT_COST = 32768, 1, 3.0, 3072


def load(p):
    return [json.loads(l) for l in open(p)] if p and os.path.exists(p) else []


def shadow(traces, tasks, votes, tk):
    out = []
    for t in traces:
        if "stage1_text" not in t:
            continue
        tid, idx = t["key"].rsplit("_", 1)
        idx = int(idx)
        n1 = t.get("stage1_tokens") or 0
        gen = n1 + (t.get("stage2_tokens") or 0)
        r = {"key": t["key"], "correct": bool(t.get("correct")), "gen": gen, "abort": False, "saved": 0,
             "votes": votes.get(t["key"], 0)}
        if n1 > C0:
            ids = tk.encode(t["stage1_text"], add_special_tokens=False).ids
            prefix = tk.decode(ids[:C0], skip_special_tokens=False)
            exp, _ = Q.expected_shape(tasks[tid], idx)
            W, prow = (exp[1] if exp else None), Q.prompt_rows(tasks[tid])
            ok = "</think>" in prefix or len(Q.new_rows(prefix, W, prow)) >= M_ROWS
            if not ok:
                r["abort"] = True
                r["saved"] = gen - C0 - (COMMIT_COST if r["votes"] == 0 else 0)
        out.append(r)
    return out


def summary(name, rows):
    ab = [r for r in rows if r["abort"]]
    fa = sum(r["correct"] for r in ab)
    gen = sum(r["gen"] for r in rows)
    saved = sum(r["saved"] for r in ab)
    net = LAMBDA * saved / 1e6 - fa
    print("  %-8s traces %3d | solved %2d | shadow aborts %2d (false %d) | generated %8d, saved %7d = %.1f%% | "
          "net at lambda %.0f/1M = %+.2f solves" % (name, len(rows), sum(r["correct"] for r in rows), len(ab), fa, gen,
                                                    saved, 100 * saved / max(gen, 1), LAMBDA, net))
    return fa, saved / max(gen, 1), net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--replay")
    ap.add_argument("--g2c")
    ap.add_argument("--tasks", default=ROOT + "/work_2026-10-27/quant/kit/arc-agi_evaluation2_challenges.json")
    ap.add_argument("--votes", default=ROOT + "/work_2026-10-07/qwen38/route_feats_eval2.json")
    ap.add_argument("--tokenizer", default=ROOT + "/work_2026-10-23/qwen38_tokenizer/tokenizer.json")
    a = ap.parse_args()
    tasks = json.load(open(a.tasks))
    votes = {r["key"]: r.get("top_votes", 0) for r in json.load(open(a.votes))}
    tk = Tokenizer.from_file(a.tokenizer)
    H = load(a.holdout)
    G = load(a.g2c)
    print("MEAS-1: holdout %d traces, G2c %d traces; A1 frozen at c0 %d, M %d" % (len(H), len(G), C0, M_ROWS))
    hs = shadow(H, tasks, votes, tk)
    gs = shadow(G, tasks, votes, tk) if G else []
    fa_h, frac_h, net_h = summary("holdout", hs)
    if gs:
        summary("G2c", gs)
    fa_p, frac_p, net_p = summary("pooled", hs + gs)
    for r in hs:
        if r["abort"] and r["correct"]:
            print("    false abort:", r["key"], "votes", r["votes"], "gen", r["gen"])
    g = [("holdout false aborts <= 2", fa_h <= 2, fa_h), ("holdout tokens saved >= 15%", frac_h >= 0.15, round(frac_h, 3)),
         ("pooled net at lambda 3 > 0", net_p > 0, round(net_p, 2))]
    for n, ok, v in g:
        print("  %-4s %s = %s" % ("ok" if ok else "no", n, v))
    print("A1 VERDICT:", "ADOPT (--abort-at 32768 in rerun mode)" if all(x[1] for x in g) else "KEEP OFF")
    R = load(a.replay)
    if R:
        full = {r["key"]: r for r in H if "stage1_text" in r}
        at = {}
        for r in R:
            at.setdefault(r["cap"], {})[r["key"]] = r
        for cap in sorted(at):
            rows = at[cap]
            keys = [k for k in full]
            sol = sum(bool((rows.get(k) or {}).get("correct") if k in rows else full[k].get("correct")) for k in keys)
            tok = sum((rows[k]["tokens"] if k in rows else (full[k].get("stage1_tokens") or 0)
                       + (full[k].get("stage2_tokens") or 0)) for k in keys)
            print("  cap %6d: solves %2d, generated %8d, %.2f solves per 1M" % (cap, sol, tok, 1e6 * sol / max(tok, 1)))
        sol61 = sum(bool(full[k].get("correct")) for k in full)
        tok61 = sum((full[k].get("stage1_tokens") or 0) + (full[k].get("stage2_tokens") or 0) for k in full)
        print("  cap  61440: solves %2d, generated %8d, %.2f solves per 1M" % (sol61, tok61, 1e6 * sol61 / max(tok61, 1)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
