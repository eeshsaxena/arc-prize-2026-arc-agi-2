"""EXP-1 scoring and the pre-registered G1 verdict (GOLD_TRACK_PLAN section 5 + "Critic review" D1, D2, C3.1-C3.3).

What it computes on the 48 NVARC-failed eval2 outputs that have G2c direct-CoT traces (43 tasks):
  H@1, H@2   harness alone: the top-1 / top-2 distinct test grids of code_ranked() (unverified groups included)
  H_deploy   what v8 would submit (D1): arc_code_harness.merge_attempts() with the REAL NVARC attempt grids
             (rehearsal/nvarc_submission.json) and votes (qwen38/route_feats_eval2.json), at the plan's priors
  DET_H      generated + 0.17 x prefilled prompt tokens (usage.prompt_tokens summed over every request)
  rho        (H_deploy / DET_H) / (15 / 3.067M): the G2c baseline on the same outputs (3.067M = the plan's 3.07M)
  buckets    code-routed = the 21 tasks of meas_g2c_tasks_routed_code.txt: 25 G2c outputs, 3 correct, 1.427M stage-1
             (1.472M generated, 1.746M DET); direct-routed = the other 22 tasks: 23 outputs, 12 correct, 1.132M
             stage-1 (1.146M generated, 1.321M DET) (D2, critic/g2c_baseline_task_level.txt). Bucket rho uses the
             bucket's own baseline.
  rho_it1    iteration-1 candidates and iteration-1 tokens only (C3.3: the v8 metric, C1 cannot afford refinement)
  bootstrap  task-level paired bootstrap (resample tasks; harness and baseline together), 10,000 draws, seed
             20261024: the 80% one-sided lower bound = the 20th percentile (C3.1)
  verdict    g1_verdict(): KILL / MARGINAL / HYBRID-GO / GOLD-ALIVE plus the separate v8 code-bucket decision (C3.2)

Usage (all paths can be absolute; see RUN_EXP1.md):
  python exp1_score.py --results exp1_R.jsonl --challenges ev2_ch.json --solutions ev2_sol.json \
      --nvarc nvarc_submission.json --votes route_feats_eval2.json [--replay exp1_replay.jsonl] \
      [--metrics exp1_metrics.jsonl] [--allow-partial] --out exp1_score.json
  python exp1_score.py --build-baseline --g2c-traces g2c_traces.jsonl --out g2c_baseline_per_output.json

Eval2 copy: use work_2026-10-07/hybrid/rehearsal/ev2_ch.json + ev2_sol.json (172 outputs, the NVARC/route_feats
indexing; all 48 keys are NVARC-failed there). kaggle/combined/arc-agi_evaluation2_* has 167 outputs and a different
test order for 6 tasks; the scorer refuses it. Pairing caveat (b6f77b65): G2c itself ran on the combined copy, so its
row "b6f77b65_0" is the input that is b6f77b65_1 in the rehearsal copy (NVARC-solved, 8 votes); the harness is
scored on the intended rehearsal b6f77b65_0 and the other pairing is printed as a sensitivity line.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import arc_code_harness as H  # noqa: E402

DET_W = H.DET_PREFILL_WEIGHT
BOOT_N, BOOT_SEED = 10_000, 20261024
G2C_KEY_SEEN = {"b6f77b65_0": "b6f77b65_1"}   # rehearsal key the G2c trace of this key actually saw (see docstring)

# Pre-registered on 2026-10-24 before the first EXP-1 token. Sources: plan section 5 table, corrected by the critic.
G1_RULES = {
    "n_outputs": 48, "n_tasks": 43,
    # KILL (plan 5): rho < 1.0 or H <= 12; H = H_deploy (D1)
    "kill_rho": 1.0, "kill_h_max": 12,
    # HYBRID-GO (plan 5) + C3.1 (80% bootstrap lower bound of rho >= 1.0)
    "go_rho": 1.25, "go_rho_lb80": 1.0, "go_h": 15, "go_precision": 0.5,
    # GOLD-ALIVE (plan 5): H >= 27/48 within <= 3.2M generated tokens (<= 75K per task), precision >= 0.6. "Within" =
    # only candidates written before a task's 75,000th generated token count, so the total is <= 43 x 75K.
    "gold_h": 27, "gold_max_gen": 3.2e6, "gold_task_tokens": 75_000, "gold_precision": 0.6,
    # MARGINAL (plan 5, D2): ship code only for buckets with bucket rho >= 1.5, and only if the code-routed subset
    # reaches >= 6/25 at <= 1.6M generated; otherwise KILL
    "marginal_bucket_rho": 1.5, "marginal_code_h": 6, "marginal_code_n": 25, "marginal_code_max_gen": 1.6e6,
    # v8 (C3.2 + C3.3): code chains replace direct CoT on code-routed tasks iff the code bucket's iteration-1 rho
    # clears the same bar as HYBRID-GO (point >= 1.25 and 80% lower bound >= 1.0), with no lost sandbox result
    "v8_code_rho_it1": 1.25, "v8_code_rho_it1_lb80": 1.0,
}

# NVARC attempt_2-only right rate by top-vote tier (H.nvarc_prior rank 1): what a verified program displaces
A2_ONLY = {0: 0.0, 1: 0.0, 2: 1 / 42, 3: 2 / 11, 4: 6 / 39}


# ============================================================================ baseline (G2c traces)
def build_baseline(traces_path: str, code_tasks_path: str) -> dict:
    code = {line.strip() for line in open(code_tasks_path, encoding="utf-8") if line.strip()}
    outs, tot = {}, collections.defaultdict(lambda: collections.Counter())
    for line in open(traces_path, encoding="utf-8"):
        r = json.loads(line)
        tid = r["key"].rsplit("_", 1)[0]
        b = "code" if tid in code else "direct"
        s1, s2, pr = r["stage1_tokens"], r.get("stage2_tokens", 0), r["prompt_tokens"]
        rp = (pr + s1) if r["mode"] != "natural" else 0       # forced/continued commit re-prefills prompt + trace
        o = {"task": tid, "bucket": b, "correct": bool(r["correct"]), "mode": r["mode"], "stage1": s1, "stage2": s2,
             "gen": s1 + s2, "prompt": pr, "reprefill": rp, "det": round(s1 + s2 + DET_W * (pr + rp), 2)}
        outs[r["key"]] = o
        for k in ("all", b):
            t = tot[k]
            t["outputs"] += 1
            t["correct"] += o["correct"]
            for f in ("stage1", "stage2", "gen", "prompt", "reprefill"):
                t[f] += o[f]
            t["det"] += o["det"]
    totals = {k: {**dict(v), "det": round(v["det"], 1), "tasks": len({o["task"] for o in outs.values()
                                                                        if k == "all" or o["bucket"] == k})}
              for k, v in tot.items()}
    return {"source": os.path.abspath(traces_path), "code_tasks_file": os.path.basename(code_tasks_path),
            "det_prefill_weight": DET_W, "outputs": outs, "totals": totals,
            "pairing_note": "G2c ran on kaggle/combined: its b6f77b65_0 row saw the input that is b6f77b65_1 in the "
                            "rehearsal (NVARC) copy, where b6f77b65_0 is a different, NVARC-failed input. The other 47 "
                            "keys are byte-identical in both copies."}


# ============================================================================ loading
def load_results(paths: list[str], include_pilot: bool = False) -> dict:
    """Last task record per task over the given files (non-pilot records win over pilot ones)."""
    best = {}
    for p in paths:
        for r in H.read_jsonl(p):
            if r.get("type", "task") != "task" or "task" not in r:
                continue
            if r.get("pilot") and not include_pilot:
                continue
            best[r["task"]] = r
    return best


def cands(rec: dict, it_max: int | None = None, cum_max: int | None = None) -> list:
    out = []
    for d in rec.get("candidates", []):
        if it_max is not None and d.get("iteration", 0) > it_max:
            continue
        if cum_max is not None and d.get("cum_tokens", 0) > cum_max:
            continue
        out.append(H.cand_from_record(d))
    return out


def cost(rec: dict, it_max: int | None = None) -> tuple[float, float]:
    """(generated, prefilled) tokens of a task, optionally only its first it_max iterations."""
    if it_max is None:
        return float(rec.get("tokens", 0)), float(rec.get("prompt_tokens", 0))
    g = p = 0.0
    for it in rec.get("iters", []):
        if it.get("iteration", 0) <= it_max:
            g += it.get("tokens", 0) or 0
            p += it.get("prefill", 0) or 0
    return g, p


def rho_value(h: float, d: float, b: float, db: float) -> float:
    """(h / d) / (b / db); 0/0 counts as 0 (conservative for a lower bound), x/0 with x > 0 as +inf."""
    if d <= 0 or h <= 0:
        return 0.0
    if b <= 0 or db <= 0:
        return math.inf
    return (h / d) / (b / db)


def bootstrap(rows: list[tuple], n: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    """rows: per task (H, DET_H, base correct, base DET). Paired task-level resampling."""
    if not rows:
        return {"lb80": None, "lb90": None, "median": None, "ub80": None}
    rng = random.Random(seed)
    m = len(rows)
    vals = []
    for _ in range(n):
        h = d = b = db = 0.0
        for _ in range(m):
            x = rows[rng.randrange(m)]
            h += x[0]
            d += x[1]
            b += x[2]
            db += x[3]
        vals.append(rho_value(h, d, b, db))
    vals.sort()

    def q(p):
        return vals[min(n - 1, max(0, int(p * n)))]
    return {"lb80": q(0.2), "lb90": q(0.1), "median": q(0.5), "ub80": q(0.8)}


# ============================================================================ per-output evaluation
def output_eval(cl: list, idx: int, truth, nv: dict, votes: int, p_ver: float = H.P_CODE_VERIFIED) -> dict:
    o = H.TaskOutcome("x", candidates=cl)
    rk = H.code_ranked([o], idx)
    att = H.merge_attempts([nv.get("attempt_1"), nv.get("attempt_2")], votes, rk, None, p_code_verified=p_ver)
    ver = [g for g, _, v, _ in rk if v]
    return {"top1": bool(rk) and rk[0][0] == truth, "top2": any(g == truth for g, _, _, _ in rk[:2]),
            "deploy": truth in att, "any_verified": bool(ver), "top_verified_correct": bool(ver) and ver[0] == truth,
            "n_groups": len(rk)}


def check_indexing(ch: dict, nvarc: dict, results: dict) -> list[str]:
    errs = []
    for tid, r in results.items():
        if tid not in ch or tid not in nvarc:
            errs.append("%s: not in the challenges or the NVARC submission" % tid)
            continue
        n_nv, n_ch = len(nvarc[tid]), len(ch[tid]["test"])
        if n_nv != n_ch or ("n_test" in r and r["n_test"] != n_nv):
            errs.append("%s: %s test inputs in the results, %d in the challenges, %d in the NVARC submission"
                        % (tid, r.get("n_test"), n_ch, n_nv))
    return errs


def score(a) -> dict:
    ch = json.load(open(a.challenges, encoding="utf-8"))
    sol = json.load(open(a.solutions, encoding="utf-8"))
    nvarc = json.load(open(a.nvarc, encoding="utf-8"))
    votes = {r["key"]: r for r in json.load(open(a.votes, encoding="utf-8"))}
    base = json.load(open(a.baseline, encoding="utf-8"))
    code_tasks = {line.strip() for line in open(a.code_tasks, encoding="utf-8") if line.strip()}
    results = load_results(a.results, a.include_pilot)
    errs = check_indexing(ch, nvarc, results)
    if errs:
        raise SystemExit("eval2 indexing mismatch (use the rehearsal ev2_ch.json/ev2_sol.json):\n  " + "\n  ".join(errs[:10]))
    keys = sorted(base["outputs"])
    all_tasks = sorted({base["outputs"][k]["task"] for k in keys})
    for k in keys:
        b = base["outputs"][k]["bucket"]
        if (base["outputs"][k]["task"] in code_tasks) != (b == "code"):
            raise SystemExit("baseline bucket of %s disagrees with %s" % (k, a.code_tasks))
    # a task stopped by the server / generator, cut by the deadline or failed outright has unrun iterations: its
    # tokens and solves are not the harness's, so it is never scored (rerun it with --resume)
    incomplete = {t: H.record_incomplete(results[t]) for t in all_tasks if t in results}
    incomplete = {t: why for t, why in incomplete.items() if why}
    present = [t for t in all_tasks if t in results and t not in incomplete]
    failed_tasks = [t for t in all_tasks if t in results and results[t].get("error")]
    missing = [t for t in all_tasks if t not in results]
    complete = not missing and not incomplete
    if not complete and not a.allow_partial:
        raise SystemExit("results cover %d/%d tasks (missing %s, incomplete %s); rerun with --resume or pass "
                         "--allow-partial for a paired subset readout" % (len(present), len(all_tasks), missing[:8],
                                                                             sorted(incomplete.items())[:8]))
    use_tasks = present if not complete else all_tasks
    use_keys = [k for k in keys if base["outputs"][k]["task"] in use_tasks]

    per_out, per_task = {}, {}
    for t in use_tasks:
        rec = results[t]
        g, p = cost(rec)
        g1, p1 = cost(rec, 1)
        g75 = min(g, G1_RULES["gold_task_tokens"])
        per_task[t] = {"bucket": "code" if t in code_tasks else "direct", "gen": g, "prefill": p, "det": g + DET_W * p,
                       "gen_it1": g1, "det_it1": g1 + DET_W * p1, "gen_75k": g75,
                       "base_det": sum(base["outputs"][k]["det"] for k in use_keys if base["outputs"][k]["task"] == t),
                       "base_correct": sum(base["outputs"][k]["correct"] for k in use_keys
                                           if base["outputs"][k]["task"] == t),
                       "iterations": len([i for i in rec.get("iters", []) if not i.get("skipped")]),
                       "errors": rec.get("errors", 0), "sandbox_crashes": rec.get("sandbox_crashes", 0)}
    for k in use_keys:
        t, idx = k.rsplit("_", 1)
        idx = int(idx)
        rec, truth, nv = results[t], sol[t][idx], nvarc[t][idx]
        v = int(votes[k]["top_votes"])
        e = output_eval(cands(rec), idx, truth, nv, v)
        e1 = output_eval(cands(rec, it_max=1), idx, truth, nv, v)
        e75 = output_eval(cands(rec, cum_max=G1_RULES["gold_task_tokens"]), idx, truth, nv, v)
        nv_right = truth in (nv.get("attempt_1"), nv.get("attempt_2"))
        per_out[k] = {"task": t, "bucket": base["outputs"][k]["bucket"], "votes": v, "nvarc_right": nv_right,
                      "base_correct": base["outputs"][k]["correct"], **e, "deploy_it1": e1["deploy"],
                      "deploy_75k": e75["deploy"], "top2_it1": e1["top2"],
                      "first_iteration_deploy": next((i for i in range(1, H.R_MAX_ITERS + 1)
                                                      if output_eval(cands(rec, it_max=i), idx, truth, nv, v)["deploy"]),
                                                     None)}
    nv_bad = [k for k in use_keys if per_out[k]["nvarc_right"]]

    def agg(keys_, tasks_, field_h="deploy", cost_field="det"):
        return (sum(per_out[k][field_h] for k in keys_), sum(per_task[t][cost_field] for t in tasks_),
                sum(per_out[k]["base_correct"] for k in keys_), sum(per_task[t]["base_det"] for t in tasks_))

    def bucket_block(name):
        tasks_ = [t for t in use_tasks if name == "all" or per_task[t]["bucket"] == name]
        keys_ = [k for k in use_keys if per_out[k]["task"] in tasks_]
        h, d, b, db = agg(keys_, tasks_)
        h1, d1, _, _ = agg(keys_, tasks_, "deploy_it1", "det_it1")
        rows = [(sum(per_out[k]["deploy"] for k in keys_ if per_out[k]["task"] == t), per_task[t]["det"],
                 per_task[t]["base_correct"], per_task[t]["base_det"]) for t in tasks_]
        rows1 = [(sum(per_out[k]["deploy_it1"] for k in keys_ if per_out[k]["task"] == t), per_task[t]["det_it1"],
                  per_task[t]["base_correct"], per_task[t]["base_det"]) for t in tasks_]
        bs, bs1 = bootstrap(rows, a.boot, a.seed), bootstrap(rows1, a.boot, a.seed)
        gen = sum(per_task[t]["gen"] for t in tasks_)
        return {"tasks": len(tasks_), "outputs": len(keys_),
                "H_at1": sum(per_out[k]["top1"] for k in keys_), "H_at2": sum(per_out[k]["top2"] for k in keys_),
                "H_deploy": h, "H_deploy_it1": h1, "H_deploy_75k": sum(per_out[k]["deploy_75k"] for k in keys_),
                "gen": gen, "gen_75k": sum(per_task[t]["gen_75k"] for t in tasks_),
                "prefill": sum(per_task[t]["prefill"] for t in tasks_), "det": d, "det_it1": d1,
                "gen_it1": sum(per_task[t]["gen_it1"] for t in tasks_),
                "base_correct": b, "base_det": db, "base_gen": sum(base["outputs"][k]["gen"] for k in keys_),
                "rho": rho_value(h, d, b, db), "rho_lb80": bs["lb80"], "rho_lb90": bs["lb90"],
                "rho_boot_median": bs["median"],
                "rho_at2": rho_value(sum(per_out[k]["top2"] for k in keys_), d, b, db),
                "rho_it1": rho_value(h1, d1, b, db), "rho_it1_lb80": bs1["lb80"], "rho_it1_lb90": bs1["lb90"],
                "rho_vs_overall_baseline": rho_value(h, d, 15, base["totals"]["all"]["det"])}

    buckets = {b: bucket_block(b) for b in ("all", "code", "direct")}
    ver_keys = [k for k in use_keys if per_out[k]["any_verified"]]
    n_ver_right = sum(per_out[k]["top_verified_correct"] for k in ver_keys)
    precision = n_ver_right / len(ver_keys) if ver_keys else None
    jeffreys = (n_ver_right + 0.5) / (len(ver_keys) + 1)
    tasks_ver = [t for t in use_tasks if any(d.get("verified") for d in results[t].get("candidates", []))]
    sens = sum(output_eval(cands(results[per_out[k]["task"]]), int(k.rsplit("_", 1)[1]),
                           sol[per_out[k]["task"]][int(k.rsplit("_", 1)[1])],
                           nvarc[per_out[k]["task"]][int(k.rsplit("_", 1)[1])], per_out[k]["votes"],
                           p_ver=jeffreys)["deploy"] for k in use_keys)
    # literal-count guard (plan 1.7 a): does > 14.5 literals separate verified-right from verified-wrong programs?
    lit_right, lit_wrong = [], []
    for k in ver_keys:
        t, idx = per_out[k]["task"], int(k.rsplit("_", 1)[1])
        for d in results[t].get("candidates", []):
            if d.get("verified") and idx < len(d.get("test_grids") or []):
                (lit_right if d["test_grids"][idx] == sol[t][idx] else lit_wrong).append(d.get("literals", -1))
    per_iter = []
    for i in range(1, H.R_MAX_ITERS + 1):
        reach = [t for t in use_tasks if any(it.get("iteration") == i and not it.get("skipped")
                                             for it in results[t].get("iters", []))]
        ver_at = [t for t in use_tasks if any(d.get("verified") and d.get("iteration") == i
                                              for d in results[t].get("candidates", []))]
        per_iter.append({"iteration": i, "tasks_reaching": len(reach), "tasks_verified_here": len(ver_at),
                         "outputs_first_deploy_correct_here": sum(1 for k in use_keys
                                                                  if per_out[k]["first_iteration_deploy"] == i),
                         "conditional_verify_rate": round(len(ver_at) / len(reach), 3) if reach else None})
    modes = collections.Counter(it.get("mode") for t in use_tasks for it in results[t].get("iters", []) if it.get("mode"))
    sandbox_kinds = collections.Counter(it.get("sandbox") for t in use_tasks for it in results[t].get("iters", [])
                                        if it.get("sandbox"))
    out = {
        "complete": complete, "tasks_scored": len(use_tasks), "outputs_scored": len(use_keys),
        "missing_tasks": missing, "failed_tasks": failed_tasks, "incomplete_tasks": incomplete,
        "nvarc_right_on_scored_outputs": nv_bad,
        "buckets": buckets,
        "precision": precision, "verified_outputs": len(ver_keys), "verified_outputs_right": n_ver_right,
        "precision_jeffreys": round(jeffreys, 4), "tasks_with_verified_program": len(tasks_ver),
        "H_deploy_with_measured_precision": sens,
        "displacement_per_verified_output": (None if precision is None else
                                             {t: round((1 - precision) * A2_ONLY[t], 4) for t in (1, 2, 3, 4)}),
        "literals": {"verified_right": lit_right, "verified_wrong": lit_wrong,
                     "rule_gt_14_5": {"right_flagged": sum(x > 14.5 for x in lit_right),
                                      "wrong_flagged": sum(x > 14.5 for x in lit_wrong)}},
        "per_iteration": per_iter, "iteration_modes": dict(modes), "sandbox_kinds": dict(sandbox_kinds),
        "iteration_errors": sum(per_task[t]["errors"] for t in use_tasks),
        "sandbox_crashes": sum(per_task[t]["sandbox_crashes"] for t in use_tasks),
        "det_per_verified_solve": (round(buckets["all"]["det"] / n_ver_right) if n_ver_right else None),
        "pairing": pairing_sensitivity(results, sol, nvarc, votes),
        "per_output": per_out, "per_task": per_task,
    }
    out["verdict"] = g1_verdict(out)
    if a.replay:
        out["replay"] = score_replay(a.replay, use_keys, use_tasks, per_task, base, sol, nvarc, votes, code_tasks)
    if a.metrics:
        out["engine"] = metrics_summary(a.metrics, a.full_load)
    return out


def pairing_sensitivity(results, sol, nvarc, votes) -> dict:
    res = {}
    for k_int, k_seen in G2C_KEY_SEEN.items():
        t, i = k_seen.rsplit("_", 1)
        i = int(i)
        if t not in results:
            continue
        e = output_eval(cands(results[t]), i, sol[t][i], nvarc[t][i], int(votes[k_seen]["top_votes"]))
        res[k_int] = {"g2c_actually_saw": k_seen, "harness_top2_on_that_input": e["top2"],
                      "deploy_on_that_input": e["deploy"],
                      "nvarc_right_on_that_input": sol[t][i] in (nvarc[t][i]["attempt_1"], nvarc[t][i]["attempt_2"])}
    return res


# ============================================================================ the pre-registered verdict
def g1_verdict(m: dict, rules: dict = G1_RULES) -> dict:
    """Machine-checkable G1. m is score()'s output (or any dict with the same fields). Returns g1 in
    {KILL, MARGINAL, HYBRID-GO, GOLD-ALIVE, INCOMPLETE}, the separate v8 code-bucket decision, every check with its
    value and threshold, and the actions the plan attaches to the outcome."""
    checks = []

    def chk(group, name, value, op, thr):
        ok = value is not None and {">=": value >= thr if value is not None else False,
                                    "<=": value <= thr if value is not None else False,
                                    "<": value < thr if value is not None else False,
                                    "==": value == thr}[op]
        checks.append({"group": group, "check": name, "value": value, "op": op, "threshold": thr, "pass": bool(ok)})
        return bool(ok)

    al, cb = m["buckets"]["all"], m["buckets"]["code"]
    if not m.get("complete") or al["outputs"] != rules["n_outputs"] or al["tasks"] != rules["n_tasks"]:
        return {"g1": "INCOMPLETE", "v8_code_route": None, "track": "undecided", "checks": checks,
                "reason": "%d/%d tasks, %d/%d outputs scored: thresholds are absolute counts on the full set"
                          % (al["tasks"], rules["n_tasks"], al["outputs"], rules["n_outputs"]),
                "actions": ["finish the run (--resume), then score again"]}
    lost = m["sandbox_crashes"]
    prec = m["precision"]
    gold = all([chk("GOLD-ALIVE", "H_deploy within 75K tokens/task", al["H_deploy_75k"], ">=", rules["gold_h"]),
                chk("GOLD-ALIVE", "generated tokens counted at <= 75K/task", al["gen_75k"], "<=", rules["gold_max_gen"]),
                chk("GOLD-ALIVE", "verified precision", prec, ">=", rules["gold_precision"]),
                chk("GOLD-ALIVE", "sandbox results lost", lost, "==", 0)])
    go = all([chk("HYBRID-GO", "rho (H_deploy per DET vs G2c)", al["rho"], ">=", rules["go_rho"]),
              chk("HYBRID-GO", "rho 80% bootstrap lower bound", al["rho_lb80"], ">=", rules["go_rho_lb80"]),
              chk("HYBRID-GO", "H_deploy", al["H_deploy"], ">=", rules["go_h"]),
              chk("HYBRID-GO", "verified precision", prec, ">=", rules["go_precision"]),
              chk("HYBRID-GO", "sandbox results lost", lost, "==", 0)])
    kill_rho = chk("KILL", "rho < kill_rho", al["rho"], "<", rules["kill_rho"])
    kill_h = chk("KILL", "H_deploy <= kill_h_max", al["H_deploy"], "<=", rules["kill_h_max"])
    ship = [b for b in ("code", "direct") if m["buckets"][b]["rho"] >= rules["marginal_bucket_rho"]]
    code_ok = (chk("MARGINAL", "code-routed H_deploy (of %d)" % cb["outputs"], cb["H_deploy"], ">=",
                   rules["marginal_code_h"])
               & chk("MARGINAL", "code-routed generated tokens", cb["gen"], "<=", rules["marginal_code_max_gen"]))
    for b in ("code", "direct"):
        chk("MARGINAL", "%s bucket rho" % b, m["buckets"][b]["rho"], ">=", rules["marginal_bucket_rho"])
    if gold:
        g1 = "GOLD-ALIVE"
    elif go:
        g1 = "HYBRID-GO"
    elif kill_rho or kill_h:
        g1 = "KILL"
    elif ship and code_ok:
        g1 = "MARGINAL"
    else:
        g1 = "KILL"
    v8 = all([chk("v8 code route", "code-bucket rho_it1", cb["rho_it1"], ">=", rules["v8_code_rho_it1"]),
              chk("v8 code route", "code-bucket rho_it1 80% lower bound", cb["rho_it1_lb80"], ">=",
                  rules["v8_code_rho_it1_lb80"]),
              chk("v8 code route", "sandbox results lost", lost, "==", 0)])
    actions = {
        "GOLD-ALIVE": ["build v8 (C1) and plan C4/near-pure for v9/v10",
                       "run EXP-1b: 20 NVARC-solved eval2 tasks; pass = >= 18/20 outputs at a mean <= 25K tokens/task"],
        "HYBRID-GO": ["build v8 (C1); choose C2/C3 for v9 from the plan 3.4 table",
                      "EXP-2 (Mode A) on the rental if the calendar allows"],
        "MARGINAL": ["ship code only for buckets %s" % ship],
        "KILL": ["the gold track ends; return to the addendum plan (A1 etc.)"],
    }[g1]
    if g1 == "KILL" and v8:
        actions = ["overall KILL, but the code bucket clears the v8 bar (C3.2): v8 = v7 + Mode R on code-routed "
                   "tasks only, C1 (T420); no C2-C4"]
    if v8 and g1 != "KILL":
        actions.append("v8 routes code-routed tasks to Mode R chains (code-bucket rho_it1 clears the bar)")
    if any(x is not None and x > 0 for x in (m.get("displacement_per_verified_output") or {}).values()):
        actions.append("before letting code grids displace NVARC attempts at tiers 2-4, run EXP-1b on NVARC-solved "
                       "outputs (C3.6)")
    return {"g1": g1, "v8_code_route": v8, "track": "stop" if (g1 == "KILL" and not v8) else "continue",
            "ship_buckets": ship if g1 == "MARGINAL" else None, "checks": checks, "actions": actions,
            "rules": rules}


# ============================================================================ phase B and engine metrics
def score_replay(path, use_keys, use_tasks, per_task, base, sol, nvarc, votes, code_tasks) -> dict:
    recs = [r for r in H.read_jsonl(path) if r.get("type") == "replay"]
    by = collections.defaultdict(dict)
    for r in recs:
        by[r["cap"]][r["task"]] = r
    table = {}
    for T in sorted(by):
        rows = {}
        for b in ("all", "code", "direct"):
            tasks_ = [t for t in use_tasks if b == "all" or (t in code_tasks) == (b == "code")]
            keys_ = [k for k in use_keys if base["outputs"][k]["task"] in tasks_]
            h1 = h2 = hd = 0
            det = gen = 0.0
            errors = 0
            for t in tasks_:
                r = by[T].get(t)
                if r is None or r.get("error"):
                    errors += 1
                    continue
                det += r.get("det", 0)
                gen += r.get("tokens", 0)
                cl = [H.cand_from_record(r["candidate"])] if r.get("candidate") else []
                for k in keys_:
                    if base["outputs"][k]["task"] != t:
                        continue
                    idx = int(k.rsplit("_", 1)[1])
                    e = output_eval(cl, idx, sol[t][idx], nvarc[t][idx], int(votes[k]["top_votes"]))
                    h1 += e["top1"]
                    h2 += e["top2"]
                    hd += e["deploy"]
            bc = sum(base["outputs"][k]["correct"] for k in keys_)
            bd = sum(per_task[t]["base_det"] for t in tasks_)
            rows[b] = {"H_at1": h1, "H_at2": h2, "H_deploy": hd, "gen": gen, "det": round(det),
                       "rho_it1": rho_value(hd, det, bc, bd), "errors": errors,
                       "verified": sum(1 for t in tasks_ if ((by[T].get(t) or {}).get("candidate") or {}).get("verified"))}
        table[T] = {"equiv_think_cap": T - H.R_CODE_CAP, **rows}
    return table


def metrics_summary(path: str, full_load: int) -> dict:
    s = [r for r in H.read_jsonl(path) if r.get("ok")]

    def total(m, name):
        return sum(v for k, v in m.items() if k.split("{", 1)[0] == name)
    pts = [(r["t"], total(r["m"], "vllm:generation_tokens_total"), total(r["m"], "vllm:prompt_tokens_total"),
            total(r["m"], "vllm:num_requests_running"), total(r["m"], "vllm:num_requests_waiting"),
            max([v for k, v in r["m"].items() if "cache_usage_perc" in k] or [0.0]),
            total(r["m"], "vllm:num_preemptions_total")) for r in s]
    if len(pts) < 2:
        return {"samples": len(pts)}
    full, allr = [], []
    for (t0, g0, p0, run0, *_), (t1, g1, p1, run1, *_) in zip(pts, pts[1:]):
        if t1 <= t0 or g1 < g0:
            continue
        rate = (g1 - g0) / (t1 - t0)
        allr.append(rate)
        if min(run0, run1) >= full_load:
            full.append(rate)
    span = pts[-1][0] - pts[0][0]
    return {"samples": len(pts), "span_min": round(span / 60, 1),
            "gen_tok_s_mean": round((pts[-1][1] - pts[0][1]) / span, 1) if span > 0 else None,
            "prompt_tok_s_mean": round((pts[-1][2] - pts[0][2]) / span, 1) if span > 0 else None,
            "gen_tok_s_full_load": round(statistics.mean(full), 1) if full else None,
            "full_load_intervals": len(full), "full_load_running": full_load,
            "max_running": max(p[3] for p in pts), "max_waiting": max(p[4] for p in pts),
            "max_kv_cache_usage": max(p[5] for p in pts), "preemptions": pts[-1][6] - pts[0][6],
            "reference": "G1/G2 rental full-load 389-400 tok/s; Kaggle 340-372"}


# ============================================================================ report
def _f(x, nd=2):
    if x is None:
        return "-"
    if isinstance(x, float) and math.isinf(x):
        return "inf"
    return ("%." + str(nd) + "f") % x if isinstance(x, float) else str(x)


def report(s: dict) -> str:
    L = []
    al = s["buckets"]["all"]
    L.append("EXP-1 score: %d/%d tasks, %d/%d outputs%s" % (s["tasks_scored"], G1_RULES["n_tasks"],
                                                           s["outputs_scored"], G1_RULES["n_outputs"],
                                                           "" if s["complete"] else "  (PARTIAL, paired subset)"))
    L.append("%-8s %6s %5s %5s %8s %10s %10s %10s %6s %6s %6s %7s %7s" % (
        "bucket", "outs", "H@1", "H@2", "H_dep", "gen", "DET_H", "base DET", "base", "rho", "lb80", "rho_it1",
        "it1lb80"))
    for b in ("all", "code", "direct"):
        x = s["buckets"][b]
        L.append("%-8s %6d %5d %5d %8d %10.0f %10.0f %10.0f %6d %6s %6s %7s %7s" % (
            b, x["outputs"], x["H_at1"], x["H_at2"], x["H_deploy"], x["gen"], x["det"], x["base_det"],
            x["base_correct"], _f(x["rho"]), _f(x["rho_lb80"]), _f(x["rho_it1"]), _f(x["rho_it1_lb80"])))
    L.append("H_deploy iteration 1 only %d; within 75K tokens/task %d; with measured precision as prior %d"
             % (al["H_deploy_it1"], al["H_deploy_75k"], s["H_deploy_with_measured_precision"]))
    L.append("verified precision %s (%d/%d outputs; Jeffreys %.3f); tasks with a verified program %d"
             % (_f(s["precision"], 3), s["verified_outputs_right"], s["verified_outputs"], s["precision_jeffreys"],
                s["tasks_with_verified_program"]))
    L.append("iterations: %s | modes %s | sandbox %s | iteration errors %d | sandbox crashes %d" % (
        ", ".join("it%d %d reach/%d ver" % (p["iteration"], p["tasks_reaching"], p["tasks_verified_here"])
                  for p in s["per_iteration"]), s["iteration_modes"], s["sandbox_kinds"], s["iteration_errors"],
        s["sandbox_crashes"]))
    if s["nvarc_right_on_scored_outputs"]:
        L.append("WARNING: NVARC is right on %s (should be none of the 48)" % s["nvarc_right_on_scored_outputs"])
    for k, v in s["pairing"].items():
        L.append("pairing %s: G2c saw %s; harness top-2 there %s, deploy %s (NVARC right there: %s)"
                 % (k, v["g2c_actually_saw"], v["harness_top2_on_that_input"], v["deploy_on_that_input"],
                    v["nvarc_right_on_that_input"]))
    if "replay" in s:
        L.append("phase B (iteration-1 truncation at T tokens = think cap T-6144):")
        for T, r in s["replay"].items():
            L.append("  T=%5s cap=%5s  all: H@2 %2d H_dep %2d DET %8s rho_it1 %5s | code: H_dep %2d rho_it1 %5s | "
                     "errors %d" % (T, r["equiv_think_cap"], r["all"]["H_at2"], r["all"]["H_deploy"], r["all"]["det"],
                                    _f(r["all"]["rho_it1"]), r["code"]["H_deploy"], _f(r["code"]["rho_it1"]),
                                    r["all"]["errors"]))
    if "engine" in s:
        e = s["engine"]
        L.append("engine: %s" % json.dumps({k: v for k, v in e.items() if k != "reference"}))
    v = s["verdict"]
    L.append("")
    L.append("G1 VERDICT: %s | v8 code route: %s | track: %s" % (v["g1"], v["v8_code_route"], v["track"]))
    for c in v["checks"]:
        L.append("  %-4s [%s] %s = %s %s %s" % ("ok" if c["pass"] else "no", c["group"], c["check"], _f(c["value"], 3),
                                                c["op"], c["threshold"]))
    for x in v["actions"]:
        L.append("  -> " + x)
    return "\n".join(L)


def _json_safe(x):
    if isinstance(x, float) and (math.isinf(x) or math.isnan(x)):
        return "inf" if x > 0 else ("-inf" if x < 0 else "nan")
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return x


def main():
    ap = argparse.ArgumentParser(description="EXP-1 scoring and the pre-registered G1 verdict")
    ap.add_argument("--build-baseline", action="store_true")
    ap.add_argument("--g2c-traces")
    ap.add_argument("--results", nargs="+")
    ap.add_argument("--include-pilot", action="store_true", help="also use records written by --pilot runs")
    ap.add_argument("--challenges")
    ap.add_argument("--solutions")
    ap.add_argument("--nvarc", help="rehearsal/nvarc_submission.json")
    ap.add_argument("--votes", help="qwen38/route_feats_eval2.json")
    ap.add_argument("--baseline", default=os.path.join(HERE, "g2c_baseline_per_output.json"))
    ap.add_argument("--code-tasks", default=os.path.join(HERE, "meas_g2c_tasks_routed_code.txt"))
    ap.add_argument("--replay")
    ap.add_argument("--metrics")
    ap.add_argument("--full-load", type=int, default=20, help="running requests that count as full occupancy")
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--boot", type=int, default=BOOT_N)
    ap.add_argument("--seed", type=int, default=BOOT_SEED)
    ap.add_argument("--out", default="exp1_score.json")
    a = ap.parse_args()
    if a.build_baseline:
        b = build_baseline(a.g2c_traces, a.code_tasks)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(b, f, indent=1, sort_keys=True)
        print(json.dumps(b["totals"], indent=1))
        return 0
    for need in ("results", "challenges", "solutions", "nvarc", "votes"):
        if not getattr(a, need):
            ap.error("--%s is required" % need.replace("_", "-"))
    s = score(a)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(_json_safe(s), f, indent=1)
    print(report(s))
    print("\nwritten:", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
