"""EXP-2 readout: cache-aware DET + the pre-registered gates of EXP2_PREREG.md.

DET_A = generated + 0.17 x (prompt_tokens - cached_tokens) per task, cached from the requests log
(usage.prompt_tokens_details.cached_tokens). Writes a results copy whose prompt_tokens are the uncached ones and
scores it with exp1_score.py (unchanged), then applies the EXP-2 gates.

  python -I exp2_cacheaware.py --results exp2_A.jsonl --requests exp2_requests.jsonl --out-dir DIR [--allow-partial]
"""
import argparse
import collections
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--requests", required=True)
    ap.add_argument("--metrics")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args()

    recs = [d for d in load_jsonl(a.results) if d.get("type") == "task"]
    last = {d["task"]: d for d in recs}                       # a --resume rerun supersedes earlier records
    allreq = load_jsonl(a.requests)
    per, refused = collections.defaultdict(list), collections.Counter()
    for r in allreq:
        if r.get("status") == "ok":
            per[r["task"]].append(r)
        elif "leaves no room" in (r.get("error") or ""):   # the window ran out (turn, force_act or final request)
            refused[(r.get("run"), r.get("task"))] += 1

    rows, tot = {}, collections.Counter()
    hit2_p = hit2_c = 0
    for t, d in last.items():
        rr = sorted((r for r in per[t] if r.get("run") == d.get("run")), key=lambda r: r["ts"])
        p = sum(r.get("usage_prompt_tokens") or 0 for r in rr)
        c = sum(r.get("usage_cached_tokens") or 0 for r in rr)
        for r in rr[1:]:                                       # prefix-cache hit rate from turn 2
            hit2_p += r.get("usage_prompt_tokens") or 0
            hit2_c += r.get("usage_cached_tokens") or 0
        log = d.get("log") or []
        turns = sum(1 for x in log if re.match(r"turn \d+:", x))
        no_call = sum(1 for x in log if x.endswith("no tool call"))
        # a request refused for context length (turn, force_act or final; the last two leave no task-log line) is the
        # 81.9K window running out, not a garbage response
        n_ref = refused[(d.get("run"), t)]
        err = d.get("errors", 0)
        rows[t] = {"prompt": p, "cached": c, "rec_prompt": d.get("prompt_tokens", 0), "turns": turns,
                   "no_call": no_call, "errors": err, "overflow": n_ref}
        tot.update(prompt=p, cached=c, rec_prompt=d.get("prompt_tokens", 0), turns=turns, no_call=no_call,
                   errors=max(0, err - n_ref), overflow_errors=min(err, n_ref), overflow_tasks=int(n_ref > 0),
                   gen=d.get("tokens", 0))

    os.makedirs(a.out_dir, exist_ok=True)
    ca_path = os.path.join(a.out_dir, "exp2_A_cacheaware.jsonl")
    with open(ca_path, "w", encoding="utf-8") as f:
        for d in load_jsonl(a.results):
            if d.get("type") == "task" and d["task"] in rows:
                d = dict(d)
                d["prompt_tokens"] = max(0, d.get("prompt_tokens", 0) - rows[d["task"]]["cached"])
            f.write(json.dumps(d) + "\n")

    K = HERE
    cmd = [sys.executable, "-I", os.path.join(K, "exp1_score.py"), "--results", ca_path,
           "--challenges", os.path.join(K, "ev2_ch.json"), "--solutions", os.path.join(K, "ev2_sol.json"),
           "--nvarc", os.path.join(K, "nvarc_submission.json"), "--votes", os.path.join(K, "route_feats_eval2.json"),
           "--baseline", os.path.join(K, "g2c_baseline_per_output.json"),
           "--code-tasks", os.path.join(K, "meas_g2c_tasks_routed_code.txt"),
           "--out", os.path.join(a.out_dir, "exp2_score_cacheaware.json")]
    if a.metrics:
        cmd += ["--metrics", a.metrics]
    if a.allow_partial:
        cmd.append("--allow-partial")
    p = subprocess.run(cmd, capture_output=True, text=True)
    txt = p.stdout + p.stderr
    with open(os.path.join(a.out_dir, "exp2_score_cacheaware.txt"), "w", encoding="utf-8") as f:
        f.write(txt)
    if p.returncode != 0:
        print(txt)
        return p.returncode
    s = json.load(open(os.path.join(a.out_dir, "exp2_score_cacheaware.json"), encoding="utf-8"))
    al = s["buckets"]["all"]
    hit2 = hit2_c / hit2_p if hit2_p else 0.0
    fmt_err = tot["no_call"] / tot["turns"] if tot["turns"] else 0.0
    prec = s["precision"]
    print("EXP-2 cache-aware: %d tasks, %d outputs (complete %s)" % (s["tasks_scored"], s["outputs_scored"],
                                                                      s["complete"]))
    print("gen %d | prompt %d (record %d) | cached %d (%.1f%%) | turn>=2 hit %.1f%% | turns %d, no-tool-call %d "
          "(%.1f%%) | gen errors %d + context overflow %d (%d tasks)" % (
              tot["gen"], tot["prompt"], tot["rec_prompt"], tot["cached"], 100 * tot["cached"] / max(tot["prompt"], 1),
              100 * hit2, tot["turns"], tot["no_call"], 100 * fmt_err, tot["errors"], tot["overflow_errors"],
              tot["overflow_tasks"]))
    f2 = lambda v: "-" if v is None else "%.2f" % v  # noqa: E731
    for b in ("all", "code", "direct"):
        x = s["buckets"][b]
        if not x["outputs"]:
            continue
        print("  %-6s outs %2d H@2 %2d H_dep %2d | DET_A %9.0f vs base DET %9.0f (base H %2d) | rho_A %s "
              "lb80 %s" % (b, x["outputs"], x["H_at2"], x["H_deploy"], x["det"], x["base_det"],
                           x["base_correct"], f2(x["rho"]), f2(x["rho_lb80"])))
    print("  verified precision %s (%d/%d outputs); tasks with a verified program %d" % (
        None if prec is None else round(prec, 3), s["verified_outputs_right"], s["verified_outputs"],
        s["tasks_with_verified_program"]))
    gates = [("H_deploy_A >= 18/48", al["H_deploy"] >= 18, al["H_deploy"]),
             ("rho_A >= 1.25 (cache-aware)", al["rho"] >= 1.25, round(al["rho"], 3)),
             ("verified precision >= 0.6", prec is not None and prec >= 0.6, prec),
             ("unrecovered garbage = 0", tot["errors"] == 0, tot["errors"]),
             ("prefix-cache hit rate from turn 2 >= 60%", hit2 >= 0.60, round(hit2, 3))]
    for name, ok, v in gates:
        print("  %-4s %s = %s" % ("ok" if ok else "no", name, v))
    if not s["complete"]:
        print("EXP-2 VERDICT: PARTIAL (paired subset; rho vs the same outputs' baseline)")
    else:
        print("EXP-2 VERDICT: %s" % ("CONTINUE -> build v8-A" if all(g[1] for g in gates) else
                                     "STOP the gold track -> MEAS-1 / L4 FP8 tuning"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
