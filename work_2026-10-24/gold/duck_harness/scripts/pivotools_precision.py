"""Train-pass precision of the pivotools GPT-OSS-120B REPL harness (static data analysis only).

For every run whose final solution passed all train pairs (score.json all 1), download that run's
submission.json (attempt_1 = the program's test outputs) and compare with the public-eval solutions.
Also summarizes output tokens, cumulative input tokens and max context for all runs.

Usage: python -I pivotools_precision.py <runs_json> <solutions_json> <out_json> [model_subdir]
"""
import json
import statistics
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
UA = {"User-Agent": "Mozilla/5.0"}
BASE = "https://huggingface.co/datasets/arcagi2/arcagi2-agentic-coding-publication/resolve/main/"


def get(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


def main():
    runs = json.load(open(sys.argv[1], encoding="utf-8"))
    sols = json.load(open(sys.argv[2], encoding="utf-8"))
    sub = sys.argv[4] if len(sys.argv) > 4 else "gpt_oss_120b_high"
    prefix = "interleaved_thinking_vs_plain_cot/%s/interleaved_thinking/" % sub
    out_tok, in_tok, ctx, dur = [], [], [], []
    n_score, n_pass = 0, 0
    per_puzzle = {}
    detail = []
    for r in runs:
        tc = r.get("token_consumption") or {}
        if tc:
            out_tok.append(tc.get("output", 0))
            in_tok.append(tc.get("input", 0))
        if r.get("max_context"):
            ctx.append(r["max_context"].get("max_context", 0))
        md = r.get("metadata") or {}
        if md.get("duration_seconds"):
            dur.append(md["duration_seconds"])
        pid = md.get("puzzle_id")
        sc = r.get("score")
        passed = bool(sc) and all(s == 1 for s in sc)
        if sc is not None:
            n_score += 1
        rec = {"run": r["run"], "puzzle": pid, "train_pass": passed, "test_correct": None,
               "output_tokens": tc.get("output"), "input_tokens": tc.get("input")}
        if passed and pid in sols:
            n_pass += 1
            try:
                s = json.loads(get(BASE + prefix + r["run"] + "/submission.json"))
                att = s[pid]
                gold = sols[pid]
                ok = [a.get("attempt_1") == g for a, g in zip(att, gold)]
                rec["test_correct"] = sum(ok) / len(gold)
            except Exception as exc:
                rec["error"] = str(exc)[:200]
        detail.append(rec)
        per_puzzle.setdefault(pid, []).append(rec)
    verified = [d for d in detail if d["train_pass"] and d["test_correct"] is not None]
    prec_full = sum(1 for d in verified if d["test_correct"] == 1.0)
    prec_frac = sum(d["test_correct"] for d in verified)
    summary = {
        "runs": len(runs),
        "runs_with_score_json": n_score,
        "runs_train_pass": n_pass,
        "verified_checked": len(verified),
        "verified_all_tests_correct": prec_full,
        "precision_all_tests": prec_full / max(1, len(verified)),
        "precision_fractional": prec_frac / max(1, len(verified)),
        "puzzles": len(per_puzzle),
        "output_tokens_median_p90_max": [q(out_tok, .5), q(out_tok, .9), max(out_tok) if out_tok else None],
        "output_tokens_mean": statistics.mean(out_tok) if out_tok else None,
        "input_tokens_median_p90": [q(in_tok, .5), q(in_tok, .9)],
        "input_over_output_median": q([i / max(1, o) for i, o in zip(in_tok, out_tok)], .5),
        "max_context_median_p90_max": [q(ctx, .5), q(ctx, .9), max(ctx) if ctx else None],
        "duration_s_median_p90": [q(dur, .5), q(dur, .9)],
    }
    json.dump({"summary": summary, "detail": detail}, open(sys.argv[3], "w", encoding="utf-8"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
