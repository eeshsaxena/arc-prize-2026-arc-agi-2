"""Package arm candidate dumps into a Kaggle ARC-AGI-2 submission.json.

Final mile: read the Qwen arm dumps (+ optional TRM votes.json), run the
ensemble select_two per test to pick attempt_1 / attempt_2, and emit a COMPLETE
submission covering EVERY test input of EVERY task in the challenges file.
Kaggle requires a prediction for all tests, so any test with no model candidate
gets a safe non-trivial default (identity of the test input, plus a
most-common-train-output-shape fallback) rather than being left blank.

Format (ARC Prize):
  { "<task_id>": [ {"attempt_1": [[...]], "attempt_2": [[...]]}, ...per test ] }

Usage:
  python -m tools.make_submission --challenges <challenges.json> \
      --qwen <qwen_dump_dir> [--trm-votes <votes.json>] --out submission.json
Works with Qwen-only (TRM optional). This is the exact selection the Kaggle
notebook runs after both arms produce dumps.
"""
from __future__ import annotations
import argparse, json
from collections import Counter
import numpy as np
from arc.candidates import load_qwen_dump, load_trm_votes_json, merge_pools
from arc.ensemble import select_two


def _fallback_grids(task, tidx):
    ti = np.array(task["test"][tidx]["input"], dtype=np.int8)
    a1 = ti.tolist()                      # identity guess
    outs = [np.array(p["output"], dtype=np.int8) for p in task["train"]]
    if outs:
        shp = Counter(o.shape for o in outs).most_common(1)[0][0]
        col = Counter(np.concatenate([o.flatten() for o in outs]).tolist()).most_common(1)[0][0]
        a2 = np.full(shp, col, dtype=np.int8).tolist()
    else:
        a2 = [[0]]
    return a1, a2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--challenges", required=True)
    ap.add_argument("--qwen", help="Qwen bz2 dump dir")
    ap.add_argument("--trm-votes", help="TRM evaluator votes.json")
    ap.add_argument("--trm-mode", choices=["gapfill", "merge"], default="gapfill",
                    help="gapfill (safe): TRM only fills tests Qwen left blank, "
                         "so it can never regress below Qwen-only. merge: full "
                         "cross-arm select_two on every test (use only when TRM "
                         "is strong enough to compete, else a weak arm displaces "
                         "Qwen's correct picks).")
    ap.add_argument("--out", default="submission.json")
    args = ap.parse_args()

    challenges = json.loads(open(args.challenges).read())
    qwen_pool = load_qwen_dump(args.qwen) if args.qwen else {}
    trm_pool = load_trm_votes_json(args.trm_votes) if args.trm_votes else {}
    if args.trm_mode == "merge":
        pool = merge_pools(qwen_pool, trm_pool)
    else:  # gapfill: Qwen where it has candidates, TRM only for Qwen-blank tests
        pool = dict(trm_pool)
        pool.update(qwen_pool)   # Qwen overrides TRM on shared keys

    submission = {}
    n_tests = n_model = n_default = 0
    for tid, task in challenges.items():
        train = [(np.array(p["input"], np.int8), np.array(p["output"], np.int8))
                 for p in task["train"]]
        per_test = []
        for tidx in range(len(task["test"])):
            n_tests += 1
            x_test = np.array(task["test"][tidx]["input"], np.int8)
            cands = pool.get(f"{tid}_{tidx}", [])
            atts = select_two(cands, train, x_test) if cands else []
            if atts:
                n_model += 1
                a1 = atts[0].tolist()
                a2 = atts[1].tolist() if len(atts) > 1 else atts[0].tolist()
            else:
                n_default += 1
                a1, a2 = _fallback_grids(task, tidx)
            per_test.append({"attempt_1": a1, "attempt_2": a2})
        submission[tid] = per_test

    with open(args.out, "w") as f:
        json.dump(submission, f)
    print(f"wrote {args.out}: {len(submission)} tasks, {n_tests} tests "
          f"({n_model} from model, {n_default} default-filled)")


if __name__ == "__main__":
    main()
