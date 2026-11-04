"""Combined Qwen+TRM ensemble scoring — the reproduction payoff + the edge test.

Both arms normalise to the same key convention ("<task_id>_<test_idx>"):
  Qwen  via arc.candidates.load_qwen_dump  (bz2 per-subkey dumps)
  TRM   via arc.candidates.load_trm_votes_json  (evaluator votes.json)
so merge_pools + select_two just works.

Reports, on the eval2 solutions:
  qwen_only     select_two on Qwen pool
  trm_only      select_two on TRM pool          (if --trm-votes given)
  combined_naive  select_two with the diversity+invariant terms OFF
                  (penalty_scale=0, agree_bonus=0) -> top-2 by z-score only
  combined_full   select_two with them ON (defaults)

combined_full - combined_naive isolates the VALUE of our cross-arm diversity +
structural-invariant prior on true multi-arm data — the whole thesis. On
single-arm data they are equal by construction (single-source fallback).

Usage:
  python -m tools.score_combined --qwen scratch-qwen/out \
      --trm-votes scratch-trm/eval/evaluator_ARCPuzzleEvaluator_step_4000/votes.json \
      --challenges <eval2_challenges.json> --solutions <eval2_solutions.json>
--trm-votes is optional; without it you get the Qwen-only baseline.
"""
from __future__ import annotations
import argparse, json, os
import numpy as np
from arc.candidates import load_qwen_dump, load_trm_votes_json, merge_pools
from arc.ensemble import select_two


def _score(pool, challenges, solutions, **stwo_kw):
    """-> (solved_tests, attempted_tests, per_puzzle_weighted, n_puzzles)."""
    ntests = {}
    for key in pool:
        tid = key.rsplit("_", 1)[0]
        ntests[tid] = ntests.get(tid, 0) + 1
    solved = attempted = 0
    pw = 0.0
    for key, cands in pool.items():
        tid, tidx = key.rsplit("_", 1)
        tidx = int(tidx)
        if tid not in challenges:
            continue
        task = challenges[tid]
        train = [(np.array(p["input"], np.int8), np.array(p["output"], np.int8))
                 for p in task["train"]]
        x_test = np.array(task["test"][tidx]["input"], np.int8)
        sol = np.array(solutions[tid][tidx], np.int8)
        atts = select_two(cands, train, x_test, **stwo_kw)
        attempted += 1
        if any(a.shape == sol.shape and np.array_equal(a, sol) for a in atts):
            solved += 1
            pw += 1.0 / max(ntests[tid], 1)
    return solved, attempted, pw, len(ntests)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen", required=True)
    ap.add_argument("--trm-votes", default=None)
    ap.add_argument("--challenges", required=True)
    ap.add_argument("--solutions", required=True)
    args = ap.parse_args()

    challenges = json.load(open(args.challenges))
    solutions = json.load(open(args.solutions))
    qwen = load_qwen_dump(args.qwen)
    trm = (load_trm_votes_json(args.trm_votes)
           if args.trm_votes and os.path.exists(args.trm_votes) else {})

    rows = [("qwen_only", qwen, {})]
    if trm:
        combined = merge_pools(qwen, trm)
        rows += [
            ("trm_only", trm, {}),
            ("combined_naive", combined, dict(penalty_scale=0.0, agree_bonus=0.0)),
            ("combined_full", combined, {}),
        ]
    else:
        print("(no TRM votes yet -> Qwen-only baseline)")

    print(f"\n{'variant':<16}{'tests':>14}{'per-puzzle-wt':>16}")
    for name, pool, kw in rows:
        s, a, pw, npz = _score(pool, challenges, solutions, **kw)
        print(f"{name:<16}{s:>4}/{a:<4}({100*s/max(a,1):>4.1f}%){pw:>8.2f}/{npz:<3}"
              f"({100*pw/max(npz,1):>4.1f}%)")

    n_over = len(set(qwen) & set(trm)) if trm else 0
    if trm:
        print(f"\noverlap: {n_over} tests have BOTH arms | "
              f"qwen-only tests {len(set(qwen)-set(trm))} | "
              f"trm-only tests {len(set(trm)-set(qwen))}")


if __name__ == "__main__":
    main()
