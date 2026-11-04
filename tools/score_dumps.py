"""Score arm candidate dumps against the eval2 solutions.

Ties the pipeline's last mile together: load per-test candidate pools (Qwen
bz2 dumps and/or TRM submission.json), run the ensemble `select_two` to pick 2
attempts per test, and measure exact-match accuracy vs the public solutions.

Usage:
  python -m tools.score_dumps --qwen <dumps_dir> \
      --challenges <eval2_challenges.json> --solutions <eval2_solutions.json>
Partial dumps are fine — it scores whatever tests are present.
"""
from __future__ import annotations
import argparse, json
import numpy as np
from arc.candidates import load_qwen_dump
from arc.ensemble import select_two


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen", help="dir of Qwen bz2 dumps")
    ap.add_argument("--challenges", required=True)
    ap.add_argument("--solutions", required=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    challenges = json.loads(open(args.challenges).read())
    solutions = json.loads(open(args.solutions).read())
    pool = load_qwen_dump(args.qwen) if args.qwen else {}

    solved = attempted = 0
    per_task_solved = set()
    for key, cands in sorted(pool.items()):
        taskid, tidx = key.rsplit("_", 1)
        tidx = int(tidx)
        if taskid not in challenges:
            continue
        task = challenges[taskid]
        train = [(np.array(p["input"], dtype=np.int8), np.array(p["output"], dtype=np.int8))
                 for p in task["train"]]
        x_test = np.array(task["test"][tidx]["input"], dtype=np.int8)
        sol = np.array(solutions[taskid][tidx], dtype=np.int8)
        attempts = select_two(cands, train, x_test)
        attempted += 1
        hit = any(a.shape == sol.shape and np.array_equal(a, sol) for a in attempts)
        if hit:
            solved += 1
            per_task_solved.add(taskid)
        if args.verbose:
            print(f"{key}: {len(cands)} cands, {len(attempts)} attempts -> {'SOLVED' if hit else 'miss'}")

    tasks = {k.rsplit('_', 1)[0] for k in pool}
    print(f"\n=== tests: {solved}/{attempted} solved ({100*solved/max(attempted,1):.1f}%) "
          f"| tasks with >=1 test present: {len(tasks)} ===")


if __name__ == "__main__":
    main()
