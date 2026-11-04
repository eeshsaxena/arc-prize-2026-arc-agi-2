"""A/B our ensemble select_two against NVARC's own selection algorithms.

NVARC's arc_decoder.py ships two selectors (the forum's "kgmon selection" is
score_kgmon). Both group candidates by identical grid and rank by a
votes+confidence getter, then take top-2. Our select_two adds a structural-
invariant prior + (for multi-arm) cross-arm agreement. This measures whether
select_two actually beats kgmon on the SAME dumps — an edge has to show points,
not just be different.

Baselines are reproduced verbatim from reference/.../arc_decoder.py:
  getter_kgmon         = len(guesses) - mean(mean(score_aug))
  getter_full_probmul3 = sum(3-beam_score) + mean(sum(3-score_aug))

Scoring: per-test exact-match top-2, plus NVARC's per-puzzle-weighted acc
(a puzzle with T tests contributes 1/T per solved test).

Usage:
  python -m tools.ab_selection --dumps <raw bz2 dir> \
      --challenges eval2_challenges.json --solutions eval2_solutions.json
"""
from __future__ import annotations
import argparse, bz2, json, os, pickle
from collections import defaultdict
import numpy as np
from arc.candidates import load_qwen_dump
from arc.ensemble import select_two


# ---- NVARC baselines (verbatim logic from arc_decoder.py) ------------------
def _hashable(g):
    return tuple(map(tuple, g))


def _score_sum(guesses, getter):
    scores = {}
    for g in guesses:
        h = _hashable(g["solution"])
        x = scores.setdefault(h, [[], g["solution"]])
        x[0].append(g)
    ranked = sorted(((getter(sc), o) for sc, o in scores.values()),
                    key=lambda x: x[0], reverse=True)
    return [np.asarray(x[-1]) for x in ranked]


def getter_kgmon(guesses):
    return len(guesses) - np.mean([np.mean(g["score_aug"]) for g in guesses])


def getter_probmul3(guesses, baseline=3):
    inf = np.sum([baseline - g["beam_score"] for g in guesses])
    aug = np.mean([np.sum([baseline - s for s in g["score_aug"]]) for g in guesses])
    return inf + aug


def load_raw(dump_dir):
    """-> {basekey: [sample,...]} with raw beam_score/score_aug/solution."""
    out = defaultdict(list)
    for fn in sorted(os.listdir(dump_dir)):
        fp = os.path.join(dump_dir, fn)
        if fn.startswith("_") or not os.path.isfile(fp):
            continue
        try:
            with bz2.BZ2File(fp) as f:
                samples = pickle.load(f)
        except (EOFError, OSError):
            continue
        base = fn.split(".")[0]
        for s in samples:
            sol = np.asarray(s["solution"])
            if sol.ndim == 2:
                out[base].append(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--challenges", required=True)
    ap.add_argument("--solutions", required=True)
    args = ap.parse_args()

    challenges = json.load(open(args.challenges))
    solutions = json.load(open(args.solutions))
    raw = load_raw(args.dumps)
    pool = load_qwen_dump(args.dumps)        # our unified format for select_two

    selectors = {
        "kgmon":       lambda base: _score_sum(raw[base], getter_kgmon)[:2],
        "probmul3":    lambda base: _score_sum(raw[base], getter_probmul3)[:2],
        "select_two":  None,                 # handled separately (needs train/x)
    }
    solved = {k: 0 for k in selectors}
    pw = {k: 0.0 for k in selectors}         # per-puzzle-weighted (NVARC)
    attempted = 0

    # tests per puzzle, for the weighted metric
    ntests = {}
    for base in raw:
        tid = base.rsplit("_", 1)[0]
        ntests[tid] = ntests.get(tid, 0) + 1

    for base in sorted(raw):
        tid, tidx = base.rsplit("_", 1)
        tidx = int(tidx)
        if tid not in challenges:
            continue
        sol = np.array(solutions[tid][tidx], dtype=np.int8)
        task = challenges[tid]
        train = [(np.array(p["input"], np.int8), np.array(p["output"], np.int8))
                 for p in task["train"]]
        x_test = np.array(task["test"][tidx]["input"], np.int8)
        attempted += 1

        picks = {
            "kgmon": selectors["kgmon"](base),
            "probmul3": selectors["probmul3"](base),
            "select_two": select_two(pool.get(base, []), train, x_test),
        }
        for name, atts in picks.items():
            hit = any(a.shape == sol.shape and np.array_equal(a, sol) for a in atts)
            if hit:
                solved[name] += 1
                pw[name] += 1.0 / max(ntests[tid], 1)

    npuz = len(ntests)
    print(f"\n=== A/B on {attempted} tests / {npuz} puzzles "
          f"({args.dumps}) ===")
    print(f"{'selector':<12} {'tests':>10} {'per-puzzle-wt':>16}")
    for name in selectors:
        print(f"{name:<12} {solved[name]:>4}/{attempted:<5} "
              f"({100*solved[name]/max(attempted,1):>4.1f}%) "
              f"{pw[name]:>8.2f}/{npuz:<3} ({100*pw[name]/max(npuz,1):>4.1f}%)")


if __name__ == "__main__":
    main()
