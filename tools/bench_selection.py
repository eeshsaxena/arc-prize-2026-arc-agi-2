"""Offline selection benchmark: given candidate pools per test key and the
public eval labels, score our select_two against NVARC-style baselines.

Metric = competition metric: a test counts if EITHER attempt matches exactly;
task score = mean over its tests; total = sum over tasks (out of 120).

Usage (once dumps exist):
    python tools/bench_selection.py --qwen data-nvarc/candidates/qwen_outputs \
                                    --trm  data-nvarc/candidates/trm_submission.json
Without arguments it runs a SYNTHETIC self-test so the harness is verified
before any real dump arrives.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arc import load_split
from arc.ensemble import select_two
from arc.candidates import (load_qwen_dump, load_trm_submission,
                            load_trm_votes_json, merge_pools)


def baseline_top2_by_source(cands, source):
    """NVARC-style: rank one arm's pool by its own score, take top-2."""
    pool = [c for c in cands if c["source"] == source]
    pool.sort(key=lambda c: (-c.get("votes", 1), -c["score"]))
    seen, out = set(), []
    for c in pool:
        k = c["grid"].tobytes() + bytes(c["grid"].shape)
        if k not in seen:
            seen.add(k)
            out.append(c["grid"])
        if len(out) == 2:
            break
    return out


def baseline_merged_by_qwen(cands):
    """NVARC's actual ensemble: append TRM to Qwen pool, rank by Qwen scoring
    (we approximate: Qwen candidates by score, then TRM candidates)."""
    q = sorted([c for c in cands if c["source"] == "qwen"],
               key=lambda c: (-c.get("votes", 1), -c["score"]))
    t = [c for c in cands if c["source"] == "trm"]
    seen, out = set(), []
    for c in q + t:
        k = c["grid"].tobytes() + bytes(c["grid"].shape)
        if k not in seen:
            seen.add(k)
            out.append(c["grid"])
        if len(out) == 2:
            break
    return out


def score(tasks, pools, selector):
    total = 0.0
    n_keys = 0
    for t in tasks:
        hits = 0
        for i, (x, y) in enumerate(t.test):
            key = f"{t.task_id}_{i}"
            cands = pools.get(key, [])
            n_keys += bool(cands)
            attempts = selector(cands, t.train, x) if cands else []
            if y is not None and any(np.array_equal(a, y) for a in attempts):
                hits += 1
        total += hits / max(len(t.test), 1)
    return total, n_keys


def synthetic_pools(tasks, rng):
    """Fake arms: qwen solves 20% (often ranked 2nd behind a wrong guess),
    trm solves a different 8%, both wrong elsewhere. Tests the recovery logic."""
    pools = {}
    for t in tasks:
        for i, (x, y) in enumerate(t.test):
            key = f"{t.task_id}_{i}"
            cands = []
            wrong = y.copy(); wrong[0, 0] = (wrong[0, 0] + 3) % 10
            wrong2 = np.roll(y, 1, axis=0)
            r = rng.random()
            if r < 0.20:   # qwen has it, but a wrong grid scores higher
                cands += [{"grid": wrong, "source": "qwen", "score": 5.0, "votes": 2},
                          {"grid": y.copy(), "source": "qwen", "score": 4.5, "votes": 1}]
            else:
                cands += [{"grid": wrong, "source": "qwen", "score": 5.0, "votes": 2},
                          {"grid": wrong2, "source": "qwen", "score": 4.0, "votes": 1}]
            if r > 0.92 or (0.20 <= r < 0.26):  # trm-only solves (8%) + some overlap
                cands += [{"grid": y.copy(), "source": "trm", "score": 0.7, "votes": 90},
                          {"grid": wrong2, "source": "trm", "score": 0.3, "votes": 38}]
            else:
                cands += [{"grid": wrong2, "source": "trm", "score": 0.6, "votes": 80},
                          {"grid": wrong, "source": "trm", "score": 0.4, "votes": 48}]
            pools[key] = cands
    return pools


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen", help="dir of Qwen bz2 pickles")
    ap.add_argument("--trm", help="TRM submission.json (top-2 only)")
    ap.add_argument("--trm-votes", help="TRM votes.json (top-10 with counts; preferred)")
    ap.add_argument("--split", default="evaluation")
    a = ap.parse_args()
    tasks = load_split(a.split)

    if a.qwen or a.trm or a.trm_votes:
        trm_pool = (load_trm_votes_json(a.trm_votes) if a.trm_votes
                    else load_trm_submission(a.trm) if a.trm else {})
        pools = merge_pools(load_qwen_dump(a.qwen) if a.qwen else {}, trm_pool)
        label = "REAL dumps"
    else:
        pools = synthetic_pools(tasks, np.random.default_rng(0))
        label = "SYNTHETIC self-test"

    print(f"[{label}] tasks={len(tasks)}")
    for name, sel in [
        ("qwen top-2 (own scorer)", lambda c, tr, x: baseline_top2_by_source(c, "qwen")),
        ("trm top-2 (own votes)", lambda c, tr, x: baseline_top2_by_source(c, "trm")),
        ("NVARC merged (qwen-ranked)", lambda c, tr, x: baseline_merged_by_qwen(c)),
        ("OURS select_two", lambda c, tr, x: select_two(c, tr, x)),
    ]:
        s, n = score(tasks, pools, sel)
        print(f"  {name:28s} {s:6.2f} / {len(tasks)}   ({100*s/len(tasks):5.1f}%)")
