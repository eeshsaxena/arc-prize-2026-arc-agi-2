#!/usr/bin/env python3
"""Wildcard W2: is there ANY zero-cost grid for an empty attempt slot (NVARC blank output that Qwen never reaches,
or attempt_2 of a blank output Qwen answered)? Checks cheap, model-free fillers against the gold test outputs of
ARC-AGI-2 public evaluation (120 tasks) and training (1000 tasks). Read-only, CPU, a few seconds.

Fillers: (a) the test input itself; (b) any train output of the task, verbatim; (c) the most common train output
when all train outputs are equal; (d) test input transposed / flipped (the 8 dihedral images);
(e) a constant grid of the expected shape in the most common output colour.
Usage: python -I w2_free_slot_fillers.py"""
import json, os, glob, collections

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def dihedral(g):
    rot = lambda m: [list(r) for r in zip(*m[::-1])]
    out, m = [], g
    for _ in range(4):
        out.append(m)
        out.append([r[::-1] for r in m])
        m = rot(m)
    return out


def expected_shape(task, tin):
    tr = task["train"]
    sh = lambda g: (len(g), len(g[0]))
    if all(sh(p["input"]) == sh(p["output"]) for p in tr):
        return sh(tin)
    outs = {sh(p["output"]) for p in tr}
    return outs.pop() if len(outs) == 1 else None


def run(split):
    files = sorted(glob.glob(os.path.join(ROOT, "data-arc-agi-2", "data", split, "*.json")))
    hits = collections.Counter()
    n = 0
    for fn in files:
        t = json.load(open(fn))
        for te in t["test"]:
            if "output" not in te:
                continue
            n += 1
            gold, tin = te["output"], te["input"]
            outs = [p["output"] for p in t["train"]]
            hits["(a) test input"] += gold == tin
            hits["(b) any train output"] += any(gold == o for o in outs)
            hits["(c) all-equal train output"] += (all(o == outs[0] for o in outs) and gold == outs[0])
            hits["(d) a dihedral image of the test input (not identity)"] += any(gold == d for d in dihedral(tin)[1:])
            es = expected_shape(t, tin)
            if es:
                col = collections.Counter(c for o in outs for r in o for c in r).most_common(1)[0][0]
                hits["(e) constant grid, expected shape, top colour"] += gold == [[col] * es[1] for _ in range(es[0])]
    print(f"{split}: {len(files)} tasks, {n} test outputs")
    for k in sorted(hits):
        print(f"   {k:55s} {hits[k]:4d}  ({100 * hits[k] / max(n, 1):.2f}%)")


if __name__ == "__main__":
    run("evaluation")
    run("training")
