"""Measure the structural-invariant prior on the 120 public eval tasks.

Two numbers matter:
  false-positive rate: how often the TRUE test output violates an invariant
                       (must be ~0, or the prior would veto correct answers)
  discriminative power: how often plausible-looking WRONG grids get vetoed

Usage: python tools/test_invariants.py [evaluation|training]
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arc import load_split
from arc.ensemble import extract_invariants, violations

split = sys.argv[1] if len(sys.argv) > 1 else "evaluation"
tasks = load_split(split)
rng = np.random.default_rng(0)

n_true = fp = 0
n_pert = {"recolour1": 0, "transpose": 0, "shift": 0, "random": 0, "input_copy": 0}
caught = dict.fromkeys(n_pert, 0)
n_inv = []
fp_names = {}
fired = {}      # how often each invariant is asserted at all
catch_names = {}  # how often each invariant catches a wrong grid

for t in tasks:
    inv = extract_invariants(t.train)
    n_inv.append(len(inv))
    for name, _ in inv:
        fired[name] = fired.get(name, 0) + len([1 for _, yy in t.test if yy is not None])
    for x, y in t.test:
        if y is None:
            continue
        n_true += 1
        v = violations(t.train, x, y, inv)
        if v:
            fp += 1
            for name in v:
                fp_names[name] = fp_names.get(name, 0) + 1

        # perturbations = plausible wrong answers
        perts = {}
        p = y.copy()
        r, c = rng.integers(p.shape[0]), rng.integers(p.shape[1])
        p[r, c] = (p[r, c] + 1 + rng.integers(9)) % 10
        perts["recolour1"] = p
        perts["transpose"] = y.T.copy()
        perts["shift"] = np.roll(y, 1, axis=1)
        perts["random"] = rng.integers(0, 10, size=y.shape).astype(np.int8)
        perts["input_copy"] = x.copy()
        for name, g in perts.items():
            if np.array_equal(g, y):
                continue  # perturbation was a no-op; not a wrong answer
            n_pert[name] += 1
            v = violations(t.train, x, g, inv)
            if v:
                caught[name] += 1
                for nm in v:
                    catch_names[nm] = catch_names.get(nm, 0) + 1

print(f"split={split} tasks={len(tasks)} test outputs={n_true}")
print(f"invariants per task: mean {np.mean(n_inv):.2f}, min {min(n_inv)}, max {max(n_inv)}")
print(f"FALSE-POSITIVE rate on true outputs: {fp}/{n_true} = {100*fp/max(n_true,1):.1f}%")
print("per-invariant  fired  FP(on truth)  FP%   catches(on wrong)")
for name in sorted(fired, key=lambda k: -fired[k]):
    f, e, c = fired[name], fp_names.get(name, 0), catch_names.get(name, 0)
    print(f"  {name:13s} {f:5d}  {e:5d}      {100*e/max(f,1):5.1f}%  {c:6d}")
print("DISCRIMINATIVE power (wrong grids vetoed):")
for name in n_pert:
    print(f"  {name:12s} {caught[name]:4d}/{n_pert[name]:4d} = {100*caught[name]/max(n_pert[name],1):5.1f}%")
