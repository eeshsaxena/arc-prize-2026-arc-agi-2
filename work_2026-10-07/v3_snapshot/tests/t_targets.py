"""select_pass_b_targets / estimated_work / cheap_first unit tests (cwd = harness run dir)."""
import bz2
import json
import os
import pickle
import sys

import numpy as np

RUN = os.getcwd()
sys.path.insert(0, RUN)
import starter
from arc_decoder import getter_kgmon

ROOT = RUN.replace("\\", "/")
store = ROOT + "/store_a"
os.makedirs(store)


def sample(grid, nll):
    return {"beam_score": 0.1, "score_aug": [nll] * 8, "solution": np.array(grid)}


def dump(name, samples):
    with bz2.BZ2File(os.path.join(store, name), "w") as f:
        pickle.dump(samples, f)


G1, G2, G3 = [[1, 2], [3, 4]], [[5, 6], [7, 8]], [[9]]
# t1: no dumps at all -> target
# t2: one distinct grid (3 views) -> target
for v in range(3):
    dump(f"t2000000_0.v{v}", [sample(G1, 0.5)])
# t3: two grids, big margin (10 views of G1 vs 1 of G2) -> not a target
for v in range(10):
    dump(f"t3000000_0.v{v}", [sample(G1, 0.1)] + ([sample(G2, 5.0)] if v == 0 else []))
# t4: two grids, small margin (3 x G1 nll 1.0 = 2.0 vs 2 x G2 nll 0.5 = 1.5) -> target
for v in range(3):
    dump(f"t4000000_0.v{v}", [sample(G1, 1.0)] + ([sample(G2, 0.5)] if v < 2 else []))
# t5: multi-test, _0 big margin (not), _1 single grid (target)
for v in range(10):
    dump(f"t5000000_0.v{v}", [sample(G1, 0.1)] + ([sample(G3, 4.0)] if v == 0 else []))
dump("t5000000_1.v0", [sample(G2, 0.3)])
# corrupt / half-written dump must be skipped
with open(os.path.join(store, "t3000000_0.broken"), "wb") as f:
    f.write(bz2.compress(pickle.dumps([sample(G3, 0.0)]))[:20])
with bz2.BZ2File(os.path.join(store, "t3000000_0.weird"), "w") as f:
    pickle.dump(5, f)  # not a list -> skipped
# t6: margin exactly at the threshold boundary (3.0 -> NOT small)
for v in range(4):
    dump(f"t6000000_0.v{v}", [sample(G1, 0.0)] + ([sample(G2, 0.0)] if v == 0 else []))

# t7: one distinct grid from 12 views -> target, and a "confident single" (queued last)
for v in range(12):
    dump(f"t7000000_0.v{v}", [sample(G3, 0.2)])

grid = [[0]]
data = {t: {"train": [{"input": grid, "output": grid}], "test": [{"input": grid}] * (2 if t == "t5000000" else 1)}
        for t in ["t1000000", "t2000000", "t3000000", "t4000000", "t5000000", "t6000000", "t7000000"]}
targets = starter.select_pass_b_targets(data, sorted(data), store)
expect = {"t1000000": [0], "t2000000": [0], "t4000000": [0], "t5000000": [1], "t7000000": [0]}
assert targets == expect, targets
confident = set()
assert starter.select_pass_b_targets(data, sorted(data), store, confident_out=confident) == expect
assert confident == {"t7000000_0"}, confident  # t2 (3 views) and t5_1 (1 view) are not confident
# keys outside the given scope are ignored
assert starter.select_pass_b_targets(data, ["t3000000"], store) == {}

# estimated_work / cheap_first on the real public ARC-AGI-2 evaluation file + edge cases
EVAL2 = "C:/Users/eeshs/Downloads/arc-prize-2026/kaggle/combined/arc-agi_evaluation2_challenges.json"
res = {"targets": targets}
if os.path.exists(EVAL2):
    ev = json.load(open(EVAL2))
    keys = sorted(ev)
    order = starter.cheap_first(keys, ev)
    assert sorted(order) == keys
    w = [starter.estimated_work(ev[k]) for k in order]
    assert w == sorted(w)
    res["eval2_tasks"] = len(order)
    res["eval2_work_min_median_max"] = [w[0], w[len(w) // 2], w[-1]]
    debug = ["0934a4d8", "36a08778", "981571dc", "aa4ec2a5"]
    res["debug_order"] = starter.cheap_first([k for k in keys if k in debug], ev)
assert starter.estimated_work({"train": [], "test": [{"input": [[1]]}]}) > 0
assert starter.cheap_first(["b", "a"], {"a": {}, "b": {}}) == ["b", "a"]  # failure keeps given order
print("RESULT", json.dumps(res))
