"""Cell 8 (final selection) tests: original vs v3 on synthetic pass-A / pass-B stores.
(a) no pass-B store          -> byte-identical submission.json
(b) pass-B dumps             -> attempt_1 never changes where pass A has a candidate, attempt_2 =
                                best pooled grid != attempt_1; no pass-A candidate -> pass-B #1/#2
                                fill both attempts; outputs without pass-B dumps unchanged
(c) corrupt / invalid dumps  -> skipped, same result as (b)
(d) pooling exception        -> pass-A-only submission (byte-identical to (a))
(e) non-rerun branch runs and reports scores.
(f) half-written pass-A dump -> original cell 8 raises, v3 skips it (same file as (b))."""
import bz2
import json
import os
import pickle
import shutil
import subprocess
import sys

import numpy as np

RUN = os.getcwd()
ROOT = RUN.replace("\\", "/")
A = ROOT + "/kaggle/inference_outputs"
B = ROOT + "/kaggle/inference_outputs_b"
TASKS = json.load(open(ROOT + "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json"))
SOL = TASKS["a0000001"]["test"][0]["input"]  # identity task: the correct answer of a0000001_0

GA, GB, GC, GD = SOL, [[1, 1], [1, 1]], [[2, 2]], [[3]]
GE, GF, GG, GH = [[4, 4]], [[5], [5]], [[6, 6, 6]], [[7, 8]]
n_files = {}


def put(store, bk, grid, nll, votes):
    os.makedirs(store, exist_ok=True)
    for _ in range(votes):
        i = n_files[store] = n_files.get(store, 0) + 1
        with bz2.BZ2File(f"{store}/{bk}.v{i}", "w") as f:
            pickle.dump([{"beam_score": 0.1, "score_aug": [nll] * 8, "solution": np.array(grid)}], f)


put(A, "a0000001_0", GA, 0.1, 10); put(A, "a0000001_0", GB, 0.5, 2)
put(A, "a0000002_0", GC, 0.2, 3)
put(A, "a0000004_0", GA, 1.0, 3); put(A, "a0000004_0", GB, 0.5, 2)
put(A, "a0000005_0", GA, 0.3, 5); put(A, "a0000005_1", GD, 0.3, 1)
put(A, "a0000006_0", GA, 0.1, 4); put(A, "a0000006_0", GB, 0.1, 3)


def run_cell(script, rerun=True):
    env = dict(os.environ)
    env.pop("KAGGLE_IS_COMPETITION_RERUN", None)
    if rerun:
        env["KAGGLE_IS_COMPETITION_RERUN"] = "1"
    p = subprocess.run([sys.executable, script], cwd=RUN, env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    return p.stdout, open(os.path.join(RUN, "submission.json"), "rb").read()


res = {}
# (a)
_, sub_orig = run_cell("cell8_orig.py")
out, sub_a = run_cell("cell8_new.py")
assert sub_a == sub_orig, "(a) differs without pass-B dumps"
res["a_identical"] = True

# (b)
put(B, "a0000002_0", GC, 0.2, 10); put(B, "a0000002_0", GE, 0.4, 4)   # a2: [[0]] -> GE
put(B, "a0000003_0", GF, 0.3, 5); put(B, "a0000003_0", GG, 0.3, 2)    # no pass A: a1 -> GF, a2 -> GG
put(B, "a0000004_0", GH, 0.2, 6)                                       # a2: GB -> GH
put(B, "a0000005_1", GD, 0.3, 5)                                       # only a1's grid: a2 unchanged
put(B, "a0000006_0", GB, 0.1, 2)                                       # pooled #1 = GB, a1 stays GA, a2 stays GB
out, sub_b = run_cell("cell8_new.py")
o, b = json.loads(sub_orig), json.loads(sub_b)
assert set(o) == set(b) == set(TASKS)
changed = []
for t in o:
    assert len(o[t]) == len(b[t]) == len(TASKS[t]["test"])
    for i in range(len(o[t])):
        if t != "a0000003":
            assert b[t][i]["attempt_1"] == o[t][i]["attempt_1"], (t, i)
        if b[t][i] != o[t][i]:
            changed.append(f"{t}_{i}")
assert sorted(changed) == ["a0000002_0", "a0000003_0", "a0000004_0"], changed
assert b["a0000002"][0]["attempt_2"] == GE and o["a0000002"][0]["attempt_2"] == [[0]]
assert o["a0000003"][0] == {"attempt_1": [[0]], "attempt_2": [[0]]}
assert b["a0000003"][0]["attempt_1"] == GF and b["a0000003"][0]["attempt_2"] == GG
assert b["a0000004"][0]["attempt_1"] == GA and b["a0000004"][0]["attempt_2"] == GH
assert b["a0000006"][0] == o["a0000006"][0] and b["a0000005"] == o["a0000005"] and b["a0000001"] == o["a0000001"]
assert "3 outputs changed (1 without a pass-A candidate" in out, out
res["b_changed"] = changed

# (c) corrupt + invalid dumps are skipped
with open(f"{B}/a0000001_0.broken", "wb") as f:
    f.write(bz2.compress(pickle.dumps([{"solution": np.array(GH)}]))[:25])
with bz2.BZ2File(f"{B}/a0000001_0.bad", "w") as f:
    pickle.dump([{"beam_score": 0.1, "score_aug": [float("nan")] * 8, "solution": np.array(GH)},
                 {"beam_score": 0.1, "score_aug": [0.1] * 8, "solution": np.zeros((2, 2, 2), int)}], f)
_, sub_c = run_cell("cell8_new.py")
assert sub_c == sub_b, "(c) corrupt/invalid dumps changed the result"
res["c_skips_bad_dumps"] = True

# (d) exception inside pooling -> pass-A-only submission
with bz2.BZ2File(f"{B}/a0000002_0.weird", "w") as f:
    pickle.dump(5, f)  # not a list -> TypeError in the pooling loop
out, sub_d = run_cell("cell8_new.py")
assert "pooling skipped/failed" in out and sub_d == sub_orig, out
assert not os.path.exists(os.path.join(RUN, "submission.json.tmp"))
res["d_fallback_to_pass_a"] = True
os.remove(f"{B}/a0000002_0.weird")

# (f) half-written pass-A dump: the original cell 8 raises, v3 skips it and gives the same file
with open(f"{A}/a0000001_0.half", "wb") as f:
    f.write(bz2.compress(pickle.dumps([{"solution": np.array(GH)}]))[:25])
p_orig = subprocess.run([sys.executable, "cell8_orig.py"], cwd=RUN, env=dict(os.environ, KAGGLE_IS_COMPETITION_RERUN="1"),
                        capture_output=True, text=True)
assert p_orig.returncode != 0
out, sub_f = run_cell("cell8_new.py")
assert sub_f == sub_b and "skipping unreadable pass-A dump a0000001_0.half" in out, out
res["f_skips_half_written_pass_a_dump"] = True

# (e) non-rerun (commit) branch
out, _ = run_cell("cell8_new.py", rerun=False)
assert "Pass-A-only score" in out and "Reload score" in out, out
res["e_scores"] = [l for l in out.splitlines() if "score:" in l.lower()]
print("RESULT", json.dumps(res))
