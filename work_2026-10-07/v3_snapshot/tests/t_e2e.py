"""End-to-end: real starter.py main (4 spawned workers, fake CPU model) then cell 8, in rerun mode.
Pass A must cover every output with 16 views; pass B must run only on the single-candidate
outputs (odd #cells) with 24 views into the separate store; cell 8 must keep attempt_1 and only
change attempt_2 of those outputs (compared with the original cell 8 on the same pass-A store)."""
import json
import os
import subprocess
import sys
import time

RUN = os.getcwd()
ROOT = RUN.replace("\\", "/")
A = ROOT + "/kaggle/inference_outputs"
B = ROOT + "/kaggle/inference_outputs_b"
TASKS = json.load(open(ROOT + "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json"))
OUTS = [f"{t}_{i}" for t in sorted(TASKS) for i in range(len(TASKS[t]["test"]))]
EXPECTED_B = ["a0000002_0", "a0000003_0", "a0000005_1", "a0000006_0"]

env = dict(os.environ, KAGGLE_IS_COMPETITION_RERUN="1", UNSLOTH_DISABLE_STATISTICS="1", OMP_NUM_THREADS="2")
t0 = time.time()
end_time = t0 + 60 * 60  # pass B needs >= 45 min left after pass A (PASSB_MIN_REMAINING)
p = subprocess.run([sys.executable, "starter.py", "--end-time", f"{end_time}"], cwd=RUN, env=env,
                   capture_output=True, text=True, timeout=2400)
log = p.stdout + p.stderr
open(os.path.join(RUN, "starter.log"), "w", encoding="utf-8").write(log)
assert p.returncode == 0, log[-4000:]
t_starter = time.time() - t0

fa = os.listdir(A)
for o in OUTS:
    assert sum(f.startswith(o + ".") for f in fa) == 16, o
fb = os.listdir(B)
assert sorted({f.split(".")[0] for f in fb}) == EXPECTED_B, sorted({f.split(".")[0] for f in fb})
for o in EXPECTED_B:
    assert sum(f.startswith(o + ".") for f in fb) == 24, o
assert "[pass-B] 4 target outputs in 4 tasks" in log, log[-3000:]
assert log.count("pass-B start!") == 4 and log.count("pass-B done!") == 4
assert "[flush] wrote submission.json" in log


def run_cell(script):
    q = subprocess.run([sys.executable, script], cwd=RUN, env=env, capture_output=True, text=True)
    assert q.returncode == 0, q.stderr[-3000:]
    return q.stdout, json.load(open(os.path.join(RUN, "submission.json")))


_, sub_o = run_cell("cell8_orig.py")
out, sub_n = run_cell("cell8_new.py")
changed = []
for t in sub_o:
    for i in range(len(sub_o[t])):
        assert sub_n[t][i]["attempt_1"] == sub_o[t][i]["attempt_1"]
        assert sub_n[t][i]["attempt_1"] == TASKS[t]["test"][i]["input"]  # fake model: main beam = identity
        if sub_n[t][i]["attempt_2"] != sub_o[t][i]["attempt_2"]:
            changed.append(f"{t}_{i}")
            assert sub_o[t][i]["attempt_2"] == [[0]]  # pass A had a single candidate
assert sorted(changed) == EXPECTED_B, changed
res = {"starter_s": round(t_starter), "passA_dumps": len(fa), "passB_dumps": len(fb), "attempt_2_changed": changed,
       "pooling_line": [l for l in out.splitlines() if "pass-B pooling" in l],
       "passB_lines": [l for l in log.splitlines() if l.startswith("[pass-B]")]}
print("RESULT", json.dumps(res))
