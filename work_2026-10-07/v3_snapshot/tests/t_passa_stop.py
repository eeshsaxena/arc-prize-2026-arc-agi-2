"""Pass-A hard stop: real starter.py main (4 spawned stub workers, rerun mode) where one pass-A
task hangs past end_time (an uncapped TTT), after half-writing a dump and starting a grandchild.
Checks: main returns shortly after end_time + PASSA_GRACE with the hung worker and its grandchild
dead, pass B is skipped, the flushed submission.json is complete, the original cell 8 crashes on
the half-written dump while the v3 cell 8 skips it and keeps the completed tasks' attempts, and a
rerun-mode failure inside cell 8 keeps the starter's file (commit mode still raises)."""
import json
import os
import subprocess
import sys
import time

import psutil

RUN = os.getcwd()
ROOT = RUN.replace("\\", "/")
A = ROOT + "/kaggle/inference_outputs"
COMP = ROOT + "/kaggle/input/competitions/arc-prize-2026-arc-agi-2"
GRACE = 8

g = lambda h, w, v=1: [[v] * w for _ in range(h)]
tasks = {"h0000001": {"train": [{"input": g(1, 1), "output": g(1, 1)}], "test": [{"input": g(1, 1)}]}}
for i in range(7):
    n = 3 + i
    tasks[f"a{i:07d}"] = {"train": [{"input": g(n, n), "output": g(n, n)}] * 2,
                          "test": [{"input": g(n, n, 2 + i)}] + ([{"input": g(n, n + 1, 3)}] if i == 2 else [])}
for fn in ("arc-agi_test_challenges.json", "arc-agi_evaluation_challenges.json"):
    json.dump(tasks, open(os.path.join(COMP, fn), "w"))
json.dump({t: [x["input"] for x in v["test"]] for t, v in tasks.items()},
          open(os.path.join(COMP, "arc-agi_evaluation_solutions.json"), "w"))

src = open("starter.py", encoding="utf-8").read()
assert "PASSA_GRACE = 120 " in src
open("starter.py", "w", encoding="utf-8", newline="\n").write(src.replace("PASSA_GRACE = 120 ", f"PASSA_GRACE = {GRACE} "))

env = dict(os.environ, KAGGLE_IS_COMPETITION_RERUN="1")
t0 = time.time()
end_time = t0 + 40
p = subprocess.run([sys.executable, "starter.py", "--end-time", f"{end_time}"], cwd=RUN, env=env,
                   capture_output=True, text=True, timeout=600)
t_ret = time.time()
log = p.stdout + p.stderr
open(os.path.join(RUN, "starter.log"), "w", encoding="utf-8").write(log)
assert p.returncode == 0, log[-4000:]
assert "[pass-A] terminating worker" in log, log[-3000:]
assert "[pass-B] skipped" in log, log[-3000:]
assert t_ret <= end_time + GRACE + 45, (t_ret - t0, end_time - t0)

# the hung task started before end_time; its grandchild was killed too
logdir = A + "_log"
gcs = [int(f.split("_")[1]) for f in os.listdir(logdir) if f.startswith("grandchild_")]
assert len(gcs) == 1, os.listdir(logdir)
time.sleep(1)
assert not psutil.pid_exists(gcs[0]) or psutil.Process(gcs[0]).status() == psutil.STATUS_ZOMBIE, "grandchild survived"

sub = json.load(open(os.path.join(RUN, "submission.json")))
assert set(sub) == set(tasks)
for t, v in tasks.items():
    assert len(sub[t]) == len(v["test"]) and all(e.get("attempt_1") and e.get("attempt_2") for e in sub[t])
assert os.path.exists(A + "/h0000001_0.half")


def cell(script, rerun=True):
    e = dict(os.environ)
    e.pop("KAGGLE_IS_COMPETITION_RERUN", None)
    if rerun:
        e["KAGGLE_IS_COMPETITION_RERUN"] = "1"
    return subprocess.run([sys.executable, script], cwd=RUN, env=e, capture_output=True, text=True)


q = cell("cell8_orig.py")
orig_crashes = q.returncode != 0
q = cell("cell8_new.py")
assert q.returncode == 0, q.stderr[-3000:]
assert "skipping unreadable pass-A dump h0000001_0.half" in q.stdout, q.stdout
sub8 = json.load(open(os.path.join(RUN, "submission.json")))
done = [t for t in tasks if t != "h0000001"]
for t in done:
    for i, x in enumerate(tasks[t]["test"]):
        assert sub8[t][i]["attempt_1"] == x["input"], (t, i)
assert sub8["h0000001"] == [{"attempt_1": [[0]], "attempt_2": [[0]]}]

# rerun-mode failure inside the final selection keeps the starter's file; commit mode raises
os.remove(A + "/h0000001_0.half")
import bz2, pickle
with bz2.BZ2File(A + "/a0000000_0.bad", "w") as f:
    pickle.dump([{"solution": [[1]]}], f)  # readable but no score_aug -> run_selection_algo raises
sentinel = json.dumps({"starter": "file"})
open(os.path.join(RUN, "submission.json"), "w").write(sentinel)
q = cell("cell8_new.py")
assert q.returncode == 0 and "final selection failed" in q.stdout, (q.stdout, q.stderr[-2000:])
assert open(os.path.join(RUN, "submission.json")).read() == sentinel
assert not os.path.exists(os.path.join(RUN, "submission.json.tmp"))
q = cell("cell8_new.py", rerun=False)
assert q.returncode != 0 and "KeyError" in q.stderr, q.stderr[-2000:]

print("RESULT", json.dumps({"returned_after_s": round(t_ret - t0, 1), "end_time_s": round(end_time - t0, 1),
                            "grace_s": GRACE, "orig_cell8_crashes_on_half_dump": orig_crashes,
                            "passA_lines": [l for l in log.splitlines() if "[pass-A]" in l or "[pass-B]" in l]}))
