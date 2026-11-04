"""Stub arc_solver for the orchestration tests: no model, only timing behaviour.
Task ids starting with 'h' hang (an uncapped TTT), ids starting with 'b' raise (e.g. an OOM).
Pass B (cfg given) writes one dump per targeted output. Pass A (cfg None, as local_worker calls
it) writes one real-format dump per test output (solution = test input); its 'h' task first
writes a half-written dump and starts a grandchild process (pid in <store>_log/grandchild_*)."""
import bz2
import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np

ROOT = os.getcwd().replace("\\", "/")


def worker(rank, queue, end_time, cfg=None):
    pass_a = cfg is None
    cfg = dict(dict(out_dir=ROOT + "/kaggle/inference_outputs", start_deadline=None, only_outputs=None), **(cfg or {}))
    log = cfg["out_dir"] + "_log"
    os.makedirs(log, exist_ok=True)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    tasks = None
    if pass_a:
        with open(ROOT + "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json") as f:
            tasks = json.load(f)
    while not queue.empty():
        if time.time() > end_time or (cfg["start_deadline"] is not None and time.time() > cfg["start_deadline"]):
            break
        key = queue.get()
        if key is None:
            break
        open(os.path.join(log, f"start_{key}_{rank}_{time.time():.3f}"), "w").close()
        if key.startswith("b"):
            raise RuntimeError("simulated worker failure")
        if key.startswith("h"):
            if pass_a:
                with open(os.path.join(cfg["out_dir"], f"{key}_0.half"), "wb") as f:
                    f.write(bz2.compress(pickle.dumps([{"solution": np.array([[1]])}]))[:20])
                gc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3600)"],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                open(os.path.join(log, f"grandchild_{gc.pid}"), "w").close()
            time.sleep(3600)
        time.sleep(2)
        if pass_a:
            outs = [(f"{key}_{i}", t["input"]) for i, t in enumerate(tasks[key]["test"])]
        else:
            outs = [(bk, [[1]]) for bk in cfg["only_outputs"] if bk.split("_")[0] == key]
        for bk, grid in outs:
            with bz2.BZ2File(os.path.join(cfg["out_dir"], f"{bk}.view0"), "w") as f:
                pickle.dump([{"beam_score": 0.1, "score_aug": [0.5] * 8, "solution": np.array(grid)}], f)
        open(os.path.join(log, f"done_{key}_{rank}_{time.time():.3f}"), "w").close()
