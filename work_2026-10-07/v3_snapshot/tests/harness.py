"""Build isolated CPU test run directories from the shipped notebooks.

Every "/kaggle/" path in the cell sources is rewritten to <run>/kaggle/ (test copies only), the
unsloth/peft stubs are copied next to the modules, and synthetic identity tasks are written as
both the test and the evaluation challenge files."""
import json
import os
import shutil

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.dirname(HERE)
NB_NEW = os.path.join(V3, "arc-agi2-nvarc-v3.ipynb")
NB_OLD = os.path.join(V3, "..", "arc_nbs", "ours", "arc-agi2-nvarc-repro.ipynb")
COMP = "kaggle/input/competitions/arc-prize-2026-arc-agi-2"


def cells(nb_path):
    with open(nb_path, encoding="utf-8") as f:
        return [c["source"] for c in json.load(f)["cells"]]


def strip_writefile(src):
    first, rest = src.split("\n", 1)
    assert first.startswith("%%writefile"), first
    return first.split()[1], rest


def _grid(rng, h, w):
    return rng.integers(0, 10, size=(h, w)).tolist()


def synthetic_tasks(seed=0):
    """Identity tasks. #cells of each test answer decides the fake model's behaviour:
    even -> several candidates (big kgmon margin), odd -> a single pass-A candidate."""
    rng = np.random.default_rng(seed)
    spec = {
        "a0000001": [(3, 4)],          # 12 cells, even
        "a0000002": [(3, 3)],          # 9, odd  -> pass-B target
        "a0000003": [(3, 5)],          # 15, odd, non-square -> pass-B target
        "a0000004": [(2, 6)],          # 12, even, non-square
        "a0000005": [(4, 4), (5, 3)],  # multi-test: _0 even, _1 odd -> only _1 targeted
        "a0000006": [(5, 5)],          # 25, odd -> pass-B target
    }
    tasks, sols = {}, {}
    for tid, tests in spec.items():
        h, w = tests[0]
        train = []
        for _ in range(3):
            g = _grid(rng, h, w)
            train.append({"input": g, "output": g})
        test = [{"input": _grid(rng, th, tw)} for th, tw in tests]
        tasks[tid] = {"train": train, "test": test}
        sols[tid] = [t["input"] for t in test]
    return tasks, sols


def make_run(name, tasks=None, sols=None, stub_solver=None):
    run = os.path.join(HERE, "runs", name)
    shutil.rmtree(run, ignore_errors=True)
    os.makedirs(run)
    root = run.replace("\\", "/")

    def rw(src):
        return src.replace("/kaggle/", root + "/kaggle/")

    def write(fn, text):
        with open(os.path.join(run, fn), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)

    new, old = cells(NB_NEW), cells(NB_OLD)
    for i in (3, 4, 5, 6):
        fn, body = strip_writefile(new[i])
        write(fn, rw(body))
    write("arc_solver_orig.py", rw(strip_writefile(old[5])[1]))
    write("starter_orig.py", rw(strip_writefile(old[6])[1]))
    write("cell8_new.py", rw(new[8]))
    write("cell8_orig.py", rw(old[8]))
    for stub in ("unsloth.py", "peft.py"):
        shutil.copy(os.path.join(HERE, "stubs", stub), os.path.join(run, stub))
    # local Windows only: importing pyarrow after torch+transformers crashes (DLL order), so every
    # test interpreter (including spawned workers) pre-imports it via sitecustomize
    write("sitecustomize.py", "try:\n    import pyarrow.dataset  # noqa: F401\nexcept Exception:\n    pass\n")
    if stub_solver is not None:
        write("arc_solver.py", stub_solver)
    if tasks is None:
        tasks, sols = synthetic_tasks()
    comp = os.path.join(run, COMP)
    os.makedirs(comp)
    for fn in ("arc-agi_test_challenges.json", "arc-agi_evaluation_challenges.json"):
        with open(os.path.join(comp, fn), "w") as f:
            json.dump(tasks, f)
    with open(os.path.join(comp, "arc-agi_evaluation_solutions.json"), "w") as f:
        json.dump(sols or {}, f)
    return run, root
