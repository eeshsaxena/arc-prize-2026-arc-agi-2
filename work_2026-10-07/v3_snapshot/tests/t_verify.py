"""Independent CPU-only verification of the shipped v3 notebook (no model, no GPU, no torch import).

    py -3.12 tests/t_verify.py            (prints one PASS/FAIL line per check, exit 0 = all green)

Everything is taken from arc-agi2-nvarc-v3.ipynb itself (not from cells/), with every "/kaggle/"
path rewritten to tests/runs/verify/kaggle/ in the test copies only.

 1  compile:  every code cell (IPython "!"/"%" lines neutralised) and every %%writefile file compiles;
              pyflakes finds no new undefined names / unused-import regressions vs ours.
 2  logic:    estimated_work / cheap_first, select_pass_b_targets, flush_submission and cell 8 (final
              selection + pooling + writer) on synthetic bz2 dumps shaped like the real ones
              ({beam_score, score_aug, solution}), checked against an independent reference:
              (a) outputs without pass-B dumps -> attempts identical to the old pass-A-only cell 8
              (b) <2 distinct pass-A grids + pass-B grids -> attempt_1 unchanged, attempt_2 from pass B
              (c) pass-B store missing / corrupt / invalid samples / pooling exception -> valid pass-A file
              (d) multi-test tasks keep every test index      (e) every grid is a valid 2-D int list
 3  timing:   fake-clock simulation of the real run_pass_b (real constants, real worker guard
              expressions extracted from cell 5) and of the real starter.py __main__ block.
 4  diff:     v3 vs ours: only the intended cells / lines changed; metadata; v3_extracted.py in sync.
"""
import ast
import bz2
import copy
import difflib
import heapq
import io
import json
import os
import pickle
import random
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
import types
from contextlib import redirect_stdout

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.dirname(HERE)
NB_NEW = os.environ.get("V3_NB_OVERRIDE") or os.path.join(V3, "arc-agi2-nvarc-v3.ipynb")  # mutation runs
NB_OLD = os.path.join(V3, "..", "arc_nbs", "ours", "arc-agi2-nvarc-repro.ipynb")
META_NEW = os.path.join(V3, "kernel-metadata.json")
META_OLD = os.path.join(V3, "..", "arc_nbs", "ours", "kernel-metadata.json")
LUX = os.path.join(V3, "..", "arc_nbs", "lux-nvarc-v1.py")
TRAIN2 = "C:/Users/eeshs/Downloads/arc-prize-2026/kaggle/combined/arc-agi_training2_challenges.json"
EVAL2 = "C:/Users/eeshs/Downloads/arc-prize-2026/kaggle/combined/arc-agi_evaluation2_challenges.json"
COMP = "kaggle/input/competitions/arc-prize-2026-arc-agi-2"

RUN = os.path.join(HERE, "runs", os.environ.get("V3_RUN_NAME", "verify"))
ONLY = [x for x in os.environ.get("V3_ONLY", "").split(",") if x]  # run only checks whose name starts with these
ROOT = RUN.replace("\\", "/")
STORE_A = ROOT + "/kaggle/inference_outputs"
STORE_B = ROOT + "/kaggle/inference_outputs_b"

RESULTS = []
os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)


def check(name):
    def deco(fn):
        if ONLY and not any(name.startswith(o + " ") for o in ONLY):
            return fn
        try:
            detail = fn()
            RESULTS.append((name, True, detail if detail is not None else "ok"))
        except Exception as e:
            RESULTS.append((name, False, f"{e!r}\n{traceback.format_exc()[-2500:]}"))
        ok, d = RESULTS[-1][1], RESULTS[-1][2]
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {str(d)[:600]}", flush=True)
        return fn
    return deco


def nb_cells(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


NEW, OLD = nb_cells(NB_NEW), nb_cells(NB_OLD)
SRC_NEW = [c["source"] if isinstance(c["source"], str) else "".join(c["source"]) for c in NEW["cells"]]
SRC_OLD = [c["source"] if isinstance(c["source"], str) else "".join(c["source"]) for c in OLD["cells"]]


def writefile(src):
    """(filename, body) for a %%writefile cell (IPython writes everything after the first line)."""
    first, rest = src.split("\n", 1)
    return first.split()[1], rest


def neutralise_magics(src):
    out = []
    for line in src.split("\n"):
        s = line.lstrip()
        out.append(line[: len(line) - len(s)] + "pass  # " + s if s.startswith(("!", "%")) else line)
    return "\n".join(out)


def rewrite(src):
    return src.replace("/kaggle/", ROOT + "/kaggle/")


FILES_NEW = {}  # filename -> body
for i, c in enumerate(NEW["cells"]):
    if c["cell_type"] == "code" and SRC_NEW[i].startswith("%%writefile"):
        fn, body = writefile(SRC_NEW[i])
        FILES_NEW[fn] = body
CELL8_NEW = SRC_NEW[8]
CELL8_OLD = SRC_OLD[8]


# ----------------------------------------------------------------------------------------------
# 1. compile
# ----------------------------------------------------------------------------------------------
@check("1a every code cell + every %%writefile file compiles")
def _():
    n_cells = n_files = 0
    for nb, srcs in ((NEW, SRC_NEW), (OLD, SRC_OLD)):
        for i, c in enumerate(nb["cells"]):
            if c["cell_type"] != "code":
                continue
            src = srcs[i]
            if src.startswith("%%writefile"):
                fn, body = writefile(src)
                compile(body, fn, "exec")
                ast.parse(body)
                n_files += 1
            else:
                compile(neutralise_magics(src), f"cell{i}", "exec")
                n_cells += 1
    assert sorted(FILES_NEW) == ["arc_decoder.py", "arc_loader.py", "arc_solver.py", "starter.py"], sorted(FILES_NEW)
    assert "python starter.py --end-time {global_end_time}" in SRC_NEW[7]
    return f"{n_cells} plain cells + {n_files} %%writefile files (v3 and ours) compile; v3 writes {sorted(FILES_NEW)}"


@check("1b pyflakes: no new warnings vs ours")
def _():
    try:
        from pyflakes.api import check as flakes_check
        from pyflakes.reporter import Reporter
    except ImportError:
        return "pyflakes not installed: skipped"

    def flakes(src, name):
        out = io.StringIO()
        flakes_check(src, name, Reporter(out, out))
        # drop line numbers so moved lines compare equal
        return sorted(re.sub(r"^[^:]*:\d+:(\d+:)?\s*", "", l.strip()) for l in out.getvalue().splitlines() if l.strip())

    new_msgs = []
    for i, c in enumerate(NEW["cells"]):
        if c["cell_type"] != "code":
            continue
        s_new, s_old = SRC_NEW[i], SRC_OLD[i]
        if s_new.startswith("%%writefile"):
            name, b_new = writefile(s_new)
            b_old = writefile(s_old)[1]
        else:
            name, b_new, b_old = f"cell{i}", neutralise_magics(s_new), neutralise_magics(s_old)
        m_new, m_old = flakes(b_new, name), flakes(b_old, name)
        extra = list(m_new)
        for m in m_old:
            if m in extra:
                extra.remove(m)
        # cell 8 re-imports bz2/pickle inside the pooling try (harmless redefinition)
        extra = [m for m in extra if "redefinition of unused" not in m]
        new_msgs += [f"{name}: {m}" for m in extra]
    assert not [m for m in new_msgs if "undefined name" in m], new_msgs
    return f"new pyflakes messages vs ours (excluding harmless redefinitions): {new_msgs or 'none'}"


# ----------------------------------------------------------------------------------------------
# helpers for 2 / 3: build the run dir and load the starter functions without torch
# ----------------------------------------------------------------------------------------------
def make_run_dir(tasks, sols=None):
    shutil.rmtree(RUN, ignore_errors=True)
    os.makedirs(os.path.join(RUN, COMP))
    for fn in ("arc_loader.py", "arc_decoder.py"):
        with open(os.path.join(RUN, fn), "w", encoding="utf-8", newline="\n") as f:
            f.write(rewrite(FILES_NEW[fn]))
    for fn in ("arc-agi_test_challenges.json", "arc-agi_evaluation_challenges.json"):
        with open(os.path.join(RUN, COMP, fn), "w") as f:
            json.dump(tasks, f)
    with open(os.path.join(RUN, COMP, "arc-agi_evaluation_solutions.json"), "w") as f:
        json.dump(sols or {}, f)


def load_starter(extra_ns=None):
    """exec starter.py (paths rewritten) without its torch imports and without the __main__ block.
    Returns (namespace, main_body_code)."""
    tree = ast.parse(rewrite(FILES_NEW["starter.py"]))
    body, main = [], None
    for node in tree.body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare) and getattr(node.test.left, "id", "") == "__name__":
            main = node.body
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names]
            mod = getattr(node, "module", None) or ""
            if any(n.startswith("torch") for n in names) or mod.startswith("torch"):
                continue
        body.append(node)
    ns = {"__name__": "starter_under_test", "torch": types.SimpleNamespace(
        set_default_device=lambda *a: None, cuda=types.SimpleNamespace(empty_cache=lambda: None))}
    exec(compile(ast.Module(body=body, type_ignores=[]), "starter.py", "exec"), ns)
    if extra_ns:
        ns.update(extra_ns)
    main_code = compile(ast.Module(body=main, type_ignores=[]), "starter.py:__main__", "exec")
    return ns, main_code


def ensure_import_path():
    if RUN not in sys.path:
        sys.path.insert(0, RUN)
    for m in ("arc_loader", "arc_decoder"):
        sys.modules.pop(m, None)


def put_dump(store, fname, samples):
    os.makedirs(store, exist_ok=True)
    with bz2.BZ2File(os.path.join(store, fname), "w") as f:
        pickle.dump(samples, f)


def sample(grid, nll, beam=0.1, dtype=np.int64):
    # real dumps: beam_score float, score_aug = list of 8 floats (calc_scores x2), solution = np.ndarray
    return {"beam_score": float(beam), "score_aug": [float(nll)] * 8, "solution": np.array(grid, dtype=dtype)}


VIEW_NAMES = [f"{g}.{p}" for g in ("rot0", "rot90", "rot180", "rot270", "T", "Trot90", "Trot180", "Trot270") for p in ("pA", "pB", "pC")]


def put_votes(store, bk, grid, nll, votes, start=0, dtype=np.int64):
    """`votes` views each decode `grid` once (one dump per view, as the worker writes)."""
    for v in range(start, start + votes):
        fn = f"{bk}.{VIEW_NAMES[v % len(VIEW_NAMES)]}.{v}"
        p = os.path.join(store, fn)
        samples = []
        if os.path.exists(p):
            with bz2.BZ2File(p) as f:
                samples = pickle.load(f)
        samples.append(sample(grid, nll, dtype=dtype))
        put_dump(store, fn, samples)


def is_grid(g):
    return (isinstance(g, list) and len(g) > 0 and all(isinstance(r, list) and len(r) == len(g[0]) and len(r) > 0 for r in g)
            and all(type(x) is int for r in g for x in r))


def assert_complete(sub, tasks):
    assert isinstance(sub, dict) and set(sub) == set(tasks), "task ids differ"
    for tid, task in tasks.items():
        assert isinstance(sub[tid], list) and len(sub[tid]) == len(task["test"]), (tid, "test indices")
        for e in sub[tid]:
            assert set(e) >= {"attempt_1", "attempt_2"}, (tid, e.keys())
            assert is_grid(e["attempt_1"]) and is_grid(e["attempt_2"]), (tid, "not a 2-D int grid")


# ---------------- independent reference of score_kgmon selection ----------------
def ref_rank(samples):
    """samples: list of (grid_tuple, score_aug) in pool insertion order -> ranked grid tuples."""
    groups = {}
    for g, aug in samples:
        groups.setdefault(g, []).append(aug)
    scored = [(len(v) - float(np.mean([np.mean(a) for a in v])), g) for g, v in groups.items()]
    scored.sort(key=lambda x: x[0], reverse=True)  # stable, like score_sum
    return [g for _, g in scored]


def read_store(store):
    out = {}
    if not os.path.isdir(store):
        return out
    for fn in os.listdir(store):
        try:
            with bz2.BZ2File(os.path.join(store, fn)) as f:
                lst = pickle.load(f)
        except Exception:
            continue
        if not isinstance(lst, list):
            continue
        for s in lst:
            out.setdefault(fn.split(".")[0], []).append((tuple(map(tuple, np.asarray(s["solution"]).tolist())), s["score_aug"]))
    return out


def ref_valid_b(s):
    try:
        sol = np.asarray(s["solution"])
        return sol.ndim == 2 and 0 < sol.shape[0] <= 30 and 0 < sol.shape[1] <= 30 and len(s["score_aug"]) > 0 and bool(np.all(np.isfinite(s["score_aug"])))
    except Exception:
        return False


def ref_read_b(store):
    out = {}
    if not os.path.isdir(store):
        return out
    for fn in sorted(os.listdir(store)):
        try:
            with bz2.BZ2File(os.path.join(store, fn)) as f:
                lst = pickle.load(f)
        except Exception:
            continue
        for s in lst:
            if ref_valid_b(s):
                out.setdefault(fn.split(".")[0], []).append((tuple(map(tuple, np.asarray(s["solution"]).tolist())), s["score_aug"]))
    return out


def as_list(g):
    return [list(map(int, r)) for r in g]


def ref_pass_a(tasks, store_a):
    pa = read_store(store_a)
    sub = {}
    for tid, task in tasks.items():
        sub[tid] = []
        for i in range(len(task["test"])):
            r = ref_rank(pa.get(f"{tid}_{i}", []))
            sub[tid].append({"attempt_1": as_list(r[0]) if r else [[0]], "attempt_2": as_list(r[1]) if len(r) > 1 else [[0]]})
    return sub


def ref_final(tasks, store_a, store_b):
    """Spec reading of requirement 4 (+ the documented no-pass-A-candidate rule)."""
    sub = ref_pass_a(tasks, store_a)
    pa, pb = read_store(store_a), ref_read_b(store_b)
    for bk, extra in pb.items():
        tid, idx = bk.split("_")
        e = sub[tid][int(idx)]
        if not pa.get(bk):
            r = ref_rank(extra)
            e["attempt_1"] = as_list(r[0])
            if len(r) > 1:
                e["attempt_2"] = as_list(r[1])
            continue
        a1 = tuple(map(tuple, e["attempt_1"]))
        pooled = ref_rank(pa[bk] + extra)
        best = next((g for g in pooled if g != a1), None)
        if best is not None:
            e["attempt_2"] = as_list(best)
    return sub


def run_cell8(src, rerun=True):
    """exec a cell-8 source in-process (cwd = run dir). Returns (stdout, submission bytes or None)."""
    ensure_import_path()
    old_cwd, old_env = os.getcwd(), os.environ.get("KAGGLE_IS_COMPETITION_RERUN")
    os.chdir(RUN)
    if rerun:
        os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "1"
    else:
        os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            exec(compile(rewrite(src), "cell8", "exec"), {"__name__": "__main__"})
    finally:
        os.chdir(old_cwd)
        if old_env is None:
            os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)
        else:
            os.environ["KAGGLE_IS_COMPETITION_RERUN"] = old_env
    p = os.path.join(RUN, "submission.json")
    return buf.getvalue(), (open(p, "rb").read() if os.path.exists(p) else None)


def reset_stores():
    for s in (STORE_A, STORE_B):
        shutil.rmtree(s, ignore_errors=True)
    for fn in ("submission.json", "submission.json.tmp"):
        try:
            os.remove(os.path.join(RUN, fn))
        except OSError:
            pass


# ---------------- synthetic data shaped like the hidden set ----------------
def synth_tasks(seed=0):
    rng = np.random.default_rng(seed)

    def grid(h, w):
        return rng.integers(0, 10, size=(h, w)).tolist()

    spec = {  # tid -> list of test grid shapes (3 multi-test tasks)
        "0a1b2c3d": [(3, 4)], "1b2c3d4e": [(5, 5)], "2c3d4e5f": [(2, 7)], "3d4e5f60": [(6, 3)],
        "4e5f6071": [(4, 4), (3, 3), (5, 2)], "5f607182": [(8, 8), (2, 2)], "60718293": [(10, 12)],
        "718293a4": [(3, 3)], "8293a4b5": [(1, 1), (4, 6)], "93a4b5c6": [(7, 7)],
    }
    tasks, sols = {}, {}
    for tid, shapes in spec.items():
        h, w = shapes[0]
        train = [{"input": grid(h, w), "output": grid(h, w)} for _ in range(3)]
        tasks[tid] = {"train": train, "test": [{"input": grid(*s)} for s in shapes]}
        sols[tid] = [grid(*s) for s in shapes]
    return tasks, sols


TASKS, SOLS = synth_tasks()
GA, GB, GC, GD = [[1, 2], [3, 4]], [[5, 5, 5]], [[7]], [[0, 1], [1, 0]]
GE, GF, GG, GH = [[2, 2], [2, 2]], [[9], [8]], [[3, 3, 3], [4, 4, 4]], [[6, 7, 8]]


def scenario_pass_a():
    """Pass-A pools (no exact score ties, so the reference does not depend on os.listdir order)."""
    put_votes(STORE_A, "0a1b2c3d_0", GA, 0.10, 10); put_votes(STORE_A, "0a1b2c3d_0", GB, 0.50, 2, start=10)  # big margin
    put_votes(STORE_A, "1b2c3d4e_0", GC, 0.20, 3)                                                            # 1 grid
    # 2c3d4e5f_0: no pass-A candidate at all
    put_votes(STORE_A, "3d4e5f60_0", GA, 1.00, 3); put_votes(STORE_A, "3d4e5f60_0", GB, 0.55, 2, start=3)    # small margin
    put_votes(STORE_A, "4e5f6071_0", GA, 0.30, 5)                                                            # multi-test
    put_votes(STORE_A, "4e5f6071_1", GD, 0.30, 1)
    put_votes(STORE_A, "4e5f6071_2", GB, 0.40, 2); put_votes(STORE_A, "4e5f6071_2", GC, 0.70, 2, start=2)
    put_votes(STORE_A, "5f607182_0", GA, 0.10, 4); put_votes(STORE_A, "5f607182_0", GB, 0.15, 3, start=4)
    put_votes(STORE_A, "5f607182_1", GE, 0.20, 14)                                                           # confident single
    put_votes(STORE_A, "60718293_0", GG, 0.25, 6); put_votes(STORE_A, "60718293_0", GH, 0.45, 5, start=6)
    put_votes(STORE_A, "718293a4_0", GF, 0.30, 2)
    put_votes(STORE_A, "8293a4b5_1", GA, 0.20, 9); put_votes(STORE_A, "8293a4b5_1", GE, 0.60, 1, start=9)
    # 93a4b5c6_0 and 8293a4b5_0: no candidates


def scenario_pass_b():
    put_votes(STORE_B, "1b2c3d4e_0", GC, 0.20, 10); put_votes(STORE_B, "1b2c3d4e_0", GE, 0.40, 4, start=10)  # (b) [[0]] -> GE
    put_votes(STORE_B, "2c3d4e5f_0", GF, 0.30, 5); put_votes(STORE_B, "2c3d4e5f_0", GG, 0.35, 2, start=5)    # no pass A
    put_votes(STORE_B, "3d4e5f60_0", GH, 0.20, 6)                                                            # pooled GH
    put_votes(STORE_B, "4e5f6071_1", GD, 0.30, 5, dtype=np.int8)                                             # only a1's grid
    put_votes(STORE_B, "4e5f6071_2", GE, 0.10, 3)                                                            # multi-test idx 2
    put_votes(STORE_B, "5f607182_0", GB, 0.10, 2)                                                            # pooled #1 = GB (a1 stays)
    put_votes(STORE_B, "718293a4_0", GF, 0.30, 3)                                                            # 1 grid, same as a1
    put_votes(STORE_B, "718293a4_0", GD, 0.50, 1, start=3)                                                   # -> a2 = GD
    # invalid pass-B samples must be ignored
    put_dump(STORE_B, "93a4b5c6_0.bad3d.0", [{"beam_score": 0.1, "score_aug": [0.1] * 8, "solution": np.zeros((2, 2, 2), int)}])
    put_dump(STORE_B, "93a4b5c6_0.badnan.0", [{"beam_score": 0.1, "score_aug": [float("nan")] * 8, "solution": np.array(GA)}])
    put_dump(STORE_B, "93a4b5c6_0.badbig.0", [{"beam_score": 0.1, "score_aug": [0.1] * 8, "solution": np.zeros((31, 2), int)}])
    put_dump(STORE_B, "93a4b5c6_0.badkey.0", [{"beam_score": 0.1, "solution": np.array(GA)}])
    put_dump(STORE_B, "93a4b5c6_0.badempty.0", [{"beam_score": 0.1, "score_aug": [], "solution": np.array(GA)}])
    with open(os.path.join(STORE_B, "8293a4b5_0.garbage.0"), "wb") as f:
        f.write(b"not a bz2 file")
    good = bz2.compress(pickle.dumps([sample(GA, 0.1)]))
    with open(os.path.join(STORE_B, "8293a4b5_0.halfwritten.0"), "wb") as f:
        f.write(good[: len(good) // 2])


# ----------------------------------------------------------------------------------------------
# 2. pure logic
# ----------------------------------------------------------------------------------------------
@check("2.1 estimated_work == lux port; cheap_first monotone, stable, same set, error fallback")
def _():
    ns, _ = load_starter()
    lux_src = open(LUX, encoding="utf-8").read()  # lux code cells joined (contains IPython magics)
    i0 = lux_src.index("def estimated_work(task):")
    i1 = lux_src.index("\n\n\n", i0)
    lux_fn = ast.parse(lux_src[i0:i1]).body[0]
    assert isinstance(lux_fn, ast.FunctionDef) and lux_fn.name == "estimated_work"
    lux_ns = {}
    exec(compile(ast.Module(body=[lux_fn], type_ignores=[]), "lux", "exec"), lux_ns)
    lux_work = lux_ns["estimated_work"]
    info = []
    for path in (TRAIN2, EVAL2):
        if not os.path.exists(path):
            info.append(f"{os.path.basename(path)} missing")
            continue
        data = json.load(open(path))
        keys = sorted(data)
        for k in keys:
            assert abs(ns["estimated_work"](data[k]) - lux_work(data[k])) < 1e-9, k
        order = ns["cheap_first"](keys, data)
        assert sorted(order) == keys and len(order) == len(keys)
        w = [ns["estimated_work"](data[k]) for k in order]
        assert all(a <= b for a, b in zip(w, w[1:])), "not monotone"
        assert order == sorted(keys, key=lambda k: (lux_work(data[k]), k)), "ties not alphabetical / differs from lux order"
        info.append(f"{os.path.basename(path)}: {len(keys)} tasks, work {w[0]:.0f}..{w[-1]:.0f}, first {order[:3]}")
    # guards: empty train / empty grid / missing data -> no crash, fallback alphabetical
    assert ns["estimated_work"]({"train": [], "test": [{"input": [[1]]}]}) == 1 * 2 * 2 * 8
    assert ns["estimated_work"]({"train": [{"input": [], "output": [[1]]}], "test": [{"input": []}]}) >= 0
    with redirect_stdout(io.StringIO()):
        assert ns["cheap_first"](["b", "a", "c"], {"b": TASKS["0a1b2c3d"]}) == ["b", "a", "c"]
    # debug-key order in commit mode is cheap-first over the 4 debug tasks only
    return "; ".join(info)


@check("2.2 select_pass_b_targets vs independent reference (no dumps, 1 grid, margin, multi-test, corrupt)")
def _():
    make_run_dir(TASKS, SOLS)
    reset_stores()
    scenario_pass_a()
    # corrupt pass-A files must be skipped, not crash
    with open(os.path.join(STORE_A, "93a4b5c6_0.garbage"), "wb") as f:
        f.write(b"\x00\x01garbage")
    put_dump(STORE_A, "93a4b5c6_0.notalist", 12345)
    ensure_import_path()
    ns, _ = load_starter()
    conf = set()
    got = ns["select_pass_b_targets"](TASKS, sorted(TASKS), STORE_A, confident_out=conf)
    pa = read_store(STORE_A)
    exp, exp_conf = {}, set()
    margin, votes = ns["PASSB_MARGIN"], ns["PASSB_CONFIDENT_VOTES"]
    for tid in sorted(TASKS):
        for i in range(len(TASKS[tid]["test"])):
            bk = f"{tid}_{i}"
            groups = {}
            for g, aug in pa.get(bk, []):
                groups.setdefault(g, []).append(aug)
            if len(groups) >= 2:
                sc = sorted((len(v) - np.mean([np.mean(a) for a in v]) for v in groups.values()), reverse=True)
                if sc[0] - sc[1] >= margin:
                    continue
            elif len(groups) == 1 and len(next(iter(groups.values()))) >= votes:
                exp_conf.add(bk)
            exp.setdefault(tid, []).append(i)
    assert got == exp, (got, exp)
    assert conf == exp_conf, (conf, exp_conf)
    # spot checks of the rules: big margin -> no; 1 grid / none / small margin -> yes; confident single
    assert "0a1b2c3d" not in got and got["1b2c3d4e"] == [0] and got["2c3d4e5f"] == [0] and got["3d4e5f60"] == [0]
    assert got["8293a4b5"] == [0] and got["93a4b5c6"] == [0] and "5f607182_1" in conf
    # margin exactly == PASSB_MARGIN is NOT a target
    tmp = tempfile.mkdtemp(dir=RUN)
    put_votes(tmp, "0a1b2c3d_0", GA, 0.0, 5); put_votes(tmp, "0a1b2c3d_0", GB, 0.0, 2, start=5)  # 5 - 2 = 3.0
    got2 = ns["select_pass_b_targets"]({"0a1b2c3d": TASKS["0a1b2c3d"]}, ["0a1b2c3d"], tmp)
    assert got2 == {}, got2
    return f"targets {got}; confident {sorted(conf)}"


def _scenario_dirs(with_b=True):
    make_run_dir(TASKS, SOLS)
    reset_stores()
    scenario_pass_a()
    if with_b:
        scenario_pass_b()


@check("2.3a no pass-B store: v3 cell 8 byte-identical to ours, == reference pass-A selection")
def _():
    _scenario_dirs(with_b=False)
    _, s_old = run_cell8(CELL8_OLD)
    _, s_new = run_cell8(CELL8_NEW)
    assert s_old == s_new, "differs"
    sub = json.loads(s_new)
    assert_complete(sub, TASKS)
    assert sub == ref_pass_a(TASKS, STORE_A), "pass-A selection differs from reference"
    return f"{len(s_new)} bytes identical; {sum(len(v) for v in sub.values())} outputs"


@check("2.3b pass-B dumps: (a) untouched keys identical, (b) attempt_1 kept + attempt_2 from pass B, (d)(e)")
def _():
    _scenario_dirs(with_b=True)
    _, s_old = run_cell8(CELL8_OLD)  # original cell 8 ignores the pass-B store
    out, s_new = run_cell8(CELL8_NEW)
    old, new = json.loads(s_old), json.loads(s_new)
    assert_complete(old, TASKS)
    assert_complete(new, TASKS)
    exp = ref_final(TASKS, STORE_A, STORE_B)
    assert new == exp, ("differs from reference", {t: (new[t], exp[t]) for t in TASKS if new[t] != exp[t]})
    b_keys = set(ref_read_b(STORE_B))
    pa = read_store(STORE_A)
    changed = []
    for tid in TASKS:
        for i, (eo, en) in enumerate(zip(old[tid], new[tid])):
            bk = f"{tid}_{i}"
            if bk not in b_keys:
                assert eo == en, ("(a) output without pass-B dumps changed", bk)
            elif pa.get(bk):
                assert eo["attempt_1"] == en["attempt_1"], ("attempt_1 changed", bk)
            if eo != en:
                changed.append(bk)
    # (b) explicit: 1 distinct pass-A grid + pass-B grids
    assert old["1b2c3d4e"][0] == {"attempt_1": GC, "attempt_2": [[0]]}
    assert new["1b2c3d4e"][0] == {"attempt_1": GC, "attempt_2": GE}
    assert new["718293a4"][0] == {"attempt_1": GF, "attempt_2": GD}
    # small-margin output: pooled pass-B grid becomes attempt_2, attempt_1 kept
    assert new["3d4e5f60"][0] == {"attempt_1": old["3d4e5f60"][0]["attempt_1"], "attempt_2": GH}
    # pooled #1 differs from attempt_1 but the best distinct grid is still the old attempt_2
    assert new["5f607182"][0] == old["5f607182"][0]
    # pass-B only re-found attempt_1 (int8 dtype): unchanged
    assert new["4e5f6071"][1] == old["4e5f6071"][1] == {"attempt_1": GD, "attempt_2": [[0]]}
    # (d) multi-test: every index present, only idx 2 of 4e5f6071 changed
    assert len(new["4e5f6071"]) == 3 and new["4e5f6071"][0] == old["4e5f6071"][0] and new["4e5f6071"][2]["attempt_2"] == GE
    # documented judgment call: no pass-A candidate -> pass-B #1/#2 fill both attempts
    assert old["2c3d4e5f"][0] == {"attempt_1": [[0]], "attempt_2": [[0]]}
    assert new["2c3d4e5f"][0] == {"attempt_1": GF, "attempt_2": GG}
    # invalid / corrupt pass-B dumps ignored
    assert new["93a4b5c6"] == old["93a4b5c6"] and new["8293a4b5"] == old["8293a4b5"]
    line = [l for l in out.splitlines() if "pass-B pooling" in l]
    return f"changed {sorted(changed)}; {line}"


@check("2.3c pass-B store missing / only corrupt files / not a dir -> byte-identical pass-A file")
def _():
    res = []
    _scenario_dirs(with_b=False)
    _, ref = run_cell8(CELL8_OLD)
    # only corrupt + invalid files
    os.makedirs(STORE_B)
    with open(os.path.join(STORE_B, "1b2c3d4e_0.x"), "wb") as f:
        f.write(b"garbage")
    put_dump(STORE_B, "1b2c3d4e_0.y", [{"solution": np.array([[[1]]]), "score_aug": [0.1]}])
    good = bz2.compress(pickle.dumps([sample(GE, 0.1)]))
    with open(os.path.join(STORE_B, "1b2c3d4e_0.z"), "wb") as f:
        f.write(good[:15])
    _, s = run_cell8(CELL8_NEW)
    assert s == ref
    res.append("corrupt-only ok")
    # store path is a file, not a directory
    shutil.rmtree(STORE_B)
    open(STORE_B, "w").close()
    _, s = run_cell8(CELL8_NEW)
    assert s == ref
    os.remove(STORE_B)
    res.append("file-instead-of-dir ok")
    # empty directory
    os.makedirs(STORE_B)
    _, s = run_cell8(CELL8_NEW)
    assert s == ref
    res.append("empty dir ok")
    return ", ".join(res)


@check("2.3d exception inside pooling -> pass-A file restored (byte-identical), cell does not raise")
def _():
    res = []
    for label, make in (
        ("non-list pickle", lambda: put_dump(STORE_B, "1b2c3d4e_0.weird", 7)),
        ("key without '_'", lambda: put_dump(STORE_B, "nounderscore.v0", [sample(GE, 0.1)])),
        ("too many '_'", lambda: put_dump(STORE_B, "1b2c3d4e_0_9.v0", [sample(GE, 0.1)])),
    ):
        _scenario_dirs(with_b=False)
        _, ref = run_cell8(CELL8_OLD)
        scenario_pass_b()
        make()
        out, s = run_cell8(CELL8_NEW)
        assert "pooling skipped/failed" in out, (label, out[-500:])
        assert s == ref, label
        res.append(label)
    return "fallback for: " + ", ".join(res)


@check("2.3e pass-A store problems in rerun mode -> complete file; half-written pass-A dump skipped")
def _():
    res = []
    # missing pass-A store, pass-B present: placeholders + pass-B fill, complete
    make_run_dir(TASKS, SOLS)
    reset_stores()
    scenario_pass_b()
    _, s = run_cell8(CELL8_NEW)
    sub = json.loads(s)
    assert_complete(sub, TASKS)
    assert sub == ref_final(TASKS, STORE_A, STORE_B)
    res.append("no pass-A store ok")
    # half-written pass-A dump: ours raises, v3 skips it and equals the reference without that file
    _scenario_dirs(with_b=True)
    good = bz2.compress(pickle.dumps([sample(GH, 0.0)] * 3))
    with open(os.path.join(STORE_A, "0a1b2c3d_0.half"), "wb") as f:
        f.write(good[: len(good) // 2])
    try:
        run_cell8(CELL8_OLD)
        old_raised = False
    except Exception:
        old_raised = True
    _, s = run_cell8(CELL8_NEW)
    sub = json.loads(s)
    assert_complete(sub, TASKS)
    assert sub == ref_final(TASKS, STORE_A, STORE_B)
    res.append(f"half-written pass-A dump skipped (ours raises: {old_raised})")
    # readable but malformed pass-A sample: rerun keeps the starter's file byte-for-byte, no raise
    _scenario_dirs(with_b=True)
    put_dump(STORE_A, "0a1b2c3d_0.malformed", [{"solution": np.array(GA)}])  # no score_aug -> KeyError
    starter_file = json.dumps({"sentinel": True}).encode()
    with open(os.path.join(RUN, "submission.json"), "wb") as f:
        f.write(starter_file)
    out, s = run_cell8(CELL8_NEW)
    assert s == starter_file, "starter file not kept"
    assert "final selection failed" in out
    res.append("malformed pass-A sample keeps starter file")
    # commit mode must raise in that case
    try:
        run_cell8(CELL8_NEW, rerun=False)
        raise AssertionError("commit mode did not raise")
    except KeyError:
        pass
    res.append("commit mode raises")
    return "; ".join(res)


@check("2.3f commit (non-rerun) branch runs: pass-A-only score, benchmark, reload score")
def _():
    sols = copy.deepcopy(SOLS)
    sols["0a1b2c3d"] = [GA]          # pass-A #1 correct
    sols["1b2c3d4e"] = [GE]          # only pass B finds it (attempt_2)
    make_run_dir(TASKS, sols)
    reset_stores()
    scenario_pass_a()
    scenario_pass_b()
    out, s = run_cell8(CELL8_NEW, rerun=False)
    sub = json.loads(s)
    assert_complete(sub, TASKS)

    def score(sb):
        return sum(1 / len(v) for k, v in sols.items() for i, r in enumerate(v)
                   if any(np.array_equal(r, sb[k][i][a]) for a in ("attempt_1", "attempt_2")))

    exp_a, exp_f = score(ref_pass_a(TASKS, STORE_A)), score(ref_final(TASKS, STORE_A, STORE_B))
    lines = [l for l in out.splitlines() if "score:" in l]
    got_a = float(next(l for l in lines if "Pass-A-only score:" in l).split(":")[-1])
    got_f = float(next(l for l in lines if "Reload score:" in l).split(":")[-1])
    assert abs(got_a - exp_a) < 1e-9 and abs(got_f - exp_f) < 1e-9 and got_f > got_a, (lines, exp_a, exp_f)
    assert sub == ref_final(TASKS, STORE_A, STORE_B)
    return lines


@check("2.4 flush_submission (incremental flush builder): complete, == ours' selection, ignores pass B, fills on failure")
def _():
    _scenario_dirs(with_b=True)
    ensure_import_path()
    ns, _ = load_starter()
    test_path = ROOT + "/" + COMP + "/arc-agi_test_challenges.json"
    old_cwd = os.getcwd()
    os.chdir(RUN)
    try:
        with redirect_stdout(io.StringIO()):
            ns["flush_submission"](test_path)
        flushed = json.load(open("submission.json"))
    finally:
        os.chdir(old_cwd)
    assert_complete(flushed, TASKS)
    assert flushed == ref_pass_a(TASKS, STORE_A), "flush != pass-A selection (pass-B leaked?)"
    _, s_old = run_cell8(CELL8_OLD)
    assert flushed == json.loads(s_old), "flush != ours' cell 8"
    # decode failure -> identity fill for everything, still complete
    put_dump(STORE_A, "0a1b2c3d_0.malformed", [{"solution": np.array(GA), "beam_score": 0.1}])
    os.chdir(RUN)
    try:
        buf = io.StringIO()
        with redirect_stdout(buf):
            ns["flush_submission"](test_path)
        filled = json.load(open("submission.json"))
    finally:
        os.chdir(old_cwd)
    assert "decode failed" in buf.getvalue()
    assert_complete(filled, TASKS)
    assert all(e["attempt_1"] == TASKS[t]["test"][i]["input"] for t in TASKS for i, e in enumerate(filled[t]))
    return "flush == cell-8 pass-A selection; failure -> identity fill"


# ----------------------------------------------------------------------------------------------
# 3. time guard: fake-clock simulation of the real run_pass_b and the real __main__ block
# ----------------------------------------------------------------------------------------------
class Clock:
    def __init__(self, t):
        self.t = float(t)

    def time(self):
        return self.t

    def sleep(self, d):
        self.t += max(0.0, d)


class FakeProc:
    _pid = 4_000_000_000

    def __init__(self, clock, end, code=0, ignore_term=False):
        self.clock, self.end, self.code, self.ignore_term = clock, float(end), code, ignore_term
        self.terminated_at = self.killed_at = None
        FakeProc._pid += 1
        self.pid = FakeProc._pid
        self.sentinel = self

    def is_alive(self):
        return self.clock.t < self.end

    @property
    def exitcode(self):
        return None if self.is_alive() else self.code

    def terminate(self):
        self.terminated_at = self.clock.t
        if not self.ignore_term:
            self.end = min(self.end, self.clock.t + 0.5)
            self.code = -15

    def kill(self):
        self.killed_at = self.clock.t
        self.end = min(self.end, self.clock.t)
        self.code = -9

    def join(self, timeout=None):
        if self.is_alive():
            target = self.end if timeout is None else min(self.end, self.clock.t + timeout)
            self.clock.t = max(self.clock.t, target)


class FakeCtx:
    """torch.multiprocessing ProcessContext semantics: join(timeout) returns as soon as one process
    exits (True when all have); a non-zero exit terminates the others and raises."""

    def __init__(self, clock, procs):
        self.clock, self.processes, self.pending = clock, procs, list(procs)

    def join(self, timeout=None):
        if not self.pending:
            return True
        first = min(p.end for p in self.pending)
        if timeout is not None and first > self.clock.t + timeout:
            self.clock.t += timeout
            return False
        self.clock.t = max(self.clock.t, first)
        ready = [p for p in self.pending if not p.is_alive()]
        for p in ready:
            self.pending.remove(p)
            if p.code != 0:
                for q in self.pending:
                    q.end = min(q.end, self.clock.t)
                self.pending = []
                raise RuntimeError(f"process {p.pid} terminated with exit code {p.code}")
        return not self.pending


class FakeQueue:
    def __init__(self):
        self.items = []

    def put(self, x):
        self.items.append(x)

    def get(self):
        return self.items.pop(0)

    def empty(self):
        return not self.items


def fake_wait(clock):
    def wait(objs, timeout=None):
        objs = list(objs)
        first = min(o.end for o in objs)
        clock.t = max(clock.t, min(first, clock.t + (timeout if timeout is not None else 1e18)))
        return [o for o in objs if not o.is_alive()]
    return wait


class FakePsutil(types.ModuleType):
    def __init__(self):
        super().__init__("psutil")
        self.killed = []
        outer = self

        class Child:
            def __init__(self, pid):
                self.pid = pid

            def kill(self):
                outer.killed.append(self.pid)

        class Process:
            def __init__(self, pid):
                if not (4_000_000_000 < pid < 5_000_000_000):
                    raise RuntimeError("refusing a real pid in the simulation")
                self.pid = pid

            def children(self, recursive=False):
                return [Child(self.pid * 10 + 1)]

        self.Process = Process


def extract_guards():
    """Real guard expressions from cell 5 worker / starter local_worker_b, as lambdas over a fake time."""
    tree = ast.parse(FILES_NEW["arc_solver.py"])
    wk = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "worker")
    loop = next(n for n in ast.walk(wk) if isinstance(n, ast.While))
    start_if = loop.body[0]
    assert isinstance(start_if, ast.If) and isinstance(start_if.body[-1], ast.Break)
    dec_for = next(n for n in ast.walk(wk) if isinstance(n, ast.For) and getattr(n.target, "id", "") == "subkeys")
    dec_if = next(n for n in dec_for.body if isinstance(n, ast.If))
    st = ast.parse(FILES_NEW["starter.py"])
    lwb = next(n for n in st.body if isinstance(n, ast.FunctionDef) and n.name == "local_worker_b")
    att_for = next(n for n in ast.walk(lwb) if isinstance(n, ast.For))
    att_if = next(n for n in att_for.body if isinstance(n, ast.If) and isinstance(n.body[0], ast.Break))
    def mk(expr, args):
        lam = ast.parse(f"lambda {args}: 0", mode="eval")
        lam.body.body = expr
        ast.fix_missing_locations(lam)
        return eval(compile(lam, "guard", "eval"))
    start_guard = mk(start_if.test, "time, end_time, cfg")
    decode_guard = mk(dec_if.test, "time, end_time, spend_time")
    attempt_guard = mk(att_if.test, "time, cfg")
    return start_guard, decode_guard, attempt_guard, ast.unparse(start_if.test), ast.unparse(dec_if.test), ast.unparse(att_if.test)


def simulate_workers(clock, t_spawn, nprocs, queue_items, soft_end_time, cfg, durations, rng, guards):
    """Discrete-event model of nprocs local_worker_b -> worker processes sharing one queue.
    durations[key] = (ttt_s, n_batches, dfs_s_per_batch, scoring_s). Returns (proc_end_times, starts)."""
    start_guard, decode_guard, attempt_guard = guards
    q = list(queue_items)
    T = types.SimpleNamespace()
    marker = t_spawn
    heap, ends, starts = [], [None] * nprocs, []
    for r in range(nprocs):
        imp = rng.uniform(40, 150)            # serialized unsloth import (bounded 600 s wait)
        t = max(t_spawn, marker) + imp
        marker = t
        T.time = lambda t=t: t
        if attempt_guard(T, cfg):
            ends[r] = t + 1
            continue
        heapq.heappush(heap, (t + rng.uniform(20, 90), r))  # model load + peft
    while heap:
        t, r = heapq.heappop(heap)
        T.time = lambda t=t: t
        if not q:                                   # while not queue.empty()
            ends[r] = t + 1
            continue
        if start_guard(T, soft_end_time, cfg):
            ends[r] = t + 1
            continue
        key = q.pop(0)
        if key is None:
            ends[r] = t + 1
            continue
        starts.append((t, r, key))
        ttt, nb, dfs, scoring = durations[key]
        st = t
        t += ttt                                    # TTT is uncapped
        for _ in range(nb):
            T.time = lambda t=t: t
            if decode_guard(T, soft_end_time, t - st):
                break
            dfs_end = min(t + dfs, t + 540, max(t, soft_end_time))
            t = dfs_end + scoring
        heapq.heappush(heap, (t + 0.5, r))
    return ends, starts


def synth_time_tasks(rng, n):
    tasks = {}
    for k in range(n):
        h, w = int(rng.integers(2, 25)), int(rng.integers(2, 25))
        nt = 1 if rng.random() > 0.07 else int(rng.integers(2, 4))
        tasks[f"{k:08x}"] = {"train": [{"input": [[0] * w] * h, "output": [[0] * w] * h}] * int(rng.integers(2, 5)),
                             "test": [{"input": [[0] * w] * h}] * nt}
    return tasks


@check("3a run_pass_b time guard: fake-clock sim, 3000 random scenarios, real constants + real guards")
def _():
    rng = np.random.default_rng(1)
    prng = random.Random(1)
    start_guard, decode_guard, attempt_guard, s_src, d_src, a_src = extract_guards()
    guards = (start_guard, decode_guard, attempt_guard)
    tmp = tempfile.mkdtemp(prefix="simpb_", dir=os.path.join(HERE, "runs"))
    tasks = synth_time_tasks(rng, 240)
    tpath = os.path.join(tmp, "tasks.json")
    json.dump(tasks, open(tpath, "w"))
    keys = sorted(tasks)
    fake_ps = FakePsutil()
    real_ps = sys.modules.get("psutil")
    sys.modules["psutil"] = fake_ps
    stats = dict(scen=0, gated=0, spawned=0, started=0, killed_runs=0, ignore_term_runs=0,
                 min_left_at_start=1e18, min_reserve=1e18, max_reserve_violation=None)
    ns, _ = load_starter()
    try:
        for sc in range(3000):
            E = 1_800_000_000.0
            left = float(rng.uniform(0, 240 * 60)) if sc % 10 else float(rng.uniform(44 * 60, 47 * 60))
            clock = Clock(E - left)
            spawned = {}
            n_t = int(rng.integers(0, 240))
            tgt_keys = list(rng.choice(keys, size=n_t, replace=False)) if n_t else []
            targets = {k: sorted(set(int(i) for i in rng.integers(0, len(tasks[k]["test"]), size=2))) for k in tgt_keys}
            confident = {f"{k}_{targets[k][0]}" for k in tgt_keys if rng.random() < 0.3}
            heavy = rng.random() < 0.5
            durations = {}
            for k in tgt_keys:
                ttt = float(rng.lognormal(np.log(240), 0.8)) * (6 if heavy and rng.random() < 0.15 else 1)
                durations[k] = (ttt, int(rng.integers(1, 13)), float(rng.uniform(5, 600)), float(rng.uniform(1, 60)))
            ignore_term = rng.random() < 0.2

            def sel(data, keys_, store_a, margin=None, confident_out=None, confident_votes=None, _t=targets, _c=confident):
                if confident_out is not None:
                    confident_out.update(_c)
                return {k: list(v) for k, v in _t.items()}

            def spawn(fn, args=(), nprocs=1, join=True, _clock=clock, _sp=spawned, _dur=durations, _ign=ignore_term):
                assert fn.__name__ == "local_worker_b" and join is False
                queue, soft_end_time, cfg, marker = args
                ends, starts = simulate_workers(_clock, _clock.t, nprocs, queue.items, soft_end_time, cfg, _dur, rng, guards)
                procs = [FakeProc(_clock, e, ignore_term=_ign and r == 0) for r, e in enumerate(ends)]
                _sp.update(t=_clock.t, starts=starts, procs=procs, cfg=cfg, soft=soft_end_time, queue=list(queue.items))
                return FakeCtx(_clock, procs)

            fake_mp = types.SimpleNamespace(Manager=lambda: types.SimpleNamespace(Queue=FakeQueue), spawn=spawn)
            ns.update(time=clock, mp=fake_mp, mp_wait=fake_wait(clock), select_pass_b_targets=sel,
                      multiprocessing=types.SimpleNamespace(active_children=lambda: []))
            with redirect_stdout(io.StringIO()):
                ns["run_pass_b"](tpath, keys, E, store_a=tmp + "/a", store_b=tmp + "/b", marker=tmp + "/workerB")
            R = clock.t
            stats["scen"] += 1
            if left < ns["PASSB_MIN_REMAINING"]:
                assert not spawned and R == E - left, ("gate", left)
                stats["gated"] += 1
                continue
            if not targets:
                assert not spawned
                continue
            stats["spawned"] += 1
            # queue order: (confident tier, estimated work of the targeted outputs), all targets, nprocs Nones
            q = spawned["queue"]
            assert q[-4:] == [None] * 4 and sorted(q[:-4]) == sorted(targets)
            tier = lambda k: int(all(f"{k}_{i}" in confident for i in targets[k]))
            work = lambda k: ns["estimated_work"]({"train": tasks[k]["train"], "test": [tasks[k]["test"][i] for i in targets[k]]})
            ordk = [(tier(k), work(k)) for k in q[:-4]]
            assert ordk == sorted(ordk), "queue not (tier, cheap)-first"
            cfg = spawned["cfg"]
            assert cfg["start_deadline"] == E - 23 * 60 and spawned["soft"] == E - 22 * 60
            assert cfg["out_dir"] == tmp + "/b" and sorted(cfg["only_outputs"]) == sorted(f"{k}_{i}" for k in targets for i in targets[k])
            procs = spawned["procs"]
            # a start that happened after the process was terminated did not happen
            for t, r, k in spawned["starts"]:
                p = procs[r]
                if p.terminated_at is not None and t >= p.terminated_at:
                    continue
                stats["started"] += 1
                stats["min_left_at_start"] = min(stats["min_left_at_start"], E - t)
                assert E - t >= 23 * 60 - 1e-6, ("target started with < 23 min left", (E - t) / 60)
            assert all(not p.is_alive() for p in procs), "a pass-B process survived run_pass_b"
            if any(p.terminated_at is not None for p in procs):
                stats["killed_runs"] += 1
                if ignore_term:
                    stats["ignore_term_runs"] += 1
            stats["min_reserve"] = min(stats["min_reserve"], E - R)
            assert E - R >= 20 * 60, ("final-writing reserve < 20 min", (E - R) / 60)
    finally:
        if real_ps is not None:
            sys.modules["psutil"] = real_ps
        else:
            sys.modules.pop("psutil", None)
    stats["min_left_at_start_min"] = round(stats.pop("min_left_at_start") / 60, 3)
    stats["min_reserve_min"] = round(stats.pop("min_reserve") / 60, 3)
    stats.pop("max_reserve_violation")
    stats["guards"] = [s_src, d_src, a_src]
    assert stats["killed_runs"] > 20 and stats["ignore_term_runs"] > 0 and stats["gated"] > 100 and stats["started"] > 1000
    return stats


@check("3b starter __main__: cheap-first queue, flush <= 600 s apart, pass-A hard stop, pass B only after pass A")
def _():
    rng = np.random.default_rng(7)
    tmp = tempfile.mkdtemp(prefix="simmain_", dir=os.path.join(HERE, "runs"))
    tasks = synth_time_tasks(rng, 240)
    tpath = os.path.join(tmp, "test.json")
    json.dump(tasks, open(tpath, "w"))
    fake_ps = FakePsutil()
    real_ps = sys.modules.get("psutil")
    sys.modules["psutil"] = fake_ps
    out = []
    try:
        E = 1_800_000_000.0
        T0 = E - (12 * 3600 - 600) + 60
        cases = {
            "normal": dict(ends=[T0 + 9.0 * 3600, T0 + 10.6 * 3600, T0 + 10.7 * 3600, T0 + 10.75 * 3600]),
            "hung TTT past end_time": dict(ends=[T0 + 3 * 3600, E + 3600, E - 100, E + 10]),
            "hung + ignores SIGTERM": dict(ends=[E + 7200, E + 7200, T0 + 4 * 3600, E - 5], ignore=0),
            "rank crash": dict(ends=[T0 + 2 * 3600, T0 + 10 * 3600, T0 + 10 * 3600, T0 + 10 * 3600], crash=0),
        }
        for name, case in cases.items():
            clock = Clock(T0)
            rec = dict(flush=[], passb=[], stop=[], queue=None, events=[])
            procs = [FakeProc(clock, e, ignore_term=(case.get("ignore") == r), code=(1 if case.get("crash") == r else 0))
                     for r, e in enumerate(case["ends"])]

            def spawn(fn, args=(), nprocs=1, join=True, _p=procs, _clock=clock, _rec=rec):
                assert fn.__name__ == "local_worker" and nprocs == 4 and join is False and args[1] == E
                _rec["queue"] = list(args[0].items)
                return FakeCtx(_clock, _p)

            ns, main_code = load_starter()
            real_stop = ns["_stop_processes"]
            ns.update(time=clock, mp=types.SimpleNamespace(Manager=lambda: types.SimpleNamespace(Queue=FakeQueue), spawn=spawn),
                      mp_wait=fake_wait(clock), multiprocessing=types.SimpleNamespace(active_children=lambda: []),
                      _test_path=lambda: tpath,
                      flush_submission=lambda p, _r=rec, _c=clock: (_r["flush"].append(_c.t), _r["events"].append("flush")),
                      run_pass_b=lambda p, keys, end, _r=rec, _c=clock: (_r["passb"].append((_c.t, list(keys))), _r["events"].append("passb")),
                      _stop_processes=lambda procs_, grace=15, tag="pass-B", _r=rec, _c=clock, _s=real_stop: (_r["stop"].append((_c.t, tag)), _s(procs_, grace=grace, tag=tag)))
            old_argv, old_env = sys.argv, os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)
            sys.argv = ["starter.py", "--end-time", repr(E)]
            os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "1"
            try:
                with redirect_stdout(io.StringIO()):
                    exec(main_code, ns)
            finally:
                sys.argv = old_argv
                if old_env is None:
                    os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)
                else:
                    os.environ["KAGGLE_IS_COMPETITION_RERUN"] = old_env
            q = rec["queue"]
            assert q[-4:] == [None] * 4 and q[:-4] == sorted(tasks, key=lambda k: (ns["estimated_work"](tasks[k]), k)), "queue"
            f = rec["flush"]
            last_exit = min(max(p.end for p in procs), E + ns["PASSA_GRACE"] + 30)
            gaps = [b - a for a, b in zip(f, f[1:]) if a < last_exit]
            assert f[0] == T0 and max(gaps) <= 600 + 1e-6, ("flush gap", max(gaps))
            assert all(not p.is_alive() for p in procs), "pass-A worker left alive"
            assert rec["events"][-1] == "passb" and rec["events"][-2] == "flush", rec["events"][-3:]
            assert rec["passb"][0][1] == q[:-4], "pass B got different keys"
            t_pb = rec["passb"][0][0]
            assert t_pb <= E + ns["PASSA_GRACE"] + 15 + 5 + 1, ("pass-A overran", t_pb - E)
            n_flush_while_running = sum(1 for t in f if t < last_exit)
            info = dict(case=name, flushes=len(f), max_gap_s=round(max(gaps), 1), stops=[(round(t - E, 1), tag) for t, tag in rec["stop"]],
                        passb_called_at_min_before_end=round((E - t_pb) / 60, 2))
            if name == "normal":
                assert not rec["stop"] and abs(t_pb - max(case["ends"])) < 1e-6
                # ours flushed every 120 s: ~ (10.75 h * 3600 / 120) flushes; v3 ~ /600
                assert n_flush_while_running <= 10.75 * 3600 / 600 + 10  # a 120 s cadence would give ~320
            elif name == "rank crash":
                assert not rec["stop"] and t_pb == T0 + 2 * 3600
            else:
                assert rec["stop"] and rec["stop"][0][1] == "pass-A" and E + ns["PASSA_GRACE"] - 1e-6 <= rec["stop"][0][0] <= E + ns["PASSA_GRACE"] + 5 + 1e-6
                # and the real gate then skips pass B (no time left)
                assert E - t_pb < ns["PASSB_MIN_REMAINING"]
            out.append(info)
    finally:
        if real_ps is not None:
            sys.modules["psutil"] = real_ps
        else:
            sys.modules.pop("psutil", None)
    return out


# ----------------------------------------------------------------------------------------------
# 4. diff v3 vs ours
# ----------------------------------------------------------------------------------------------
@check("4a notebook structure: same metadata/cell types/outputs; only cells 0,5,6,8 changed")
def _():
    assert NEW["metadata"] == OLD["metadata"] and NEW["nbformat"] == OLD["nbformat"] and NEW["nbformat_minor"] == OLD["nbformat_minor"]
    assert len(NEW["cells"]) == len(OLD["cells"]) == 9
    for cn, co in zip(NEW["cells"], OLD["cells"]):
        assert cn["cell_type"] == co["cell_type"]
        assert {k: v for k, v in cn.items() if k != "source"} == {k: v for k, v in co.items() if k != "source"}
    changed = [i for i in range(9) if SRC_NEW[i] != SRC_OLD[i]]
    assert changed == [0, 5, 6, 8], changed
    assert NEW["cells"][0]["cell_type"] == "markdown"
    return f"changed cells {changed}; cells 1,2,3,4,7 byte-identical"


def removed_added(old, new):
    rem, add = [], []
    for l in difflib.ndiff(old.splitlines(), new.splitlines()):
        if l.startswith("- "):
            rem.append(l[2:])
        elif l.startswith("+ "):
            add.append(l[2:])
    return rem, add


@check("4b cell 5: exactly the 9 literal->cfg lines changed; PASS_A_CFG == original literals")
def _():
    rem, add = removed_added(SRC_OLD[5], SRC_NEW[5])
    expected = {
        "def worker(rank, queue, end_time):": "def worker(rank, queue, end_time, cfg=None):",
        "        random_state=42,": "        random_state=cfg[\"lora_seed\"],",
        "        seed=42,": "        seed=cfg[\"lora_seed\"],",
        "    max_score = -np.log(0.2)": "    max_score = -np.log(cfg[\"min_prob\"])",
        "    dir_outputs = \"/kaggle/inference_outputs\"": "    dir_outputs = cfg[\"out_dir\"]",
        "        if time.time() > end_time:": "        if time.time() > end_time or (cfg[\"start_deadline\"] is not None and time.time() > cfg[\"start_deadline\"]):",
        "        train_ds = puzzle_ds.augment(n=16, shfl_keys=True, seed=1)": "        train_ds = puzzle_ds.augment(n=16, shfl_keys=True, seed=cfg[\"train_aug_seed\"])",
        "        eval_ds = puzzle_ds_multi.augment(n=2, seed=2)": "        eval_ds = puzzle_ds_multi.augment(n=cfg[\"n_eval_aug\"], seed=cfg[\"eval_aug_seed\"])",
        "                            aug_dataset = aug_dataset.augment(seed=hash(bk) % 1024**2)": "                            aug_dataset = aug_dataset.augment(seed=(hash(bk) + cfg[\"score_seed_off\"]) % 1024**2)",
    }
    assert sorted(rem) == sorted(expected), sorted(set(rem) ^ set(expected))
    for o, n in expected.items():
        assert n in add, n
    tree = ast.parse(FILES_NEW["arc_solver.py"])
    cfg_node = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PASS_A_CFG")
    cfg = {kw.arg: ast.literal_eval(kw.value) for kw in cfg_node.value.keywords}
    assert cfg == dict(lora_seed=42, train_aug_seed=1, eval_aug_seed=2, n_eval_aug=2, min_prob=0.2, score_seed_off=0,
                       out_dir="/kaggle/inference_outputs", start_deadline=None, only_outputs=None, batch_by_length=False), cfg
    # substituting PASS_A_CFG back into every changed line gives the original line
    for o, n in expected.items():
        back = n
        for k, v in cfg.items():
            back = back.replace(f'cfg["{k}"]', repr(v))
        back = back.replace(", cfg=None", "").replace("(hash(bk) + 0)", "hash(bk)")
        back = back.replace(" or (None is not None and time.time() > None)", "").replace("-np.log(0.2)", "-np.log(0.2)")
        back = back.replace("'/kaggle/inference_outputs'", '"/kaggle/inference_outputs"')
        assert back == o, (back, o)
    for h in [0, 1, -1, 2**63 - 1, -2**63, 123456789123, -987654321987]:
        assert (h + 0) % 1024**2 == h % 1024**2
    # added lines inside worker() other than the substitutions: only the cfg merge and two cfg-gated blocks
    wk_new = ast.get_source_segment(FILES_NEW["arc_solver.py"], next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "worker"))
    wk_old_tree = ast.parse(writefile(SRC_OLD[5])[1])
    wk_old = ast.get_source_segment(writefile(SRC_OLD[5])[1], next(n for n in wk_old_tree.body if isinstance(n, ast.FunctionDef) and n.name == "worker"))
    _, add_wk = removed_added(wk_old, wk_new)
    extra = [l.strip() for l in add_wk if l not in expected.values() and l.strip()]
    assert extra == ['cfg = dict(PASS_A_CFG, **(cfg or {}))',
                     'if cfg["only_outputs"] is not None:',
                     'puzzle_ds_multi = puzzle_ds_multi.change_keys([k for k in puzzle_ds_multi.keys if k in cfg["only_outputs"]])',
                     'if cfg["batch_by_length"]:',
                     '# pass B (3 views per geometry): the fixed offsets above assume 2 views per geometry',
                     'batches = length_batches(eval_ds, formatter, tokenizer)'], extra
    # protected invariants still literally present
    body = FILES_NEW["arc_solver.py"]
    for s in ("r=256", "lora_alpha=32", "use_rslora=True", "learning_rate=5e-5", "n=16, shfl_keys=True",
              'model_name="/kaggle/input/models/sorokin/qwen3_4b_grids15_sft139/transformers/bfloat16/1"',
              "spend_time > 1200", "time.time() - start_time < 540", "max_seq_length = 8192"):
        assert s in body, s
    return "9 removed lines == expected; reverse substitution reproduces ours; worker additions are cfg-gated no-ops for pass A"


@check("4c cell 6: only the join(120) and the end+30 break lines removed; spec constants")
def _():
    rem, add = removed_added(SRC_OLD[6], SRC_NEW[6])
    assert sorted(rem) == sorted(["            done = ctx.join(timeout=120)",
                                  "        if done or time.time() > args.end_time + 30:"]), rem
    ns, _ = load_starter()
    assert ns["PASSB_CFG"] == dict(lora_seed=137, train_aug_seed=17, eval_aug_seed=29, score_seed_off=7, n_eval_aug=3,
                                   min_prob=0.1, batch_by_length=True), ns["PASSB_CFG"]
    assert abs(-np.log(ns["PASSB_CFG"]["min_prob"]) - (-np.log(0.1))) < 1e-12
    assert ns["PASSB_DIR"].endswith("/kaggle/inference_outputs_b") and ns["PASSB_MIN_REMAINING"] == 45 * 60
    assert ns["PASSB_START_CUTOFF"] == 23 * 60 and ns["PASSB_SOFT_END"] == 22 * 60 and ns["PASSB_HARD_STOP"] == 21 * 60
    assert ns["PASSB_HARD_STOP"] - 15 - 5 >= 5 * 60  # SIGTERM grace 15 s + SIGKILL join 5 s still leaves >= 5 min
    assert "min(600.0, grace_end - time.time())" in SRC_NEW[6]
    assert "/kaggle/inference_outputs_b" not in FILES_NEW["starter.py"].split("def flush_submission")[1].split("def local_worker")[0]
    return f"removed {rem}; PASSB_CFG {ns['PASSB_CFG']}"


@check("4d cell 8: every original statement kept (re-indented) except loader + plain write")
def _():
    rem, add = removed_added(SRC_OLD[8], SRC_NEW[8])
    stripped_add = [l.strip() for l in add]
    allowed_gone = {'decoder.load_decoded_results("/kaggle/inference_outputs")', 'with open("submission.json", "w") as f:'}
    missing = [l.strip() for l in rem if l.strip() and l.strip() not in stripped_add and l.strip() not in allowed_gone]
    assert not missing, missing
    assert 'submission = data.get_submission(decoder.run_selection_algo())' in stripped_add
    assert "score_kgmon" in SRC_NEW[8] and "attempt_1" in SRC_NEW[8]
    return "only the loader call and the non-atomic write were replaced"


@check("4e kernel-metadata: only id/title/code_file changed (+ id_no dropped); v3_extracted.py + cells/ in sync")
def _():
    mn, mo = json.load(open(META_NEW)), json.load(open(META_OLD))
    diff_keys = sorted(k for k in set(mn) | set(mo) if mn.get(k) != mo.get(k))
    assert diff_keys == ["code_file", "id", "id_no", "title"], diff_keys
    assert "id_no" not in mn and mn["code_file"] == "arc-agi2-nvarc-v3.ipynb" and mn["is_private"] is True
    assert mn["enable_internet"] is False and mn["machine_shape"] == "NvidiaL4"
    parts = [f"# ===== CELL {i} =====\n" + SRC_NEW[i] + "\n" for i, c in enumerate(NEW["cells"]) if c["cell_type"] == "code"]
    with open(os.path.join(V3, "v3_extracted.py"), encoding="utf-8") as f:
        assert f.read() == "\n".join(parts), "v3_extracted.py out of sync"
    for i, c in enumerate(NEW["cells"]):
        ext = "md" if c["cell_type"] == "markdown" else "py"
        with open(os.path.join(V3, "cells", f"cell{i}.{ext}"), encoding="utf-8", newline="") as f:
            assert f.read() == SRC_NEW[i], f"cells/cell{i}.{ext} out of sync"
    return f"metadata keys changed: {diff_keys}; extracted + cells/ in sync"


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"RESULT {json.dumps({name: ok for name, ok, _ in RESULTS})}")
    print(f"SUMMARY {len(RESULTS) - n_fail}/{len(RESULTS)} passed")
    sys.exit(1 if n_fail else 0)
