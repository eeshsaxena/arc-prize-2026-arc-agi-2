"""Program-synthesis engine + evaluation harness.

A *solver* inspects a task's train pairs and, if it can fully explain them,
returns a transform function grid->grid. The engine runs every solver, keeps
those consistent with ALL train pairs, applies them to each test input, and
picks the top-2 candidate outputs (the competition allows 2 attempts).
"""
from __future__ import annotations
import time
from collections import Counter
from typing import Callable, Optional
import numpy as np
from .grid import Grid, eq, to_list
from .dataset import Task

Transform = Callable[[Grid], Grid]
Solver = Callable[[list[tuple[Grid, Grid]]], Optional[Transform]]

_REGISTRY: list[tuple[str, Solver]] = []


def register(name: str):
    def deco(fn: Solver):
        _REGISTRY.append((name, fn))
        return fn
    return deco


def solvers() -> list[tuple[str, Solver]]:
    return list(_REGISTRY)


def _consistent(fn: Transform, train) -> bool:
    """Does this transform reproduce every train output exactly?"""
    for xi, yi in train:
        try:
            out = fn(xi)
        except Exception:
            return False
        if out is None or not eq(np.asarray(out), yi):
            return False
    return True


def predict(task: Task, per_task_budget_s: float = 30.0):
    """Return, per test input, an ordered list of up to 2 candidate grids."""
    train = task.train
    t0 = time.time()
    winners: list[tuple[str, Transform]] = []
    for name, solver in _REGISTRY:
        if time.time() - t0 > per_task_budget_s:
            break
        try:
            fn = solver(train)
        except Exception:
            fn = None
        if fn is not None and _consistent(fn, train):
            winners.append((name, fn))

    results = []
    for xi, _ in task.test:
        votes: Counter = Counter()
        order: list = []
        for _name, fn in winners:
            try:
                out = np.asarray(fn(xi))
            except Exception:
                continue
            key = out.tobytes() + bytes(out.shape)
            if key not in votes:
                order.append((key, out))
            votes[key] += 1
        ranked = sorted(order, key=lambda kv: -votes[kv[0]])
        results.append([g for _k, g in ranked[:2]])
    return results


def evaluate(tasks: list[Task], per_task_budget_s: float = 30.0, verbose: bool = True):
    """Competition metric: a test output counts if EITHER attempt matches exactly."""
    total_outputs = 0
    solved_outputs = 0
    solved_tasks = 0
    t_start = time.time()
    for task in tasks:
        preds = predict(task, per_task_budget_s)
        task_all = True
        for (xi, yi), attempts in zip(task.test, preds):
            total_outputs += 1
            hit = yi is not None and any(eq(np.asarray(a), yi) for a in attempts)
            solved_outputs += int(hit)
            task_all = task_all and hit
        solved_tasks += int(task_all and task.n_test > 0)
    dt = time.time() - t_start
    score = solved_outputs / max(total_outputs, 1)
    if verbose:
        print(f"score (per-output): {score:.4f}  "
              f"({solved_outputs}/{total_outputs} outputs, "
              f"{solved_tasks}/{len(tasks)} tasks fully solved)")
        print(f"wall time: {dt:.1f}s  ({dt/max(len(tasks),1):.3f}s/task)")
    return score
