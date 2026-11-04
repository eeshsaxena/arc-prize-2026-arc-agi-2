"""Adapters: load each arm's raw candidate dumps into the unified format
consumed by arc.ensemble.select_two:

    {"grid": np.ndarray, "source": str, "score": float, "votes": int}

Qwen arm (reference/kernels/qwen): per-subkey bz2 pickles in
    /kaggle/inference_outputs/<taskid>_<testidx>.<augs>...
  each a list of {"beam_score": nll, "score_aug": [8 nll], "solution": grid}.
  Higher-is-better score here = -(mean aug NLL). Votes = DFS hits per grid.

TRM arm (reference/kernels/trm): the evaluator writes submission.json with
  attempt_1/attempt_2 per test; if per-augmentation preds are saved
  (eval_save_outputs), we can vote over them. We accept either a
  submission.json (2 candidates, vote-ranked) or a votes dict.
"""
from __future__ import annotations
import bz2
import json
import os
import pickle
from collections import defaultdict
from pathlib import Path
import numpy as np


def _key(g: np.ndarray) -> bytes:
    return g.tobytes() + bytes(g.shape)


def load_qwen_dump(dir_outputs: str | Path) -> dict[str, list[dict]]:
    """-> {"<taskid>_<testidx>": [candidate, ...]} aggregated over all views.
    Duplicate grids across views are merged: votes summed, best score kept."""
    per_key: dict[str, dict[bytes, dict]] = defaultdict(dict)
    for fname in sorted(os.listdir(dir_outputs)):
        fpath = os.path.join(dir_outputs, fname)
        if fname.startswith("_") or not os.path.isfile(fpath):
            continue                         # skip state markers / subdirs
        base = fname.split(".")[0]           # "<taskid>_<testidx>"
        try:
            with bz2.BZ2File(fpath) as f:
                samples = pickle.load(f)
        except (EOFError, OSError):
            continue                         # skip a file still being written

        for s in samples:
            g = np.asarray(s["solution"], dtype=np.int8)
            if g.ndim != 2:
                continue
            score = -float(np.mean(s["score_aug"]))   # -(mean NLL): higher better
            k = _key(g)
            m = per_key[base].get(k)
            if m is None:
                per_key[base][k] = {"grid": g, "source": "qwen", "score": score, "votes": 1}
            else:
                m["votes"] += 1
                m["score"] = max(m["score"], score)
    return {k: list(v.values()) for k, v in per_key.items()}


def load_trm_submission(path: str | Path) -> dict[str, list[dict]]:
    """TRM submission.json -> candidates keyed "<taskid>_<testidx>".
    attempt_1 gets the higher score (it won the augmentation vote)."""
    sub = json.loads(Path(path).read_text())
    out: dict[str, list[dict]] = {}
    for tid, tests in sub.items():
        for i, att in enumerate(tests):
            cands = []
            for rank, name in enumerate(("attempt_1", "attempt_2")):
                g = np.asarray(att.get(name, [[0]]), dtype=np.int8)
                if g.ndim == 2 and not (g.shape == (1, 1) and g[0, 0] == 0):
                    cands.append({"grid": g, "source": "trm",
                                  "score": 1.0 - 0.5 * rank, "votes": 2 - rank})
            out[f"{tid}_{i}"] = cands
    return out


def load_trm_votes_json(path: str | Path) -> dict[str, list[dict]]:
    """votes.json written by our LOCAL PATCH of TRM's evaluators/arc.py:
        {task: [ [ {"grid": [[..]], "count": n, "q": mean_q}, ... ]  per test ] }
    -> candidates with score = vote fraction (+ tiny q tiebreak), votes = count.
    Richer than submission.json (up to 10 candidates instead of 2)."""
    data = json.loads(Path(path).read_text())
    out: dict[str, list[dict]] = {}
    for tid, tests in data.items():
        for i, cands in enumerate(tests):
            total = max(sum(c["count"] for c in cands), 1)
            out[f"{tid}_{i}"] = [
                {"grid": np.asarray(c["grid"], dtype=np.int8), "source": "trm",
                 "score": c["count"] / total + 1e-3 * float(c.get("q", 0.0)),
                 "votes": int(c["count"])}
                for c in cands if np.asarray(c["grid"]).ndim == 2
            ]
    return out


def load_trm_vote_list(votes: dict[str, list[tuple[np.ndarray, int]]]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for key, lst in votes.items():
        total = max(sum(c for _, c in lst), 1)
        out[key] = [{"grid": np.asarray(g, dtype=np.int8), "source": "trm",
                     "score": c / total, "votes": c} for g, c in lst]
    return out


def merge_pools(*pools: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Union of per-key candidate lists across arms."""
    merged: dict[str, list[dict]] = defaultdict(list)
    for pool in pools:
        for k, cands in pool.items():
            merged[k].extend(cands)
    return dict(merged)
