"""Ensemble / selection layer: the gap NVARC admitted they never tuned.

Two ideas, both cheap and measurable:

1. Structural-invariant prior. From the train pairs we extract invariants
   that hold on EVERY pair (output shape relation, palette containment,
   background preservation, symmetry, per-colour count conservation). A
   candidate test output that violates an invariant the train pairs all
   respect is almost certainly wrong. This vetoes implausible candidates
   from any arm without needing a model.

2. Cross-arm diversity selection. The competition allows 2 attempts. NVARC
   ranked a merged pool by one arm's scorer, so both attempts were often
   near-duplicates from the same arm. We spend attempt_2 on the best
   candidate from a DIFFERENT source when it is competitive, which is how
   the "2-3 puzzles TRM solved but Qwen's scorer didn't pick" get recovered.

Candidate format (source-agnostic):
    {"grid": np.ndarray, "source": str, "score": float, "votes": int}
`score` is higher-is-better and only comparable WITHIN a source; we z-normalise
per source before fusing.
"""
from __future__ import annotations
from collections import Counter
from typing import Callable
import numpy as np
from .grid import Grid, background_color

Pred = Callable[[Grid, Grid], bool]  # (test_input, candidate_output) -> ok?

# Confidence weight per invariant. Measured on the public eval set: with only
# 2-3 train pairs, coincidences are common, so shaky invariants are gated on
# extra evidence AND given low weight. This is a SOFT prior, never a hard veto.
# Set from tools/test_invariants.py on eval(167)+training(1076) true outputs:
#   palette 0.0%/0.1% FP, shape_same 0.0%/0.0%  -> trusted
#   bg_same 1.0%/2.3%, nz_nongrow 1.0%/1.6%     -> useful, moderate
#   counts_same 10%/0%, shape_ratio 0%/10%      -> medium, few fires
#   shape_const 50%/4.9% (fires rarely now)     -> weak
WEIGHTS = {
    "palette": 3.0, "shape_same": 3.0,
    "bg_same": 1.5, "counts_same": 1.5, "shape_ratio": 1.5,
    "nz_nongrow": 1.0, "sym_lr": 1.0, "sym_ud": 1.0, "sym_t": 1.0,
    "nz_nonshrink": 0.5, "shape_const": 0.5,
}


# ---------------- invariants ----------------
def _all(train, f) -> bool:
    return all(f(x, y) for x, y in train)


def extract_invariants(train) -> list[tuple[str, Pred]]:
    """Invariants that hold on EVERY train pair, as predicates on the test."""
    inv: list[tuple[str, Pred]] = []
    xs = [x for x, _ in train]
    ys = [y for _, y in train]
    n = len(train)

    # --- shape relations ---
    same_shape = _all(train, lambda x, y: x.shape == y.shape)
    if same_shape:
        inv.append(("shape_same", lambda x, c: c.shape == x.shape))
    out_shapes = {y.shape for y in ys}
    in_shapes = {x.shape for x in xs}
    if len(out_shapes) == 1 and not same_shape:
        # only informative when INPUT shapes vary: then a constant output
        # shape is a real rule, not a coincidence of same-sized inputs
        if len(in_shapes) > 1:
            s = next(iter(out_shapes))
            inv.append(("shape_const", lambda x, c, s=s: c.shape == s))
    elif not same_shape:
        ratios = {(y.shape[0] / x.shape[0], y.shape[1] / x.shape[1]) for x, y in train}
        if len(ratios) == 1:
            rh, rw = next(iter(ratios))
            inv.append(("shape_ratio",
                        lambda x, c, rh=rh, rw=rw:
                        abs(c.shape[0] - x.shape[0] * rh) < 1e-9 and
                        abs(c.shape[1] - x.shape[1] * rw) < 1e-9))

    # --- palette: output colours within input colours + colours every output shares ---
    common_out = set.intersection(*[set(np.unique(y).tolist()) for y in ys])
    if _all(train, lambda x, y: set(np.unique(y).tolist()) <=
            set(np.unique(x).tolist()) | common_out):
        inv.append(("palette", lambda x, c, co=common_out:
                    set(np.unique(c).tolist()) <= set(np.unique(x).tolist()) | co))

    # --- background preserved (only meaningful for same-shape tasks) ---
    if same_shape and _all(train, lambda x, y: background_color(x) == background_color(y)):
        inv.append(("bg_same", lambda x, c: background_color(c) == background_color(x)))

    # --- symmetry of every output: needs >=3 pairs, and must NOT be inherited
    #     from symmetric inputs (else it's a property of the data, not a rule) ---
    if n >= 3:
        if all(np.array_equal(y, np.fliplr(y)) for y in ys) and \
           not all(np.array_equal(x, np.fliplr(x)) for x in xs):
            inv.append(("sym_lr", lambda x, c: np.array_equal(c, np.fliplr(c))))
        if all(np.array_equal(y, np.flipud(y)) for y in ys) and \
           not all(np.array_equal(x, np.flipud(x)) for x in xs):
            inv.append(("sym_ud", lambda x, c: np.array_equal(c, np.flipud(c))))
        if all(y.shape[0] == y.shape[1] and np.array_equal(y, y.T) for y in ys) and \
           not all(x.shape[0] == x.shape[1] and np.array_equal(x, x.T) for x in xs):
            inv.append(("sym_t", lambda x, c: c.shape[0] == c.shape[1] and np.array_equal(c, c.T)))

    # --- per-colour count conservation (movement-only tasks) ---
    if same_shape and _all(train, lambda x, y:
                           Counter(x.flatten().tolist()) == Counter(y.flatten().tolist())):
        inv.append(("counts_same", lambda x, c:
                    Counter(x.flatten().tolist()) == Counter(c.flatten().tolist())))

    # --- number of non-background cells never grows / never shrinks ---
    nz = [(int(np.sum(x != background_color(x))), int(np.sum(y != background_color(y))))
          for x, y in train]
    if all(b <= a for a, b in nz):
        inv.append(("nz_nongrow", lambda x, c:
                    int(np.sum(c != background_color(c))) <= int(np.sum(x != background_color(x)))))
    if all(b >= a for a, b in nz):
        inv.append(("nz_nonshrink", lambda x, c:
                    int(np.sum(c != background_color(c))) >= int(np.sum(x != background_color(x)))))
    return inv


def violations(train, x_test: Grid, cand: Grid, inv=None) -> list[str]:
    """Names of train-wide invariants the candidate breaks."""
    if inv is None:
        inv = extract_invariants(train)
    bad = []
    for name, pred in inv:
        try:
            ok = bool(pred(x_test, cand))
        except Exception:
            ok = False
        if not ok:
            bad.append(name)
    return bad


def penalty(train, x_test: Grid, cand: Grid, inv=None) -> float:
    """Weighted soft penalty (sum of WEIGHTS of violated invariants)."""
    return sum(WEIGHTS.get(name, 1.0) for name in violations(train, x_test, cand, inv))


# ---------------- selection ----------------
def _key(g: Grid) -> bytes:
    return g.tobytes() + bytes(g.shape)


def select_two(candidates: list[dict], train, x_test: Grid,
               penalty_scale: float = 1.0, agree_bonus: float = 1.5,
               diversity_margin: float = 1.0) -> list[Grid]:
    """Return up to 2 attempt grids from a pool of candidates.

    fused = z(score within source) + agree_bonus*(n_sources-1)
            - penalty_scale * weighted_invariant_penalty
    attempt_1 = argmax fused.
    attempt_2 = best candidate from a DIFFERENT source if within `diversity_margin`
                of the runner-up, else the overall runner-up.
    """
    if not candidates:
        return []
    inv = extract_invariants(train)

    # z-normalise scores per source
    by_src: dict[str, list[float]] = {}
    for c in candidates:
        by_src.setdefault(c["source"], []).append(float(c["score"]))
    stats = {s: (np.mean(v), np.std(v) + 1e-9) for s, v in by_src.items()}
    # With a SINGLE arm there is no cross-arm agreement to exploit and the
    # invariant penalty is unproven, so fall back to the proven NVARC-style
    # ranking (votes dominant, confidence as tiebreak) -> can't regress below
    # kgmon. The diversity + invariant machinery only engages with >=2 arms,
    # which is where it's designed to help (validated once the TRM arm lands).
    single_source = len(stats) == 1

    # merge duplicates across sources
    merged: dict[bytes, dict] = {}
    for c in candidates:
        g = np.asarray(c["grid"], dtype=np.int8)
        if g.ndim != 2 or g.size == 0:
            continue
        k = _key(g)
        z = (float(c["score"]) - stats[c["source"]][0]) / stats[c["source"]][1]
        m = merged.setdefault(k, {"grid": g, "sources": set(), "z": -1e9, "votes": 0})
        m["sources"].add(c["source"])
        m["z"] = max(m["z"], z)
        m["votes"] += int(c.get("votes", 1))

    scored = []
    for m in merged.values():
        if single_source:
            # votes dominate, z breaks ties (mirrors kgmon = votes - mean_aug,
            # since our score = -mean_aug); no invariant penalty on one arm.
            fused = m["votes"] + m["z"]
        else:
            pen = penalty(train, x_test, m["grid"], inv)
            fused = m["z"] + agree_bonus * (len(m["sources"]) - 1) - penalty_scale * pen
        scored.append((fused, m))
    # DETERMINISTIC tie-break: near-tied candidates (common when an arm's vote
    # scores cluster) must resolve the SAME way every run, else the submission
    # is non-reproducible. Secondary key: higher votes, then grid bytes.
    scored.sort(key=lambda t: (-t[0], -t[1]["votes"], t[1]["grid"].tobytes()))

    first_f, first = scored[0]
    out = [first["grid"]]
    if len(scored) == 1:
        return out
    runner_f, runner = scored[1]
    # diversity: prefer a competitive candidate from a source not in `first`
    alt = next(((f, m) for f, m in scored[1:] if not (m["sources"] & first["sources"])), None)
    if alt is not None and alt[0] >= runner_f - diversity_margin:
        out.append(alt[1]["grid"])
    else:
        out.append(runner["grid"])
    return out
