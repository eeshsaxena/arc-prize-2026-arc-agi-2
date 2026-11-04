"""Local-rule induction for same-shape tasks (the 67% majority family).

Each output cell is predicted from a *local feature* of the corresponding
input cell (its color, its neighbours, parity, etc.). We induce an exact
lookup table feature->output_color from the train pairs, trying feature
schemas from simplest to richest (Occam: simpler rules generalize better),
and accept the first schema with no conflicts.

Two variants are registered:
  - strict:   refuses to predict a test cell whose feature was never seen
  - fallback: unseen feature -> keep the input color (usually "unchanged")
"""
from __future__ import annotations
import numpy as np
from .grid import Grid
from .engine import register

OFF = -1  # off-grid sentinel


def _shift(g: Grid, dr: int, dc: int) -> np.ndarray:
    """Grid of the neighbour colour at offset (dr, dc); OFF beyond the edge."""
    H, W = g.shape
    out = np.full((H, W), OFF, dtype=np.int16)
    r0, r1 = max(0, -dr), min(H, H - dr)
    c0, c1 = max(0, -dc), min(W, W - dc)
    if r0 < r1 and c0 < c1:
        out[r0:r1, c0:c1] = g[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
    return out


N4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
N8 = N4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]


def _abstract_features(g16: np.ndarray, nbrs) -> list[np.ndarray]:
    """Configuration-invariant neighbourhood features: for each colour 0-9,
    whether ANY neighbour has it; how many neighbours share our colour; and
    whether we sit on the grid border. These generalize across layouts where
    exact neighbour tuples cannot (e.g. edge cells)."""
    shifted = [_shift(g16, dr, dc) for dr, dc in nbrs]
    cols = []
    for c in range(10):
        anyc = np.zeros(g16.shape, dtype=np.int16)
        for s in shifted:
            anyc |= (s == c).astype(np.int16)
        cols.append(anyc)
    same = np.zeros(g16.shape, dtype=np.int16)
    for s in shifted:
        same += (s == g16).astype(np.int16)
    cols.append(same)
    H, W = g16.shape
    rr, cc = np.indices((H, W))
    border = ((rr == 0) | (rr == H - 1) | (cc == 0) | (cc == W - 1)).astype(np.int16)
    cols.append(border)
    return cols


def _features(g: Grid, schema: str) -> np.ndarray:
    """Return an (H, W, k) int array of per-cell feature vectors."""
    g16 = g.astype(np.int16)
    cols = [g16]
    if schema in ("n4", "n4p", "n8", "n8p"):
        for dr, dc in (N8 if schema.startswith("n8") else N4):
            cols.append(_shift(g16, dr, dc))
    if schema in ("a4", "a8"):
        cols.extend(_abstract_features(g16, N8 if schema == "a8" else N4))
    if schema.endswith("p"):
        H, W = g.shape
        rr, cc = np.indices((H, W))
        cols.append((rr % 2).astype(np.int16))
        cols.append((cc % 2).astype(np.int16))
    return np.stack(cols, axis=-1)


# exact tuples first (most specific = fewest false generalizations), then
# abstract invariants, then parity-augmented exact tuples
SCHEMAS = ["own", "n4", "a4", "n8", "a8", "n4p", "n8p"]


def _induce(train, schema: str):
    """Exact lookup feature-tuple -> output colour, or None on conflict."""
    table: dict[tuple, int] = {}
    for xi, yi in train:
        if xi.shape != yi.shape:
            return None
        F = _features(xi, schema)
        H, W, k = F.shape
        keys = F.reshape(-1, k)
        vals = yi.reshape(-1)
        for key, v in zip(map(tuple, keys), vals):
            v = int(v)
            if table.setdefault(key, v) != v:
                return None
    return table


def _make_transform(cascade: list[tuple[dict, str]], fallback: bool):
    """Per-cell cascade: for each cell use the MOST SPECIFIC schema that has
    seen this context; fall through to more abstract schemas otherwise."""
    def apply(g: Grid) -> Grid:
        H, W = g.shape
        n = H * W
        keyed = []
        for table, schema in cascade:
            F = _features(g, schema)
            keyed.append((table, [tuple(k) for k in F.reshape(n, -1)]))
        out = np.empty(n, dtype=np.int8)
        flat_in = g.reshape(-1)
        for i in range(n):
            for table, keys in keyed:
                v = table.get(keys[i])
                if v is not None:
                    out[i] = v
                    break
            else:
                if fallback:
                    out[i] = flat_in[i]
                else:
                    raise KeyError("unseen feature")
        return out.reshape(H, W)
    return apply


def _first_consistent(train, fallback: bool):
    cascade: list[tuple[dict, str]] = []
    for schema in SCHEMAS:
        table = _induce(train, schema)
        if table is None:
            continue
        # a rule that just copies input is the identity; skip it
        if schema == "own" and all(k[0] == v for k, v in table.items()):
            continue
        cascade.append((table, schema))
    if not cascade:
        return None
    return _make_transform(cascade, fallback)


@register("local_rule_strict")
def s_local_strict(train):
    return _first_consistent(train, fallback=False)


@register("local_rule_fallback")
def s_local_fallback(train):
    return _first_consistent(train, fallback=True)
