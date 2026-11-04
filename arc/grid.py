"""Grid primitives for ARC-AGI-2. A grid is a 2D numpy int array, values 0-9."""
from __future__ import annotations
import numpy as np

Grid = np.ndarray


def to_grid(rows) -> Grid:
    return np.array(rows, dtype=np.int8)


def to_list(g: Grid) -> list[list[int]]:
    return [[int(v) for v in row] for row in g]


def eq(a: Grid, b: Grid) -> bool:
    return a.shape == b.shape and bool(np.array_equal(a, b))


# ---- D4 symmetry group (the 8 rotations/reflections) ----
def d4_transforms():
    """Yield (name, forward_fn, inverse_fn) for the 8 dihedral symmetries."""
    def rot(k):
        return (lambda g: np.rot90(g, k), lambda g: np.rot90(g, -k))
    fns = [
        ("identity", lambda g: g, lambda g: g),
        ("rot90", *rot(1)),
        ("rot180", *rot(2)),
        ("rot270", *rot(3)),
        ("fliplr", lambda g: np.fliplr(g), lambda g: np.fliplr(g)),
        ("flipud", lambda g: np.flipud(g), lambda g: np.flipud(g)),
        ("transpose", lambda g: g.T, lambda g: g.T),
        ("antitranspose", lambda g: np.rot90(np.fliplr(g)), lambda g: np.fliplr(np.rot90(g, -1))),
    ]
    return fns


def color_count(g: Grid) -> dict[int, int]:
    vals, cnts = np.unique(g, return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, cnts)}


def background_color(g: Grid) -> int:
    """Most common color, tie-broken toward 0."""
    cc = color_count(g)
    if 0 in cc:
        cc[0] += 0.5  # nudge 0 to win ties
    return int(max(cc, key=cc.get))


def bounding_box(mask: np.ndarray):
    """(r0, r1, c0, c1) inclusive-exclusive bbox of True cells, or None."""
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any():
        return None
    r0, r1 = np.where(rows)[0][[0, -1]]
    c0, c1 = np.where(cols)[0][[0, -1]]
    return int(r0), int(r1) + 1, int(c0), int(c1) + 1


def crop_to_content(g: Grid, bg: int | None = None) -> Grid:
    if bg is None:
        bg = background_color(g)
    bb = bounding_box(g != bg)
    if bb is None:
        return g
    r0, r1, c0, c1 = bb
    return g[r0:r1, c0:c1]
