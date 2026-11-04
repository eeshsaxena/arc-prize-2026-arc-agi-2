"""Composition search: chain grid->grid primitives to fit the train pairs.

This is the core of the synthesis engine. A *program* is a short sequence of
primitives. We BFS/beam over sequences, applying each to every train input in
lockstep, and accept the first program that reproduces every train output
exactly. Primitives whose parameters depend on the data (colors, factors) are
instantiated from the task itself so the branching factor stays bounded.
"""
from __future__ import annotations
import time
from dataclasses import dataclass
from typing import Callable
import numpy as np
from .grid import Grid, eq, crop_to_content, background_color
from .objects import connected_components, paint, Obj

PrimFn = Callable[[Grid], Grid]


@dataclass
class Prim:
    name: str
    fn: PrimFn


# ---------- parameter-free primitives ----------
def _denoise(g: Grid) -> Grid:
    """Remove size-1 speckle objects (set them to background)."""
    bg = background_color(g)
    out = g.copy()
    for o in connected_components(g, bg=bg, diag=True, same_color=False):
        if o.size == 1:
            for (r, c) in o.cells:
                out[r, c] = bg
    return out


def _gravity_down(g: Grid) -> Grid:
    bg = background_color(g)
    out = np.full_like(g, bg)
    for c in range(g.shape[1]):
        col = [v for v in g[:, c] if v != bg]
        out[g.shape[0] - len(col):, c] = col
    return out


def _largest_object(g: Grid) -> Grid:
    bg = background_color(g)
    objs = connected_components(g, bg=bg, diag=True, same_color=False)
    if not objs:
        return g
    o = max(objs, key=lambda o: o.size)
    return o.to_grid(bg=bg)


def _smallest_object(g: Grid) -> Grid:
    bg = background_color(g)
    objs = connected_components(g, bg=bg, diag=True, same_color=False)
    if not objs:
        return g
    o = min(objs, key=lambda o: o.size)
    return o.to_grid(bg=bg)


def _most_common_object(g: Grid) -> Grid:
    """Output the object shape that recurs most (by normalized shape)."""
    bg = background_color(g)
    objs = connected_components(g, bg=bg, diag=True, same_color=True)
    if not objs:
        return g
    from collections import Counter
    shapes = Counter(o.normalized() for o in objs)
    target, _ = shapes.most_common(1)[0]
    for o in objs:
        if o.normalized() == target:
            return o.to_grid(bg=bg)
    return g


def _unique_object(g: Grid) -> Grid:
    """The object whose shape appears exactly once (odd-one-out)."""
    bg = background_color(g)
    objs = connected_components(g, bg=bg, diag=True, same_color=True)
    if not objs:
        return g
    from collections import Counter
    shapes = Counter(o.normalized() for o in objs)
    for o in objs:
        if shapes[o.normalized()] == 1:
            return o.to_grid(bg=bg)
    return g


def _compress(g: Grid) -> Grid:
    """Drop rows/cols that are entirely background."""
    bg = background_color(g)
    rows = [i for i in range(g.shape[0]) if not np.all(g[i, :] == bg)]
    cols = [j for j in range(g.shape[1]) if not np.all(g[:, j] == bg)]
    if not rows or not cols:
        return g
    return g[np.ix_(rows, cols)]


def _enclosed_mask(g: Grid, bg: int) -> np.ndarray:
    """Background cells NOT reachable from the border (holes inside objects)."""
    H, W = g.shape
    reach = np.zeros((H, W), dtype=bool)
    stack = [(r, c) for r in range(H) for c in (0, W - 1) if g[r, c] == bg]
    stack += [(r, c) for c in range(W) for r in (0, H - 1) if g[r, c] == bg]
    for r, c in stack:
        reach[r, c] = True
    while stack:
        r, c = stack.pop()
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < H and 0 <= nc < W and not reach[nr, nc] and g[nr, nc] == bg:
                reach[nr, nc] = True
                stack.append((nr, nc))
    return (g == bg) & ~reach


def _fill_holes(color: int):
    def fn(g: Grid) -> Grid:
        bg = background_color(g)
        out = g.copy()
        out[_enclosed_mask(g, bg)] = color
        return out
    return fn


def _connect_markers(g: Grid) -> Grid:
    """Draw straight lines between pairs of same-coloured cells that share a
    row or column, through background only."""
    bg = background_color(g)
    out = g.copy()
    H, W = g.shape
    for color in np.unique(g):
        color = int(color)
        if color == bg:
            continue
        pts = list(zip(*np.where(g == color)))
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                (r1, c1), (r2, c2) = pts[i], pts[j]
                if r1 == r2:
                    lo, hi = sorted((c1, c2))
                    seg = g[r1, lo + 1:hi]
                    if seg.size and np.all(seg == bg):
                        out[r1, lo + 1:hi] = color
                elif c1 == c2:
                    lo, hi = sorted((r1, r2))
                    seg = g[lo + 1:hi, c1]
                    if seg.size and np.all(seg == bg):
                        out[lo + 1:hi, c1] = color
    return out


BASE_PRIMS = [
    Prim("connect_markers", _connect_markers),
    Prim("rot90", lambda g: np.rot90(g, 1)),
    Prim("rot180", lambda g: np.rot90(g, 2)),
    Prim("rot270", lambda g: np.rot90(g, 3)),
    Prim("fliplr", lambda g: np.fliplr(g)),
    Prim("flipud", lambda g: np.flipud(g)),
    Prim("transpose", lambda g: g.T.copy()),
    Prim("crop_content", lambda g: crop_to_content(g)),
    Prim("crop_content0", lambda g: crop_to_content(g, bg=0)),
    Prim("compress", _compress),
    Prim("denoise", _denoise),
    Prim("gravity_down", _gravity_down),
    Prim("largest_obj", _largest_object),
    Prim("smallest_obj", _smallest_object),
    Prim("most_common_obj", _most_common_object),
    Prim("unique_obj", _unique_object),
]


def _induced_color_map(train) -> dict[int, int] | None:
    """Global color->color relabeling consistent across all same-shape pairs."""
    mapping: dict[int, int] = {}
    any_pair = False
    for xi, yi in train:
        if xi.shape != yi.shape:
            continue
        any_pair = True
        for a, b in zip(xi.flat, yi.flat):
            a, b = int(a), int(b)
            if mapping.get(a, b) != b:
                return None
            mapping[a] = b
    if not any_pair or all(a == b for a, b in mapping.items()):
        return None
    return mapping


def _data_prims(train) -> list[Prim]:
    """Primitives instantiated from EVIDENCE in this task, not blind enumeration.
    Keeps the branching factor small: colors only from the input side, and one
    induced recolor primitive instead of O(colors^2) swaps."""
    prims: list[Prim] = []
    in_colors, out_colors = set(), set()
    for xi, yi in train:
        in_colors |= set(int(v) for v in np.unique(xi))
        out_colors |= set(int(v) for v in np.unique(yi))

    # keep/remove a color present in the inputs (cheap, high-yield)
    for c in sorted(in_colors):
        prims.append(Prim(f"keep_{c}",
                          lambda g, c=c: np.where(g == c, g, 0)))
        prims.append(Prim(f"remove_{c}",
                          lambda g, c=c: np.where(g == c, 0, g)))

    # fill enclosed holes with each colour that appears in the outputs
    for c in sorted(out_colors):
        prims.append(Prim(f"fill_holes_{c}", _fill_holes(c)))

    # one induced global recolor step (replaces the swap explosion)
    cmap = _induced_color_map(train)
    if cmap:
        def recolor(g, m=cmap):
            out = g.copy()
            for a, b in m.items():
                out[g == a] = b
            return out
        prims.append(Prim("recolor_induced", recolor))

    # swaps only between colors that actually change (input->output evidence),
    # and only when the shared palette is small enough to keep branching bounded
    changing = sorted(in_colors & out_colors)
    if len(changing) > 5:
        changing = []
    for a in changing:
        for b in changing:
            if a < b:
                def swap(g, a=a, b=b):
                    out = g.copy()
                    out[g == a] = b
                    out[g == b] = a
                    return out
                prims.append(Prim(f"swap_{a}_{b}", swap))
    return prims


def _state_key(state: tuple[Grid, ...]) -> bytes:
    return b"|".join(g.tobytes() + bytes(g.shape) for g in state)


def search_program(train, max_depth: int = 3, beam: int = 400,
                   budget_s: float = 8.0):
    """Beam search over primitive compositions. Returns (prog_names, transform)
    for the first sequence reproducing every train output, else None."""
    t0 = time.time()
    prims = BASE_PRIMS + _data_prims(train)
    inputs = tuple(xi for xi, _ in train)
    targets = tuple(yi for _, yi in train)

    def is_goal(state):
        return all(eq(s, t) for s, t in zip(state, targets))

    if is_goal(inputs):
        return ([], lambda g: g)

    frontier = [(inputs, [])]
    seen = {_state_key(inputs)}
    for _depth in range(max_depth):
        nxt = []
        for state, path in frontier:
            if time.time() - t0 > budget_s:
                return None
            for p in prims:
                try:
                    new_state = tuple(np.asarray(p.fn(s)) for s in state)
                except Exception:
                    continue
                if any(s.size == 0 for s in new_state):
                    continue
                k = _state_key(new_state)
                if k in seen:
                    continue
                seen.add(k)
                new_path = path + [p]
                if is_goal(new_state):
                    names = [pp.name for pp in new_path]

                    def transform(g, seq=new_path):
                        for pp in seq:
                            g = np.asarray(pp.fn(g))
                        return g
                    return (names, transform)
                nxt.append((new_state, new_path))
        # beam prune: prefer states closer to target shape/content
        def score(item):
            st = item[0]
            s = 0
            for a, b in zip(st, targets):
                if a.shape == b.shape:
                    s += int(np.sum(a == b))
                else:
                    s -= 1
            return -s
        nxt.sort(key=score)
        frontier = nxt[:beam]
        if not frontier:
            break
    return None
