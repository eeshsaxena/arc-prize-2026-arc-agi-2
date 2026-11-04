"""Object model for ARC: connected components and object-level operations.

Object-centric reasoning is the backbone of every strong symbolic ARC solver
(cf. Hodel's arc-dsl). An Object is a set of cells that stand out from the
background; most ARC transformations are cleaner to express over objects than
over raw pixels.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .grid import Grid, background_color


@dataclass
class Obj:
    cells: frozenset[tuple[int, int]]      # (r, c) coordinates
    colors: dict[tuple[int, int], int]     # (r, c) -> color
    r0: int
    c0: int
    r1: int  # exclusive
    c1: int  # exclusive

    @property
    def size(self) -> int:
        return len(self.cells)

    @property
    def height(self) -> int:
        return self.r1 - self.r0

    @property
    def width(self) -> int:
        return self.c1 - self.c0

    @property
    def color(self) -> int:
        """Dominant color of the object."""
        vals = list(self.colors.values())
        return max(set(vals), key=vals.count)

    def n_colors(self) -> int:
        return len(set(self.colors.values()))

    def normalized(self) -> frozenset[tuple[int, int]]:
        """Cells shifted so the bbox top-left is (0,0) — a shape signature."""
        return frozenset((r - self.r0, c - self.c0) for r, c in self.cells)

    def to_grid(self, bg: int = 0) -> Grid:
        g = np.full((self.height, self.width), bg, dtype=np.int8)
        for (r, c), v in self.colors.items():
            g[r - self.r0, c - self.c0] = v
        return g


def _neighbors(r, c, diag):
    if diag:
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr or dc:
                    yield r + dr, c + dc
    else:
        yield r - 1, c
        yield r + 1, c
        yield r, c - 1
        yield r, c + 1


def connected_components(g: Grid, bg: int | None = None,
                         diag: bool = False,
                         same_color: bool = True) -> list[Obj]:
    """Extract objects. same_color=True groups only equal-colored cells;
    False groups any non-background cells that touch."""
    if bg is None:
        bg = background_color(g)
    H, W = g.shape
    seen = np.zeros((H, W), dtype=bool)
    objs: list[Obj] = []
    for i in range(H):
        for j in range(W):
            if seen[i, j] or g[i, j] == bg:
                continue
            stack = [(i, j)]
            seen[i, j] = True
            cells = []
            base = int(g[i, j])
            while stack:
                r, c = stack.pop()
                cells.append((r, c))
                for nr, nc in _neighbors(r, c, diag):
                    if 0 <= nr < H and 0 <= nc < W and not seen[nr, nc] and g[nr, nc] != bg:
                        if (not same_color) or int(g[nr, nc]) == base:
                            seen[nr, nc] = True
                            stack.append((nr, nc))
            colors = {(r, c): int(g[r, c]) for r, c in cells}
            rs = [r for r, _ in cells]
            cs = [c for _, c in cells]
            objs.append(Obj(frozenset(cells), colors,
                            min(rs), min(cs), max(rs) + 1, max(cs) + 1))
    return objs


def paint(shape: tuple[int, int], objs: list[Obj], bg: int = 0) -> Grid:
    g = np.full(shape, bg, dtype=np.int8)
    for o in objs:
        for (r, c), v in o.colors.items():
            if 0 <= r < shape[0] and 0 <= c < shape[1]:
                g[r, c] = v
    return g
