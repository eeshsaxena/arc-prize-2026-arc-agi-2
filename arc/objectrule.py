"""Object-level rule induction for same-shape tasks.

Many ARC tasks recolour WHOLE objects by a property the cell-local rule
cannot see: "the largest object turns red", "objects of size 3 become blue",
"the odd-shaped one is highlighted". We featurize each object, induce an
exact map object_feature -> output colour from the train pairs (verified on
every cell of every object), and apply per object at test time.
Cells not belonging to any object keep their input colour.
"""
from __future__ import annotations
from collections import Counter
import numpy as np
from .grid import Grid, background_color
from .objects import connected_components, Obj
from .engine import register


def _extract(g: Grid, diag: bool, same_color: bool):
    bg = background_color(g)
    return bg, connected_components(g, bg=bg, diag=diag, same_color=same_color)


def _obj_features(o: Obj, objs: list[Obj], schema: str) -> tuple:
    sizes = sorted({p.size for p in objs})
    size_rank = sizes.index(o.size)              # 0 = smallest distinct size
    size_rank_desc = len(sizes) - 1 - size_rank  # 0 = largest distinct size
    shape_counts = Counter(p.normalized() for p in objs)
    is_unique_shape = int(shape_counts[o.normalized()] == 1)
    base = (o.color,)
    if schema == "size":
        return base + (o.size,)
    if schema == "rank":
        return base + (size_rank_desc,)
    if schema == "rank_asc":
        return base + (size_rank,)
    if schema == "unique":
        return base + (is_unique_shape,)
    if schema == "dims":
        return base + (o.height, o.width)
    if schema == "ncolors":
        return base + (o.n_colors(),)
    if schema == "shape":
        return base + (o.normalized(),)
    if schema == "full":
        return base + (o.size, size_rank_desc, is_unique_shape,
                       o.height, o.width)
    raise ValueError(schema)


SCHEMAS = ["size", "rank", "rank_asc", "unique", "dims", "ncolors", "shape", "full"]
CONN = [(True, True), (True, False), (False, True)]  # (diag, same_color)


def _induce(train, schema, diag, same_color):
    """Map object feature -> single output colour, verified on every cell."""
    table: dict[tuple, int] = {}
    for xi, yi in train:
        if xi.shape != yi.shape:
            return None
        bg, objs = _extract(xi, diag, same_color)
        if not objs:
            return None
        covered = np.zeros(xi.shape, dtype=bool)
        for o in objs:
            outs = {int(yi[r, c]) for (r, c) in o.cells}
            if len(outs) != 1:
                return None  # object not uniformly recoloured -> not this rule
            v = outs.pop()
            key = _obj_features(o, objs, schema)
            if table.setdefault(key, v) != v:
                return None
            for (r, c) in o.cells:
                covered[r, c] = True
        # everything outside objects must be unchanged
        if not np.array_equal(xi[~covered], yi[~covered]):
            return None
    # a rule that changes nothing is the identity; reject
    if all(k[0] == v for k, v in table.items()):
        return None
    return table


def _make_transform(cascade, diag, same_color):
    """Per-object cascade: use the most specific consistent schema that has
    seen this object's feature; fall through to more abstract ones."""
    def apply(g: Grid) -> Grid:
        bg, objs = _extract(g, diag, same_color)
        out = g.copy()
        for o in objs:
            for table, schema in cascade:
                v = table.get(_obj_features(o, objs, schema))
                if v is not None:
                    for (r, c) in o.cells:
                        out[r, c] = v
                    break
            else:
                raise KeyError("unseen object feature")
        return out
    return apply


@register("object_rule")
def s_object_rule(train):
    for diag, same_color in CONN:
        cascade = []
        for schema in SCHEMAS:
            table = _induce(train, schema, diag, same_color)
            if table is not None:
                cascade.append((table, schema))
        if cascade:
            return _make_transform(cascade, diag, same_color)
    return None
