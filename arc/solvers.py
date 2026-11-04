"""Starter solver library = the seed DSL for the synthesis engine.

Each solver INDUCES its parameters from the train pairs and returns a
transform, or None if it can't fit. The engine keeps only transforms that
reproduce every train output exactly, so a bad guess here is harmless.
This set is deliberately simple; it establishes a baseline and the plug-in
shape the search engine will extend.
"""
from __future__ import annotations
import numpy as np
from .grid import Grid, eq, crop_to_content, background_color, d4_transforms
from .engine import register


@register("identity")
def s_identity(train):
    return lambda g: g


@register("d4_symmetry")
def s_d4(train):
    for _name, fwd, _inv in d4_transforms():
        if all(eq(np.asarray(fwd(xi)), yi) for xi, yi in train):
            return lambda g, f=fwd: np.asarray(f(g))
    return None


@register("color_map")
def s_color_map(train):
    """One global color->color relabeling; shapes must match."""
    if any(xi.shape != yi.shape for xi, yi in train):
        return None
    mapping: dict[int, int] = {}
    for xi, yi in train:
        for a, b in zip(xi.flat, yi.flat):
            a, b = int(a), int(b)
            if a in mapping and mapping[a] != b:
                return None
            mapping[a] = b

    def apply(g):
        out = g.copy()
        for a, b in mapping.items():
            out[g == a] = b
        return out
    return apply


@register("tile")
def s_tile(train):
    """Output is the input tiled an integer number of times."""
    xi, yi = train[0]
    if yi.shape[0] % xi.shape[0] or yi.shape[1] % xi.shape[1]:
        return None
    ry, rx = yi.shape[0] // xi.shape[0], yi.shape[1] // xi.shape[1]
    if ry < 1 or rx < 1:
        return None
    return lambda g, ry=ry, rx=rx: np.tile(g, (ry, rx))


@register("scale_up")
def s_scale_up(train):
    """Each cell becomes a k x m block (nearest-neighbour upscale)."""
    xi, yi = train[0]
    if yi.shape[0] % xi.shape[0] or yi.shape[1] % xi.shape[1]:
        return None
    ky, kx = yi.shape[0] // xi.shape[0], yi.shape[1] // xi.shape[1]
    if (ky, kx) == (1, 1):
        return None
    return lambda g, ky=ky, kx=kx: np.repeat(np.repeat(g, ky, axis=0), kx, axis=1)


@register("crop_content")
def s_crop_content(train):
    return lambda g: crop_to_content(g)


@register("crop_content_bg0")
def s_crop_content_bg0(train):
    return lambda g: crop_to_content(g, bg=0)


@register("constant_output")
def s_constant(train):
    """All train outputs identical -> emit that grid (last-resort prior)."""
    y0 = train[0][1]
    if all(eq(yi, y0) for _xi, yi in train):
        return lambda g, y=y0.copy(): y
    return None


@register("border_add")
def s_border(train):
    """Wrap the grid in a 1-cell border of a fixed color."""
    xi, yi = train[0]
    if yi.shape[0] != xi.shape[0] + 2 or yi.shape[1] != xi.shape[1] + 2:
        return None
    color = int(yi[0, 0])

    def apply(g, c=color):
        out = np.full((g.shape[0] + 2, g.shape[1] + 2), c, dtype=g.dtype)
        out[1:-1, 1:-1] = g
        return out
    return apply


@register("mirror_concat_lr")
def s_mirror_lr(train):
    """Output = input beside its horizontal mirror."""
    return lambda g: np.concatenate([g, np.fliplr(g)], axis=1)


@register("mirror_concat_ud")
def s_mirror_ud(train):
    return lambda g: np.concatenate([g, np.flipud(g)], axis=0)


@register("compose_search")
def s_search(train):
    """Beam search over primitive compositions (the main synthesis engine)."""
    from .search import search_program
    res = search_program(train, max_depth=3, beam=400, budget_s=8.0)
    if res is None:
        return None
    _names, transform = res
    return transform
