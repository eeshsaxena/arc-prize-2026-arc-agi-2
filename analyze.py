"""Characterize a task split: what structural families are present?

This tells us where DSL investment pays off. A primitive family is only worth
adding if a meaningful fraction of the target tasks fall in its reach.

Usage: python analyze.py [evaluation|training]
"""
import sys
from collections import Counter
import numpy as np
from arc import load_split
from arc.grid import background_color
from arc.objects import connected_components

split = sys.argv[1] if len(sys.argv) > 1 else "evaluation"
tasks = load_split(split)

c = Counter()
n = len(tasks)


def is_subgrid(small, big):
    """Does `small` appear as a contiguous window inside `big`?"""
    sh, sw = small.shape
    bh, bw = big.shape
    if sh > bh or sw > bw:
        return False
    for i in range(bh - sh + 1):
        for j in range(bw - sw + 1):
            if np.array_equal(big[i:i + sh, j:j + sw], small):
                return True
    return False


for t in tasks:
    ins = [x for x, _ in t.train]
    outs = [y for _, y in t.train]
    same_shape = all(x.shape == y.shape for x, y in zip(ins, outs))
    const_out_shape = len({y.shape for y in outs}) == 1
    out_smaller = all(y.size < x.size for x, y in zip(ins, outs))
    out_bigger = all(y.size > x.size for x, y in zip(ins, outs))
    sub = all(is_subgrid(y, x) for x, y in zip(ins, outs)) and not same_shape
    in_colors = max(len(np.unique(x)) for x in ins)
    out_colors = max(len(np.unique(y)) for y in outs)
    n_obj = int(np.mean([len(connected_components(x, bg=background_color(x),
                                                  diag=True, same_color=False))
                         for x in ins]))
    new_colors = any(set(np.unique(y).tolist()) - set(np.unique(x).tolist())
                     for x, y in zip(ins, outs))
    maxdim = max(max(x.shape) for x in ins)

    c["same_shape"] += same_shape
    c["const_out_shape"] += const_out_shape
    c["out_smaller"] += out_smaller
    c["out_bigger"] += out_bigger
    c["out_is_subgrid_of_in"] += sub
    c["out_introduces_new_color"] += new_colors
    c["in_colors<=3"] += in_colors <= 3
    c["in_colors>=6"] += in_colors >= 6
    c["objects<=3"] += n_obj <= 3
    c["objects>=10"] += n_obj >= 10
    c["maxdim<=10"] += maxdim <= 10
    c["maxdim>=25"] += maxdim >= 25
    c["n_train>=4"] += len(t.train) >= 4
    c["multi_test"] += t.n_test > 1

print(f"split={split}  tasks={n}")
for k, v in c.most_common():
    print(f"  {k:28s} {v:4d}  ({100*v/n:5.1f}%)")
