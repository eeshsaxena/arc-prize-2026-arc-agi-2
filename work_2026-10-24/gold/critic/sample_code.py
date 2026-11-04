import numpy as np
from collections import deque, Counter

def components(g, bg=0, diag=False):
    h, w = g.shape
    seen = np.zeros((h, w), bool)
    comps = []
    nbrs = [(1,0),(-1,0),(0,1),(0,-1)] + ([(1,1),(1,-1),(-1,1),(-1,-1)] if diag else [])
    for i in range(h):
        for j in range(w):
            if g[i, j] == bg or seen[i, j]:
                continue
            q = deque([(i, j)]); seen[i, j] = True; cells = []
            while q:
                a, b = q.popleft(); cells.append((a, b))
                for da, db in nbrs:
                    x, y = a + da, b + db
                    if 0 <= x < h and 0 <= y < w and not seen[x, y] and g[x, y] != bg:
                        seen[x, y] = True; q.append((x, y))
            comps.append(cells)
    return comps

def bbox(cells):
    rs = [c[0] for c in cells]; cs = [c[1] for c in cells]
    return min(rs), min(cs), max(rs), max(cs)

def background(g):
    return Counter(g.flatten().tolist()).most_common(1)[0][0]

def find_markers(g, bg):
    out = {}
    for comp in components(g, bg):
        colors = Counter(int(g[a, b]) for a, b in comp)
        if len(comp) == 1:
            out.setdefault(int(g[comp[0]]), []).append(comp[0])
    return out

def draw_line(o, r0, c0, dr, dc, color, stop_colors):
    h, w = o.shape
    r, c = r0 + dr, c0 + dc
    while 0 <= r < h and 0 <= c < w:
        if o[r, c] in stop_colors:
            break
        o[r, c] = color
        r += dr; c += dc

def transform(grid):
    g = np.array(grid, dtype=int)
    bg = background(g)
    o = g.copy()
    comps = components(g, bg)
    big = max(comps, key=len) if comps else []
    if not big:
        return o.tolist()
    r0, c0, r1, c1 = bbox(big)
    frame_color = Counter(int(g[a, b]) for a, b in big).most_common(1)[0][0]
    markers = find_markers(g, bg)
    for color, pts in markers.items():
        if color == frame_color:
            continue
        for (r, c) in pts:
            if r0 <= r <= r1 and c0 <= c <= c1:
                for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):
                    draw_line(o, r, c, dr, dc, color, {frame_color})
            else:
                rr = min(max(r, r0), r1); cc = min(max(c, c0), c1)
                o[rr, cc] = color
    inner = o[r0 + 1:r1, c0 + 1:c1]
    if inner.size and (inner == bg).all():
        inner[:, :] = frame_color
    for comp in comps:
        if comp is big or len(comp) < 2:
            continue
        a0, b0, a1, b1 = bbox(comp)
        patch = g[a0:a1 + 1, b0:b1 + 1]
        if np.array_equal(patch, patch[::-1]) and np.array_equal(patch, patch[:, ::-1]):
            o[a0:a1 + 1, b0:b1 + 1] = np.where(patch == bg, bg, frame_color)
    return o.tolist()
