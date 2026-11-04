#!/usr/bin/env python3
"""routing-order step 2: solve rate, tokens and solves per 1M tokens / per 1M engine-tokens by tier and feature,
separately on G2c (48, 61K), MEAS-1 holdout (56, 61K, NEW) and G2 (98, 45K).
Engine cost DET = completion tokens + PW * re-prefilled tokens (forced commit re-sends prompt + stage1) + PW * prompt.
PW = 0.17 (exp2_cacheaware) and 0.30 (v7 commit log: 515 -> 121 tok/s during ~1,335 tok/s prefill)."""
import json, os, collections, math
HERE = os.path.dirname(os.path.abspath(__file__))
T = json.load(open(os.path.join(HERE, 'ro1_table.json')))


def det(q, ptok, pw):
    re = (ptok + q['s1']) if q['mode'] != 'natural' else 0
    return q['s1'] + q['s2'] + pw * (re + ptok)


def tier(r):
    v = r['votes']
    return 'v0' if v == 0 else ('v1' if v == 1 else ('v2' if v == 2 else ('v3' if v == 3 else 'v4+')))


def stats(rows, qk, label):
    n = len(rows)
    if not n:
        return f'{label:34s} n   0'
    ok = sum(r[qk]['correct'] for r in rows)
    wok = sum(r['w'] * r[qk]['correct'] for r in rows)
    tok = sum(r[qk]['s1'] + r[qk]['s2'] for r in rows)
    d17 = sum(det(r[qk], r['ptok'], 0.17) for r in rows)
    d30 = sum(det(r[qk], r['ptok'], 0.30) for r in rows)
    nat = sum(r[qk]['mode'] == 'natural' for r in rows)
    lo, hi = wilson(ok, n)
    return (f'{label:34s} n {n:3d} solved {ok:2d} ({ok / n:4.0%} [{lo:3.0%},{hi:3.0%}]) w-solved {wok:5.1f}  nat {nat:2d}  '
            f'tok/out {tok / n / 1e3:5.1f}K  solves/1M tok {ok / tok * 1e6:5.2f}  w/1M DET.17 {wok / d17 * 1e6:5.2f}  '
            f'w/1M DET.30 {wok / d30 * 1e6:5.2f}')


def wilson(k, n, z=1.0):
    if n == 0:
        return 0, 1
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


sets = {
    'G2c 61K (48)': ([r for r in T if 'q61' in r and r['q61']['src'] == 'g2c'], 'q61'),
    'HOLDOUT 61K (56, new)': ([r for r in T if 'q61' in r and r['q61']['src'] == 'ho'], 'q61'),
    'POOLED 61K (104)': ([r for r in T if 'q61' in r], 'q61'),
    'G2 45K (98)': ([r for r in T if 'q45' in r], 'q45'),
}
feats = {
    'tier': tier,
    'cells>=600': lambda r: f'big {r["cells"] >= 600}',
    'cells bucket': lambda r: 'c<100' if r['cells'] < 100 else ('c100-299' if r['cells'] < 300 else ('c300-599' if r['cells'] < 600 else 'c>=600')),
    'prompt bucket': lambda r: 'p<4K' if r['ptok'] < 4000 else ('p4-8K' if r['ptok'] < 8000 else ('p8-14K' if r['ptok'] < 14000 else 'p>=14K')),
    'shape kind': lambda r: r['shape_kind'],
    'n_test': lambda r: f'ntest {min(r["n_test"], 3)}',
    'n_train': lambda r: f'ntrain {min(r["n_train"], 5)}',
    'n_grids (cand)': lambda r: 'ng0' if r['n_grids'] == 0 else ('ng1-5' if r['n_grids'] <= 5 else ('ng6-15' if r['n_grids'] <= 15 else 'ng>15')),
    'tier x big': lambda r: f'{"cand" if r["votes"] > 0 else "nocand"} big {r["cells"] >= 600}',
}
out = []
for sname, (rows, qk) in sets.items():
    out.append(f'\n==================== {sname}')
    out.append(stats(rows, qk, 'ALL'))
    for fname, f in feats.items():
        out.append(f'-- {fname}')
        g = collections.defaultdict(list)
        for r in rows:
            g[f(r)].append(r)
        for kk in sorted(g):
            out.append(stats(g[kk], qk, '  ' + str(kk)))
txt = '\n'.join(out)
print(txt)
open(os.path.join(HERE, 'ro2_describe_output.txt'), 'w').write(txt)
