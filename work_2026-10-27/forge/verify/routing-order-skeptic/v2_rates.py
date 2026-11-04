"""Skeptic check 2: raw v0 rates by n_test / long-prompt, per INDEPENDENT trace source (G2c 61K, holdout 61K, G2 45K),
with Fisher exact p-values; and the q45 outcomes of the 5 long single-test outputs."""
import json, collections, math
R = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/routing-order/'
T = json.load(open(R + 'ro1_table.json'))
import os, sys
os.environ['BM4_QUIET'] = '1'
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/budget_math/')
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import bm4_designs as D
_, REACHED = D.nv_part(dict(D.BASE, S=420, cap=61440, rv=3, sweep_margin=12))

def grp(r):
    v = r['votes'] if REACHED[r['key']] else 0
    if v >= 3: return 'v3+'
    if v > 0: return 'cand'
    if r['n_test'] > 1: return 'v0 multi'
    return 'v0 nt1 long' if r['ptok'] >= 14000 else 'v0 nt1 short'

def fisher(a, n1, b, n2):
    # two-sided Fisher exact for a/n1 vs b/n2
    from math import comb
    K = a + b; N = n1 + n2
    def pr(x): return comb(n1, x) * comb(n2, K - x) / comb(N, K)
    p0 = pr(a)
    return sum(pr(x) for x in range(max(0, K - n2), min(n1, K) + 1) if pr(x) <= p0 + 1e-12)

for src_name, sel in (('G2c 61K', lambda r: 'q61' in r and r['q61']['src'] == 'g2c', ),
                      ('HOLDOUT 61K', lambda r: 'q61' in r and r['q61']['src'] == 'ho'),
                      ('G2 45K', lambda r: 'q45' in r)):
    c = collections.defaultdict(lambda: [0, 0, 0.0, set()])
    for r in T:
        if not sel(r): continue
        q = r['q61'] if src_name != 'G2 45K' else r['q45']
        g = grp(r)
        c[g][0] += 1; c[g][1] += q['correct']; c[g][2] += r['w'] * q['correct']; c[g][3].add(r['task'])
    print(f'== {src_name}')
    for g in ('cand', 'v0 nt1 long', 'v0 nt1 short', 'v0 multi', 'v3+'):
        n, k, ws, ts = c[g]
        print(f'   {g:13s} {k:2d}/{n:2d} correct ({len(ts)} tasks)  w-solves {ws:.1f}')
    s = [c['v0 nt1 long'][i] + c['v0 nt1 short'][i] for i in (0, 1)]
    m = c['v0 multi'][:2]
    if s[0] and m[0]:
        print(f'   single-test v0 {s[1]}/{s[0]} vs multi-test v0 {m[1]}/{m[0]}: Fisher two-sided p = {fisher(s[1], s[0], m[1], m[0]):.3f}')

print('\n== pooled 61K (G2c + holdout), and pooled "any sample" (61K or 45K, counting each sample)')
for lab, use45 in (('61K only', False), ('61K + 45K samples', True)):
    c = collections.defaultdict(lambda: [0, 0])
    for r in T:
        g = grp(r)
        for key in (('q61', 'q45') if use45 else ('q61',)):
            if key in r:
                c[g][0] += 1; c[g][1] += r[key]['correct']
    s = [c['v0 nt1 long'][i] + c['v0 nt1 short'][i] for i in (0, 1)]
    m = c['v0 multi']
    print(f'   {lab}: long {c["v0 nt1 long"][1]}/{c["v0 nt1 long"][0]}, short single {c["v0 nt1 short"][1]}/{c["v0 nt1 short"][0]}, '
          f'multi {m[1]}/{m[0]}, cand {c["cand"][1]}/{c["cand"][0]}; single vs multi Fisher p = {fisher(s[1], s[0], m[1], m[0]):.3f}')

print('\n== the 5 long single-test v0 outputs, every sample we have')
for r in T:
    if grp(r) == 'v0 nt1 long':
        a = r.get('q61'); b = r.get('q45')
        print(f"   {r['key']:12s} ptok {r['ptok']:6d} cells {r['cells']:6.1f} reached {REACHED[r['key']]}  "
              f"61K: {('%s %s %dK' % (a['src'], 'OK' if a['correct'] else 'x', (a['s1'] + a['s2']) // 1000)) if a else '-':16s} "
              f"45K: {('%s %s %dK' % (b['mode'], 'OK' if b['correct'] else 'x', (b['s1'] + b['s2']) // 1000)) if b else '-'}")
print('\n== all-tier n_test effect (61K): single', sum(1 for r in T if 'q61' in r and r['n_test'] == 1 and r['q61']['correct']), '/',
      sum(1 for r in T if 'q61' in r and r['n_test'] == 1), ' multi', sum(1 for r in T if 'q61' in r and r['n_test'] > 1 and r['q61']['correct']), '/',
      sum(1 for r in T if 'q61' in r and r['n_test'] > 1))
