"""skeptic of v0-single-test-first: raw no-candidate rates by n_test and prompt, 61K and 45K, per task."""
import json, os, sys, collections
os.environ['BM4_QUIET'] = '1'
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/routing-order/')
import ro4_sim as S
q = S.build_queue()
grp = collections.defaultdict(list)
for it in q:
    if it['v'] != 0:
        continue
    g = 'multi' if it['n_test'] > 1 else ('nt1-long' if it['ptok'] >= 14000 else 'nt1')
    grp[g].append(it)
T = S.T
for g, L in sorted(grp.items()):
    r61 = [T[it['k']]['q61'] for it in L if T[it['k']].get('q61')]
    r45 = [T[it['k']]['q45'] for it in L if T[it['k']].get('q45')]
    tasks = len(set(it['task'] for it in L))
    print(f"{g:9s} n {len(L):3d} tasks {tasks:3d} | 61K {sum(x['correct'] for x in r61)}/{len(r61)}"
          f" | 45K {sum(x['correct'] for x in r45)}/{len(r45)} | src {collections.Counter(it['src'] for it in L)}"
          f" | mean p used {sum(it['p'] for it in L)/len(L):.3f} | big>=600 {sum(it['cells']>=600 for it in L)}"
          f" | reached {sum(it['reached'] for it in L)}")
# rates of no-cand multi by big / small
for g in ('multi', 'nt1'):
    for big in (False, True):
        L = [it for it in grp[g] if (it['cells'] >= 600) == big and it['src'] in ('real61', 'imp45')]
        if L:
            print(f"  {g} big={big}: n {len(L)} mean p {sum(it['p'] for it in L)/len(L):.3f}")
