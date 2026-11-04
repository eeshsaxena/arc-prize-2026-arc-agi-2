"""skeptic-half-cost-nvarc, step 1: paired full-cost vs half-cost evidence from the ONLY same-task log we have
(sonic240612 arc26-nvarc-full-half-q20-4xl4, 20 public-eval tasks on Kaggle 4xL4).
Pass A = 128 seqs / 16 views, task_cap 1200; pass B = 64 seqs / 8 views, task_cap 700, independent seeds, run AFTER A.
(a) per-task time ratio B/A (uncapped tasks only, because B's 700 s cap truncates the expensive tail);
(b) per-output correct-candidate coverage and correct-view counts (from the pooled ALL_CORRECT listing; '.b.' = pass B)."""
import re, statistics as st, collections, sys
sys.stdout.reconfigure(encoding='utf-8')
P = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/notebooks_new/raw/rendered_sonic240612_arc26-nvarc-full-half-q20-4xl4.txt'
L = open(P, encoding='utf-8', errors='replace').read().split('\n')
ia = [i for i, l in enumerate(L) if 'pass-A rc=' in l][-1]
ib = [i for i, l in enumerate(L) if '[pass-B:seedB] rc=' in l][-1]
def times(lo, hi):
    d = {}
    for l in L[lo:hi]:
        m = re.search(r'finished (\w{8}) in ([0-9.]+)s', l)
        if m: d[m.group(1)] = float(m.group(2))
    return d
A = times(0, ia); B = times(ia, ib)
capA, capB = 1200, 700
rows = []
for k in A:
    if k in B:
        rows.append((k, A[k], B[k], A[k] >= capA, B[k] >= capB))
unc = [(k, a, b) for k, a, b, ca, cb in rows if not ca and not cb]
print(f'tasks paired {len(rows)}; uncapped in both {len(unc)}')
print(f'  sum A {sum(A.values())/60:.1f} task-min, sum B {sum(B.values())/60:.1f} task-min -> ratio {sum(B.values())/sum(A.values()):.3f} (B capped at 700 s on {sum(r[4] for r in rows)} tasks)')
ra = [b / a for k, a, b in unc]
print(f'  uncapped: sum-ratio {sum(b for _,_,b in unc)/sum(a for _,a,_ in unc):.3f}; per-task median {st.median(ra):.3f} mean {st.mean(ra):.3f} '
      f'min {min(ra):.2f} max {max(ra):.2f}')
big = [(k, a, b) for k, a, b in unc if a >= 600]
if big:
    print(f'  uncapped tasks with A >= 600 s (the tail that sets hidden coverage): n {len(big)} sum-ratio {sum(b for _,_,b in big)/sum(a for _,a,_ in big):.3f}')
capped = [(k, a, b) for k, a, b, ca, cb in rows if ca or cb]
print('  capped tasks (A, B s):', ', '.join(f'{k} {a:.0f}/{b:.0f}' for k, a, b in capped))
print(f'  wall: pass A 62.7 min vs pass B 38.4 min = 0.612 (includes B cap truncation + warm page cache)')

# (b) coverage
st_ = [i for i, l in enumerate(L) if '--- pooled A+B ---' in l][-1]
en = [i for i, l in enumerate(L) if re.search(r'subkeys: \d+/\d+', l) and i > st_][0]
CA, CB = collections.Counter(), collections.Counter()
for l in L[st_:en]:
    m = re.search(r'ALL_CORRECT:.*\[(\w{8}_\d+)\.(.*)\]', l)
    if m:
        (CB if '.b.' in m.group(2) + '.' else CA)[m.group(1)] += 1
keys = sorted(set(CA) | set(CB))
print('\nper-output correct views (A of 16 | B of 8):')
for k in keys:
    print(f'  {k}: A {CA[k]:2d}  B {CB[k]}')
print(f'outputs with a correct candidate: A {len(CA)}  B {len(CB)}  union {len(keys)} (of ~29 outputs on 20 tasks)')
print(f'correct views per view: A {sum(CA.values())/16:.2f}  B {sum(CB.values())/8:.2f}  -> per-view ratio {sum(CB.values())/8/(sum(CA.values())/16):.2f}')
# vote distribution of the correct grid: what fraction would rv-thresholds route
for name, C, n in (('A', CA, 16), ('B', CB, 8)):
    vs = sorted(C.values())
    print(f'  {name} correct-grid votes: {vs}')
print('pass-A-alone kgmon acc 6.7/20; pooled A+B 6.7/20 (log); B-alone selection accuracy is NOT in the log.')
