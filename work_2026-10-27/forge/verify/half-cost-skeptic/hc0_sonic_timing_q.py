"""half-cost-skeptic, part 0: re-derive the 0.61x timing and the only per-output quality evidence for half-cost NVARC
from sonic240612 full-half-q20 (20 eval tasks, Kaggle 4xL4): pass A = 128 seq / 16 views / cap 1200 s,
pass B = 64 seq / 8 views / cap 700 s / independent seeds. Also a binomial-thinning prior for the 16 -> 8 view
candidate-coverage loss on OUR eval2 NVARC votes (route_feats_eval2.json, V100 run, 33 solved outputs)."""
import re, json, random, math
F = r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/notebooks_new/raw/rendered_sonic240612_arc26-nvarc-full-half-q20-4xl4.txt'
L = open(F, encoding='utf-8', errors='replace').read().split('\n')
iA = next(i for i, l in enumerate(L) if re.search(r'pass-A rc=\d+ took', l))
iB = next(i for i, l in enumerate(L) if '[pass-B:seedB] rc=' in l)
def grab(lo, hi):
    tot, tr = {}, {}
    for l in L[lo:hi]:
        m = re.search(r'finished (\w{8}) in ([0-9.]+)s', l)
        if m: tot[m.group(1)] = float(m.group(2))
        m = re.search(r'training stats for puzzle (\w{8}): TrainOutput.*?train_runtime.: ([0-9.]+)', l)
        if m: tr[m.group(1)] = float(m.group(2))
    return tot, tr
A, At = grab(0, iA); B, Bt = grab(iA, iB)
ks = sorted(set(A) & set(B))
print(f'tasks {len(ks)}; pass A wall 62.7 min, pass B 38.4 min (log) -> {38.4 / 62.7:.3f}')
sa, sb = sum(A[k] for k in ks), sum(B[k] for k in ks)
print(f'sum task-s A {sa:.0f} B {sb:.0f} ratio {sb / sa:.3f}')
unc = [k for k in ks if A[k] < 1150 and B[k] < 690]
cap = [k for k in ks if k not in unc]
print(f'uncapped in both ({len(unc)}): ratio {sum(B[k] for k in unc) / sum(A[k] for k in unc):.3f}; '
      f'capped ({len(cap)}: {cap}): {sum(B[k] for k in cap) / sum(A[k] for k in cap):.3f}')
print(f'TTT train ratio {sum(Bt[k] for k in ks) / sum(At[k] for k in ks):.3f}; non-TTT (uncapped) ratio '
      f'{sum(B[k] - Bt[k] for k in unc) / sum(A[k] - At[k] for k in unc):.3f}')
rat = sorted(B[k] / A[k] for k in unc)
print('per-task ratios (uncapped):', ' '.join(f'{r:.2f}' for r in rat))
random.seed(3); bs = []
for _ in range(5000):
    s = [random.choice(unc) for _ in unc]
    bs.append(sum(B[k] for k in s) / sum(A[k] for k in s))
bs.sort(); print(f'bootstrap ratio (uncapped) 90% [{bs[250]:.3f}, {bs[4750]:.3f}]')

# candidate coverage: ALL_CORRECT lines of the pooled block (".b." = pass B)
i0 = next(i for i, l in enumerate(L) if l.strip() == '--- pooled A+B ---')
i1 = next(i for i in range(i0, len(L)) if 'subkeys:' in L[i])
ca, cb = {}, {}
for l in L[i0:i1]:
    m = re.search(r'ALL_CORRECT: .*\[(\w{8}_\d)\.(.*)\]', l)
    if m:
        d = cb if '.b.out' in m.group(2) else ca
        d[m.group(1)] = d.get(m.group(1), 0) + 1
print(f'correct-candidate outputs: A {len(ca)} (views {sum(ca.values())}/460 samples) | B {len(cb)} (views {sum(cb.values())}/204 samples)')
print('  per output A->B correct-view counts:', ', '.join(f'{k} {ca.get(k, 0)}->{cb.get(k, 0)}' for k in sorted(set(ca) | set(cb))))
print('  selected (score_kgmon top-2): pass A alone 6.7/20, pooled A+B 6.7/20; pass B alone NOT printed in the log')

# thinning prior on our eval2 votes
rf = json.load(open(r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/qwen38/route_feats_eval2.json'))
sv = [r['top_votes'] for r in rf if r['status'] == 'solved']
thin = sum(1 - 0.5 ** v for v in sv) / len(sv)
indep = sum((1 - (1 - min(v, 15.9) / 16) ** 8) / (1 - (1 - min(v, 15.9) / 16) ** 16) for v in sv) / len(sv)
print(f'our eval2 solved outputs {len(sv)}: P(correct grid survives 16->8 views) thinning {thin:.3f}, '
      f'independent-run model {indep:.3f}  (coverage only; no TTT or selection loss)')
a2 = [r for r in rf if r.get('a2_only')]
print(f'a2-only solved outputs {len(a2)} of {len(sv)}; votes {[r["top_votes"] for r in a2]}')
for rv8 in (2, 3):
    exp_solved = sum(sum(math.comb(v, j) * 0.5 ** v for j in range(0, rv8)) if v > 0 else 1 for v in sv)
    exp_failed = sum(sum(math.comb(r['top_votes'], j) * 0.5 ** r['top_votes'] for j in range(0, rv8))
                     for r in rf if r['status'] == 'failed')
    print(f'route at 8 views votes<{rv8} (thinned, P(v8<rv)): NVARC-solved routed {exp_solved:.1f} (16-view rv3: '
          f'{sum(1 for v in sv if v < 3)}), NVARC-failed-with-candidate routed {exp_failed:.1f} (16-view rv3: '
          f'{sum(1 for r in rf if r["status"] == "failed" and r["top_votes"] < 3)} of {sum(1 for r in rf if r["status"] == "failed")})')
