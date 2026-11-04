"""G2c paired truncation replays by NVARC tier and size: solves at each cap, tokens, and the 45K-equivalent."""
import json, collections, random
B = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/qwen38/'
rf = {r['key']: r for r in json.load(open(B + 'route_feats_eval2.json'))}
tr = {json.loads(l)['key']: json.loads(l) for l in open(B + 'g2c_results/g2c_traces.jsonl')}
rp = collections.defaultdict(dict)
for l in open(B + 'g2c_results/g2c_replay.jsonl'):
    r = json.loads(l); rp[r['key']][r['cap']] = r
g2 = {json.loads(l)['key']: json.loads(l) for l in open(B + 'g2_results/g2.jsonl')}
CAPS = [24576, 32768, 40960, 49152, 55296, 61440]
def at(k, c):
    t = tr[k]
    if c == 61440: return t['correct'], t['stage1_tokens'] + (t.get('stage2_tokens') or 0)
    r = rp[k].get(c)
    if r is None and t['mode'] == 'natural' and t['stage1_tokens'] <= c: return t['correct'], t['stage1_tokens']
    return (None, None) if r is None else (r['correct'], r.get('tokens', c))
def tier(k):
    v = rf[k].get('top_votes') or 0
    return 'blank' if rf[k]['status'] == 'blank' else ('low' if v < 4 else 'high')
print('G2c fields', list(next(iter(tr.values())).keys()))
print('route_feats fields', list(next(iter(rf.values())).keys()))
groups = collections.defaultdict(list)
for k in tr:
    groups[tier(k)].append(k); groups['all'].append(k)
for g, ks in groups.items():
    row = []
    for c in CAPS:
        v = [at(k, c) for k in ks]; v = [x for x in v if x[0] is not None]
        row.append(f'{c//1024}K {sum(x[0] for x in v)}/{len(v)}')
    print(f'{g:6s} n {len(ks):2d}: ' + '  '.join(row))
# 45K-equivalent per output: natural finish <=45056 -> its result; else forced at 45056: use 40,960 or 49,152 replay (bounds)
lo = hi = 0; n = 0
for k, t in tr.items():
    if t['mode'] == 'natural' and t['stage1_tokens'] <= 45056:
        lo += t['correct']; hi += t['correct']
    else:
        a = at(k, 40960)[0]; b = at(k, 49152)[0]
        lo += bool(a and b); hi += bool(a or b)
    n += 1
print(f'45K-equivalent bounds on G2c: {lo}..{hi} of {n}; 60K = {sum(t["correct"] for t in tr.values())}')
# overlap with G2 (actual 45K run)
ov = [k for k in tr if k in g2]
print('overlap G2/G2c', len(ov), 'G2 45K solved', sum(bool(g2[k]['correct']) for k in ov), 'G2c 60K', sum(tr[k]['correct'] for k in ov),
      'G2c 48K replay', sum(bool(at(k, 49152)[0]) for k in ov), 'G2c 40K replay', sum(bool(at(k, 40960)[0]) for k in ov))
# G2 by tier (actual 45K)
gt = collections.defaultdict(lambda: [0, 0])
for k, r in g2.items():
    gt[tier(k)][0] += 1; gt[tier(k)][1] += bool(r['correct'])
print('G2 45K by tier', dict(gt))
# bootstrap paired gain 45K-mid -> 60K, absolute per output, all and low tier
rng = random.Random(3)
def mid45(k):
    t = tr[k]
    if t['mode'] == 'natural' and t['stage1_tokens'] <= 45056: return float(t['correct'])
    return 0.5 * (bool(at(k, 40960)[0]) + bool(at(k, 49152)[0]))
for g in ('all', 'low', 'blank'):
    ks = groups[g]
    base = sum(mid45(k) for k in ks) / len(ks); top = sum(tr[k]['correct'] for k in ks) / len(ks)
    bs = []
    for i in range(5000):
        s = [rng.choice(ks) for _ in ks]
        bs.append(sum(tr[k]['correct'] - mid45(k) for k in s) / len(s))
    bs.sort(); q = lambda p: bs[int(p * (len(bs) - 1))]
    print(f'{g:5s} n {len(ks)}: 45K-mid {base:.3f} 60K {top:.3f} ratio {top/max(base,1e-9):.2f}  abs gain {top-base:+.3f} boot 10-90% [{q(.1):+.3f}, {q(.9):+.3f}] P(gain<=0) {sum(b<=0 for b in bs)/len(bs):.3f}')
# tokens
for c in (40960, 49152, 61440):
    v = [at(k, c)[1] for k in tr]; print('mean tokens at', c, round(sum(v)/len(v)))
