"""Time-averaged KV demand of v7's Qwen phase at C=24 streams, from real trace lengths.
Each output occupies (prompt + generated so far) KV tokens while decoding; forced outputs then
re-prefill prompt+trace (+commit answer). Streams decode at an equal per-stream rate; queue refills
as streams finish (v7 is compute-bound: the queue never empties before the deadline).
Pool: FP8 1,231,485 tokens [V v5/v7 server log]; INT4 g128 ~1.52M [M QUANT_PLAN 3.2]."""
import json, random, statistics
P = r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/'
rows = [json.loads(l) for l in open(P + 'meas1/holdout_traces.jsonl', encoding='utf-8')]
rows += [json.loads(l) for l in open(P + 'gold_rental/kit/g2c_traces.jsonl', encoding='utf-8')]
items = [(r['prompt_tokens'], r['stage1_tokens'], r['mode']) for r in rows]
print('n traces', len(items), 'median prompt', statistics.median(i[0] for i in items),
      'mean stage1', round(statistics.mean(i[1] for i in items)))

def sim(items, C=24, scale_prompt=1.0, seed=0, T=200000):
    rnd = random.Random(seed)
    def new():
        p, s, m = rnd.choice(items)
        p = int(p * scale_prompt)
        # phases: decode s tokens (KV grows p..p+s); if forced: commit answer ~1500 tok at ctx p+s
        return {'p': p, 's': s, 'g': 0, 'forced': m == 'forced', 'commit': 0}
    streams = [new() for _ in range(C)]
    # desync: random start offsets
    for st in streams:
        st['g'] = rnd.randrange(0, max(1, st['s']))
    demand = []
    step = 64  # tokens per stream per tick
    for t in range(T // step):
        tot = 0
        for i, st in enumerate(streams):
            if st['g'] < st['s']:
                st['g'] += step
            elif st['forced'] and st['commit'] < 1500:
                st['commit'] += step
            else:
                streams[i] = st = new()
            tot += st['p'] + min(st['g'], st['s']) + st['commit']
        demand.append(tot)
    return demand

for sc, lab in ((1.0, 'eval2-size prompts'), (0.4, 'prompts x0.4 (hidden-like, adam99 [U])')):
    d = sim(items, scale_prompt=sc)
    d.sort()
    mean = statistics.mean(d)
    for pool, name in ((1231485, 'FP8 1.23M'), (1520000, 'INT4 1.52M')):
        over = sum(1 for x in d if x > pool) / len(d)
        print(f'{lab:40s} {name}: mean demand {mean/1e6:.2f}M ({mean/pool:.0%}), p90 {d[int(.9*len(d))]/1e6:.2f}M, '
              f'time over pool {over:.0%}')

print('--- concurrency sweep (eval2-size prompts)')
for C in (24, 28, 32):
    d = sim(items, C=C); d.sort(); mean = statistics.mean(d)
    for pool, name in ((1231485, 'FP8 1.23M'), (1520000, 'INT4 1.52M')):
        over = sum(1 for x in d if x > pool) / len(d)
        print(f'C={C} {name}: mean {mean/pool:.0%} of pool, p90 {d[int(.9*len(d))]/pool:.0%}, p99 {d[int(.99*len(d))]/pool:.0%}, time over pool {over:.0%}')
