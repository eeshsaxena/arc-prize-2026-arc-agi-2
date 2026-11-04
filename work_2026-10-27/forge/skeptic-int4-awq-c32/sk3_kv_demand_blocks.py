"""skeptic-int4-awq-c32 SK3: outside-in kv_demand_sim.py re-done in vLLM 0.27.1 BLOCK units.
The original compared sum(prompt + generated) tokens with the reported 'GPU KV cache size' (1,231,485 tokens), which
vLLM computes for a max-length (81,920) request: N_blocks x 1600 x 51.2/61. Real requests are shorter, and every
running request also holds (1 + num_spec) = 3 GDN state pages for each of the 3 GDN groups = 9 blocks of 1600-token
pages (MambaSpec.max_memory_usage_bytes, mode none; forge/engine-layout/vllm_src/vllm_v1_kv_cache_interface.py:729;
el1 reproduces the log's 15.03x only with 9). Demand per request = ceil(ctx/1600) + 9 blocks.
Pools: FP8 917 blocks (11.9 GiB, v7 log); AWQ g32 ~14.3 GiB -> 1102; RedHat g128 ~14.7 GiB -> 1133 (QUANT_PLAN 3.2).
Same trace mix (104 real traces) and same stream model as forge/outside-in/kv_demand_sim.py."""
import json, math, random, statistics
P = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/'
rows = [json.loads(l) for l in open(P + 'meas1/holdout_traces.jsonl', encoding='utf-8')]
rows += [json.loads(l) for l in open(P + 'gold_rental/kit/g2c_traces.jsonl', encoding='utf-8')]
items = [(r['prompt_tokens'], r['stage1_tokens'], r['mode']) for r in rows]
G, BLK = 9, 1600


def sim(C=24, scale_prompt=1.0, seed=0, T=200000):
    rnd = random.Random(seed)
    def new():
        p, s, m = rnd.choice(items)
        return {'p': int(p * scale_prompt), 's': s, 'g': 0, 'forced': m == 'forced', 'commit': 0}
    streams = [new() for _ in range(C)]
    for st in streams:
        st['g'] = rnd.randrange(0, max(1, st['s']))
    tok, blk = [], []
    step = 64
    for _ in range(T // step):
        t = b = 0
        for i, st in enumerate(streams):
            if st['g'] < st['s']:
                st['g'] += step
            elif st['forced'] and st['commit'] < 1500:
                st['commit'] += step
            else:
                streams[i] = st = new()
            ctx = st['p'] + min(st['g'], st['s']) + st['commit']
            t += ctx
            b += math.ceil(ctx / BLK) + G
        tok.append(t); blk.append(b)
    return tok, blk


for sc, lab in ((1.0, 'eval2-size prompts'), (0.4, 'prompts x0.4 (hidden-like [U])')):
    print('==', lab)
    for C in (24, 28, 32):
        tok, blk = sim(C=C, scale_prompt=sc)
        tok.sort(); blk.sort()
        n = len(blk)
        line = f'C={C}: outside-in token view vs 1.23M: mean {statistics.mean(tok) / 1231485:.0%} p99 {tok[int(.99 * n)] / 1231485:.0%} | block view:'
        for nb, name in ((917, 'FP8 917'), (1102, 'AWQ 1102'), (1133, 'g128 1133')):
            over = sum(1 for x in blk if x > nb) / n
            line += f'  {name}: mean {statistics.mean(blk) / nb:.0%} p99 {blk[int(.99 * n)] / nb:.0%} over {over:.0%}'
        print(line)
