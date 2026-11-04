"""skeptic: does a CACHED deadline sweep finish inside the shortened timeout?
qwen_phase.py sweep(): timeout = end_time - 90 - now = margin - 90 s  (300 -> 210 s, 720 -> 630 s).
Fluid model, 24 commits submitted at t=0 in inflight order (FCFS admission, one chunked prefill at a time because a
partially-prefilled request is 'running' and takes the step budget first):
  * answer tokens ~ forced-commit stage2 empirical (cq_per_trace.jsonl, n=94; median 1473, 19/94 at 2730), cap 3072
  * per-seq decode r(n) = 1/(0.029 + 0.00133 n) tok/s (EXP-T Kaggle log: ~16 at n=24 long ctx, ~19 at n=11-13, ~30 at n=3)
  * prefill 1,335 tok/s while decode drops to 121/515 = 23% (v7 commit log, line ~PROBE / commit wave)
  * cached commit: uncached remainder U(0,1600) (block size 1600 from server log) + 30 FORCE_COMMIT tokens
  * k full misses (preempted at the sweep: EXP-T log shows Waiting 2-6 of 24 at 97-99% KV; el2 predicts MORE
    preemption with align-mode caching), uncached prefix U(5K, 60K); plus E evicted tail blocks spread over the rest.
Output: share of sweep commits finished within the timeout, and the bm4 charge (sweep worth 0.91 pts, sk2)."""
import json, random, statistics as st
R = [json.loads(l) for l in open('C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/commit-quality/cq_per_trace.jsonl')]
ANS = [min(3072, r['stage2']) for r in R if r['mode'] == 'forced' and r.get('stage2')]
def r_of(n): return 1.0 / (0.029 + 0.00133 * max(1, n))
def sim(k_miss, evict_blocks, T, seed, n=24, P=1335.0, slow=0.23, dt=0.5):
    rng = random.Random(seed)
    jobs = []
    for i in range(n):
        pre = rng.uniform(0, 1600) + 30
        jobs.append({'pre': pre, 'ans': rng.choice(ANS)})
    for j in rng.sample(range(n), k_miss):
        jobs[j]['pre'] = rng.uniform(5000, 60000)
    for _ in range(evict_blocks):          # an evicted tail block = 1,600 more tokens to prefill for that commit
        rng.choice(jobs)['pre'] += 1600
    t, done = 0.0, 0
    order = list(range(n))                 # FCFS admission in inflight order
    while t < T:
        pf = [j for j in order if jobs[j]['pre'] > 0]
        dec = [j for j in order if jobs[j]['pre'] <= 0 and jobs[j]['ans'] > 0]
        if not pf and not dec:
            break
        rate = r_of(len(dec)) * (slow if pf else 1.0)
        if pf:
            budget = P * dt
            for j in pf:                   # head of queue first; budget spills to the next (small remainders)
                use = min(budget, jobs[j]['pre']); jobs[j]['pre'] -= use; budget -= use
                if budget <= 0: break
        for j in dec:
            jobs[j]['ans'] -= rate * dt
        t += dt
    fin = sum(1 for j in jobs if j['pre'] <= 0 and j['ans'] <= 0)
    return fin / n
print(f'answer tokens: n {len(ANS)} median {st.median(ANS):.0f} mean {st.mean(ANS):.0f} max {max(ANS)}')
print('margin(s) timeout(s) | finished share for k full misses (evicted tail blocks 40):')
for margin in (300, 360, 420, 480, 720):
    T = margin - 90
    row = []
    for k in (0, 2, 4, 6):
        fs = [sim(k, 40, T, s) for s in range(300)]
        row.append(f'k={k}: {st.mean(fs):.2f} (p10 {sorted(fs)[30]:.2f})')
    print(f'{margin:>5} {T:>5}   ' + '  '.join(row))
print('perfect cache (k=0, no evictions):', {m: round(st.mean(sim(0, 0, m - 90, s) for s in range(300)), 2) for m in (240, 300, 360)})
print('bm4 charge: lost share x 0.91 pts (sk2: sweep worth 0.91 on the public half); gain of 12->5 min = +0.18 raw / +0.105 shrunk')
