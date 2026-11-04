"""skeptic (sweep-margin lever): would the proposed guard 'median of last 10 forced-commit latencies < 60 s'
ever fire when prefix caching DOES work?  A cached commit still has to DECODE its answer (stage2 tokens) at the
per-sequence rate of a 24-stream batch.  Inputs: forge/commit-quality/cq_per_trace.jsonl (stage2 of forced commits,
G2c + HOLD + EXPT), per-seq rates from Kaggle logs (EXP-T server log: 340-450 tok/s aggregate at 24 running,
long contexts; v7 commit log 515-600 tok/s at short contexts)."""
import json, statistics as st
R = [json.loads(l) for l in open('C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/commit-quality/cq_per_trace.jsonl')]
f = sorted(r['stage2'] for r in R if r['mode'] == 'forced' and r.get('stage2'))
print(f'forced commits with stage2: n={len(f)}  median {st.median(f):.0f}  mean {st.mean(f):.0f}  p10 {f[len(f)//10]}  p90 {f[int(len(f)*0.9)]}  max {f[-1]}')
def q(xs, p): return xs[min(len(xs)-1, int(p*len(xs)))]
for agg in (340, 400, 450, 515):
    rate = agg / 24
    lat = sorted(s / rate for s in f)
    # median of a window of 10 consecutive commits: simulate by sampling
    import random
    random.seed(0)
    meds = sorted(st.median(random.sample(lat, 10)) for _ in range(20000))
    p_fire = sum(m < 60 for m in meds) / len(meds)
    print(f'agg {agg} tok/s -> {rate:4.1f} tok/s/seq: CACHED commit latency median {st.median(lat):5.0f} s, p90 {q(lat,0.9):5.0f} s, '
          f'max {lat[-1]:5.0f} s; P(median-of-10 < 60 s) = {p_fire:.2f}')
# uncached: add re-prefill of ~65K prompt+trace at ~1,335 tok/s (v7 commit-wave prefill while decoding)
print('uncached adds ~65,000/1,335 = %.0f s of prefill (v7 log rate), so the TTFT gap (cached ~1-5 s vs ~49 s) is the clean signal,' % (65000/1335))
print('not total latency.')
