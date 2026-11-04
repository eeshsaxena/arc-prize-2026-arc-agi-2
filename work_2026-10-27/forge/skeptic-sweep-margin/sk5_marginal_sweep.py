"""skeptic: marginal value of letting the in-flight traces run D more tokens before the sweep, LENGTH-BIASED
(the traces in flight at a random instant are mostly the long, forced-destined ones), vs the fluid average bm4 uses.
Inputs: G2c traces + replays (cuts 24.6K..55.3K) and MEAS-1 holdout traces + replays (32.8K, 45.1K); full traces at 61,440.
c_i(cut) = correctness if trace i is cut at `cut` and force-committed (natural finish before cut -> its natural result);
below the smallest replay cut, a forced commit is scored 0 (forced commits are ~9.5% right even at 61K)."""
import json, random, statistics as st
B = 'C:/Users/eeshs/Downloads/arc-prize-2026/'
sets = [(B + 'work_2026-10-27/gold_rental/kit/g2c_traces.jsonl', B + 'work_2026-10-07/qwen38/g2c_results/g2c_replay.jsonl'),
        (B + 'work_2026-10-27/meas1/holdout_traces.jsonl', B + 'work_2026-10-27/meas1/holdout_replay.jsonl')]
T = []
for tp, rp in sets:
    rep = {}
    for l in open(rp):
        r = json.loads(l); rep.setdefault(r['key'], {})[r['cap']] = bool(r['correct'])
    for l in open(tp, encoding='utf-8'):
        r = json.loads(l)
        L = min(61440, r['stage1_tokens']); nat = r['mode'] == 'natural'
        cuts = dict(rep.get(r['key'], {})); cuts[61440] = bool(r['correct'])
        T.append((L, nat, bool(r['correct']), sorted(cuts.items())))
def c(tr, x):
    L, nat, ok, cuts = tr
    if x >= L:
        return 1.0 if ok else 0.0
    v = 0.0
    for cap, okc in cuts:
        if cap <= x:
            v = 1.0 if okc else 0.0
    return v
rng = random.Random(1)
tot_tok = sum(t[0] for t in T); tot_ok = sum(1 for t in T if t[2])
print(f'traces {len(T)}; full-run average {tot_ok / len(T):.3f} solves/output, {1e6 * tot_ok / tot_tok:.2f} solves per 1M think tokens')
for D in (5000, 6700, 8000):
    gains = []
    for _ in range(200000):
        tr = rng.choices(T, weights=[t[0] for t in T])[0]   # length-biased: in flight now
        x = rng.uniform(0, tr[0])
        gains.append(c(tr, min(tr[0], x + D)) - c(tr, x))
    g = st.mean(gains)
    print(f'D {D:5d} tokens more per in-flight trace: +{g:.4f} solves/trace = {1e6 * g / D:.2f} solves per 1M marginal tokens '
          f'({1e6 * g / D / (1e6 * tot_ok / tot_tok):.2f}x the average rate)')
