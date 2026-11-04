"""Skeptic check of lever 'code execution / train-pair verification' (budget_math). Read-only on our data.
(1) G2c failure decomposition by size / cap-hit / full-write (research2/trace_mining/per_trace.jsonl)
(2) G2 (45K, 98) solves by output size
(3) external code-harness gains per unit cost (research2/methods_external/data/external_evidence.json numbers)
(4) power of the proposed rental gates (Beta-binomial, rho 0.40 from bm3), incl. baseline uncertainty
(5) prefill tax of a multi-turn REPL on our engine (enable_prefix_caching=False, v4 commit vllm_server.log line 22)"""
import json, random, statistics as st
B = 'C:/Users/eeshs/Downloads/arc-prize-2026/'
sol = json.load(open(B + 'kaggle/combined/arc-agi_evaluation2_solutions.json'))
def cells(k):
    t, i = k.rsplit('_', 1); g = sol[t][int(i)]; return len(g) * len(g[0])
pt = [json.loads(l) for l in open(B + 'work_2026-10-23/research2/trace_mining/per_trace.jsonl', encoding='utf-8')]
w = [x for x in pt if not x['correct']]
print('(1) G2c 60K: n', len(pt), 'solved', sum(x['correct'] for x in pt), '| wrong', len(w))
print('    wrong & cap-hit & no full-size write:', sum(x['mode'] != 'natural' and x['n_full_writes'] == 0 for x in w),
      '| of which >=600 cells:', sum(x['mode'] != 'natural' and x['n_full_writes'] == 0 and x['gold_cells'] >= 600 for x in w))
print('    natural-finish wrong (only place a post-hoc program could fix a transcription slip):', sum(x['mode'] == 'natural' for x in w))
for lo, hi in ((0, 600), (600, 10**6)):
    s = [x for x in pt if lo <= x['gold_cells'] < hi]; print(f'    cells [{lo},{hi}): {sum(x["correct"] for x in s)}/{len(s)}')
g2 = [json.loads(l) for l in open(B + 'work_2026-10-07/qwen38/g2_results/g2.jsonl')]
for big in (False, True):
    s = [r for r in g2 if (cells(r['key']) >= 600) == big]
    print(f'(2) G2 45K {">=600" if big else "<600"} cells: {sum(r["correct"] for r in s)}/{len(s)}')
ext = [('pivotools GPT-OSS-120B', 6.11, .23, 26.38, .47), ('pivotools MiniMax M2.1', 3.06, .22, 10.56, 1.27),
       ('pivotools GPT-5.2 xhigh (120)', 53.33, 2.05, 68.33, 5.22), ('arcgentica Opus 4.6 high', 79.03, 3.81, 85.28, 6.94),
       ('arcgentica GPT-5.2 xhigh', 59.81, 2.05, 70.27, 5.03), ('arcgentica Opus 4.5', 28.15, 1.37, 49.58, 10.40)]
rs = []
for n, a, ca, b, cb in ext:
    r = (b / cb) / (a / ca); rs.append(r); print(f'(3) {n:30s} base {a:5.1f}% -> code {b:5.1f}% | cost x{cb / ca:4.2f} | solves per $ x{r:4.2f}')
print(f'    median solves-per-cost multiplier {st.median(rs):.2f} (Qwen3.8 xhigh direct = 38.8/42.4%, i.e. in the band of models that LOSE per cost)')
random.seed(0)
def draw(n, m, rho):
    a = m * (1 / rho - 1); b = (1 - m) * (1 / rho - 1); return [random.betavariate(a, b) for _ in range(n)]
def gate(n, m_base_true, e, thr, base_obs_sd, N=20000):
    hit = 0
    for _ in range(N):
        p = draw(n, m_base_true, 0.40)
        fresh = sum(random.random() < min(0.95, pi * e) for pi in p)
        base_err = random.gauss(0, base_obs_sd)   # the reference number is itself one draw / a model value
        if fresh - base_err >= thr: hit += 1
    return hit / N
for lab, n, m, thr, bsd in (('49 low-vote vs modelled 23', 49, 23 / 49, 28, 3.7), ('98 G2 vs measured 26', 98, 26 / 98, 32, 3.4)):
    print(f'(4) gate {lab}, pass if >= {thr}: P(pass|e=1.00) {gate(n, m, 1.0, thr, bsd):.2f}  P(pass|e=1.24) {gate(n, m, 1.24, thr, bsd):.2f}  P(pass|e=1.5) {gate(n, m, 1.5, thr, bsd):.2f}')
dec_rate, pre_rate = 341.0, 2000.0
for turns, Lavg in ((5, 20000), (10, 25000), (20, 27000)):
    dec = 50000 / dec_rate; pre = turns * Lavg / pre_rate
    print(f'(5) REPL {turns:2d} turns, mean ctx {Lavg}: engine-s per output {dec + pre:5.0f} vs direct {dec:4.0f} -> cost x{(dec + pre) / dec:.2f} (no prefix cache)')
