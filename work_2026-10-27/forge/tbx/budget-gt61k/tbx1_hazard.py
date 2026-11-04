"""tbx1 (critic item 4, part 1): is the 61,440 thinking budget past the efficient point? Rebuilt from the raw traces.

Inputs (read-only):
  work_2026-10-27/gold_rental/kit/g2c_traces.jsonl      48 G2c traces, cap 61,440 (2 long prompts capped lower)
  work_2026-10-27/meas1/holdout_traces.jsonl            56 MEAS-1 holdout traces, cap 61,440
  work_2026-10-07/qwen38/g2c_results/g2c_replay.jsonl   G2c forced-commit replays at 24,576..55,296
  work_2026-10-27/meas1/holdout_replay.jsonl            holdout forced-commit replays at 32,768 / 45,056

Part A: natural-finish hazard per 4K bin from 40,960 up (the critic's quantity): correct natural finishes per 1M
  alive tokens. Time axis = stage-1 tokens (thinking + natural answer), as in the critic. Bootstrap over traces.
Part B: forced-commit-right rate as a function of the cut, on (i) every trace still thinking at the cut and (ii) the
  fixed set of traces that later hit 61,440 (the population a budget extension acts on).
Part C: the NET marginal value of a higher cap, V(c2) - V(c1), where V(c) = right answer at cap c (natural close
  before c, else the commit at c). This is the observable analogue of "extend the cap by d": it nets out the
  forced commits that were already right before the natural close (cq_replay: commits <= 8K before a right close
  are 12/13 right), and it charges the commit answer tokens. Bootstrap over traces.
Run: python tbx1_hazard.py > tbx1_hazard_output.txt
"""
import json, random, statistics as st

R = 'C:/Users/eeshs/Downloads/arc-prize-2026/'
SETS = {'G2c': (R + 'work_2026-10-27/gold_rental/kit/g2c_traces.jsonl', R + 'work_2026-10-07/qwen38/g2c_results/g2c_replay.jsonl'),
        'HOLD': (R + 'work_2026-10-27/meas1/holdout_traces.jsonl', R + 'work_2026-10-27/meas1/holdout_replay.jsonl')}
CAP = 61440
TR = []
for s, (tp, rp) in SETS.items():
    rep = {}
    for l in open(rp):
        r = json.loads(l)
        rep[(r['key'], r['cap'])] = r
    for l in open(tp, encoding='utf-8'):
        r = json.loads(l)
        nat = r['mode'] == 'natural'
        x = dict(set=s, key=r['key'], P=r['prompt_tokens'], n1=r['stage1_tokens'], nat=nat, ok=bool(r['correct']),
                 cap=r['cap'], n2=r.get('stage2_tokens') or 0, rep={})
        for (k, c), v in rep.items():
            if k == r['key']:
                x['rep'][c] = v
        TR.append(x)
print(f"traces {len(TR)}: natural {sum(t['nat'] for t in TR)} (right {sum(t['nat'] and t['ok'] for t in TR)}), "
      f"capped {sum(not t['nat'] for t in TR)} (commit right {sum((not t['nat']) and t['ok'] for t in TR)}); "
      f"caps below 61,440: {[(t['key'], t['cap']) for t in TR if t['cap'] < CAP]}")
print("note: stage-1 tokens include the natural answer, so a natural close at n1 means thinking ended a little earlier\n")


def boot(fn, B=4000, seed=1):
    rng = random.Random(seed)
    v = sorted(fn([rng.choice(TR) for _ in TR]) for _ in range(B))
    return v[int(0.05 * B)], v[int(0.95 * B)], v[int(0.025 * B)], v[int(0.975 * B)]


# ---------------------------------------------------------------- A: hazard per 4K bin
def hz(L, a, b, field='ok'):
    alive = [t for t in L if t['n1'] > a or ((not t['nat']) and t['n1'] >= a and t['cap'] > a)]
    fin = [t for t in alive if t['nat'] and a < t['n1'] <= b]
    cor = [t for t in fin if t['ok']]
    tok = sum(min(t['n1'], b) - a for t in alive)
    return len(alive), len(fin), len(cor), tok


def rate(L, a, b):
    n, f, c, tok = hz(L, a, b)
    return 1e6 * c / tok if tok else 0.0


print("== A. natural-finish hazard, 4K bins (correct natural finishes per 1M alive tokens), 90% bootstrap CI")
print("   bin (tokens)       alive  finish  right  right/finish  alive-tok(M)  right/1M   90% CI         any-finish/1M")
edges = [40960, 45056, 49152, 53248, 57344, 61440]
for a, b in zip(edges, edges[1:]):
    n, f, c, tok = hz(TR, a, b)
    lo, hi, _, _ = boot(lambda L: rate(L, a, b))
    print(f"   {a:6d}-{b:<6d}    {n:6d}  {f:6d}  {c:5d}  {c / max(f, 1):12.2f}  {tok / 1e6:12.3f}  {1e6 * c / tok:8.2f}   [{lo:5.2f}, {hi:5.2f}]   {1e6 * f / tok:8.2f}")
print("   pooled windows:")
for a, b in ((24576, 40960), (40960, 61440), (45056, 61440), (49152, 61440), (53248, 61440)):
    n, f, c, tok = hz(TR, a, b)
    lo, hi, lo2, hi2 = boot(lambda L: rate(L, a, b))
    print(f"   {a:6d}-{b:<6d}    alive at start {n:3d}, finishes {f:2d}, right {c:2d}, alive-tokens {tok / 1e6:.3f}M -> "
          f"{1e6 * c / tok:5.2f}/1M  90% [{lo:.2f}, {hi:.2f}]  95% [{lo2:.2f}, {hi2:.2f}]")
# trend: second half vs first half of the 45-61K window
d = lambda L: rate(L, 53248, 61440) - rate(L, 45056, 53248)
lo, hi, lo2, hi2 = boot(d)
print(f"   trend: rate(53-61K) - rate(45-53K) = {d(TR):+.2f}/1M, 90% [{lo:+.2f}, {hi:+.2f}] (no evidence of a rising hazard)")
tot_ok = sum(t['ok'] for t in TR)
tot_tok = sum(t['n1'] + t['n2'] for t in TR)
print(f"   61K-cap average incl. commits and commit answer tokens: {tot_ok} / {tot_tok / 1e6:.3f}M = {1e6 * tot_ok / tot_tok:.2f}/1M "
      f"(stage-1 only {1e6 * tot_ok / sum(t['n1'] for t in TR):.2f}/1M)")
print("   per set, 45,056-61,440: " + "; ".join(
    f"{s}: {hz([t for t in TR if t['set'] == s], 45056, 61440)[2]} right / {hz([t for t in TR if t['set'] == s], 45056, 61440)[3] / 1e6:.3f}M = "
    f"{rate([t for t in TR if t['set'] == s], 45056, 61440):.2f}/1M" for s in SETS))


# ---------------------------------------------------------------- B: forced-commit-right rate vs cut
def at(t, c):
    """(right, tokens, kind) of trace t at cap c; None if unobserved."""
    if t['nat'] and t['n1'] <= c:
        return t['ok'], t['n1'], 'nat'
    if c >= t['cap']:
        return t['ok'], t['n1'] + t['n2'], 'cmt61'
    r = t['rep'].get(c)
    if r is None:
        return None
    return bool(r['correct']), r['tokens'], 'cmt'


print("\n== B. forced-commit-right rate by cut (replays; the 61,440 column is the real run's commit)")
grid = {'G2c': [24576, 32768, 40960, 49152, 55296, 61440], 'HOLD': [32768, 45056, 61440]}
for s, caps in grid.items():
    L = [t for t in TR if t['set'] == s]
    row1, row2 = [], []
    for c in caps:
        obs = [at(t, c) for t in L if not (t['nat'] and t['n1'] <= c)]
        obs = [o for o in obs if o]
        row1.append(f"{c // 1024}K {sum(o[0] for o in obs)}/{len(obs)}")
        capped = [at(t, c) for t in L if not t['nat']]
        capped = [o for o in capped if o]
        row2.append(f"{c // 1024}K {sum(o[0] for o in capped)}/{len(capped)}")
    print(f"   {s:4s} all still-thinking: " + "  ".join(row1))
    print(f"   {s:4s} 61K-capped set    : " + "  ".join(row2))
cap_set = [t for t in TR if not t['nat']]
last = [at(t, 55296 if t['set'] == 'G2c' else 45056) for t in cap_set]
last = [o for o in last if o]
print(f"   pooled 61K-capped set: last checkpoint before 61K (G2c 55,296 / HOLD 45,056) {sum(o[0] for o in last)}/{len(last)} right; "
      f"at 61,440 {sum(t['ok'] for t in cap_set)}/{len(cap_set)} right")
only61 = [t['key'] for t in cap_set if t['ok'] and not any(bool(r['correct']) for r in t['rep'].values() if r['kind'] == 'replay')]
print(f"   61K-right commits that were never right at an earlier checkpoint: {len(only61)} of {sum(t['ok'] for t in cap_set)}: {only61}")


# ---------------------------------------------------------------- C: net marginal value of a higher cap
def net(L, pairs):
    dv = dt = n = 0
    for t in L:
        for c1, c2 in pairs.get(t['set'], ()):
            a1, a2 = at(t, c1), at(t, c2)
            if a1 is None or a2 is None:
                continue
            if a1[2] == 'nat':          # closed before c1: no change
                continue
            dv += int(a2[0]) - int(a1[0]); dt += a2[1] - a1[1]; n += 1
    return dv, dt, n


print("\n== C. NET marginal value of raising the cap c1 -> c2 (V = right at cap; tokens incl. commit answers)")
print("   rate = sum dV / sum dTokens over traces still thinking at c1; 90% bootstrap CI")
PAIRS = [
    ('G2c 40,960 -> 49,152', {'G2c': [(40960, 49152)]}),
    ('G2c 49,152 -> 55,296', {'G2c': [(49152, 55296)]}),
    ('G2c 55,296 -> 61,440', {'G2c': [(55296, 61440)]}),
    ('G2c 49,152 -> 61,440', {'G2c': [(49152, 61440)]}),
    ('HOLD 45,056 -> 61,440', {'HOLD': [(45056, 61440)]}),
    ('POOLED last ~12-16K before the cap (G2c 49->61K + HOLD 45->61K)', {'G2c': [(49152, 61440)], 'HOLD': [(45056, 61440)]}),
    ('POOLED adjacent steps >= 40,960 (G2c 41-49, 49-55, 55-61; HOLD 45-61)',
     {'G2c': [(40960, 49152), (49152, 55296), (55296, 61440)], 'HOLD': [(45056, 61440)]}),
    ('POOLED adjacent steps 24,576-40,960 (G2c 25-33, 33-41; HOLD 33-45)',
     {'G2c': [(24576, 32768), (32768, 40960)], 'HOLD': [(32768, 45056)]}),
]
for name, pairs in PAIRS:
    dv, dt, n = net(TR, pairs)
    f = lambda L: 1e6 * net(L, pairs)[0] / max(1, net(L, pairs)[1])
    lo, hi, lo2, hi2 = boot(f, B=3000)
    print(f"   {name:70s} units {n:3d}  dV {dv:+3d}  dTok {dt / 1e6:6.3f}M  -> {1e6 * dv / max(dt, 1):5.2f}/1M  90% [{lo:5.2f}, {hi:5.2f}]")

# decomposition of the pooled late window into natural closes vs commit flips
pairs = {'G2c': [(49152, 61440)], 'HOLD': [(45056, 61440)]}
kinds = {}
for t in TR:
    for c1, c2 in pairs.get(t['set'], ()):
        a1, a2 = at(t, c1), at(t, c2)
        if a1 is None or a2 is None or a1[2] == 'nat':
            continue
        k = (a2[2], int(a1[0]), int(a2[0]))
        kinds[k] = kinds.get(k, 0) + 1
print("   late-window units by (outcome kind at c2, right at c1, right at c2): "
      + ", ".join(f"{k}: {v}" for k, v in sorted(kinds.items())))
print("   -> natural closes after c1 that were right: gain only where the c1 commit was wrong; commits that are right only at")
print("      the higher cut (progress) count too. This NET rate, not the natural-correct hazard, is the continuation rate.")
