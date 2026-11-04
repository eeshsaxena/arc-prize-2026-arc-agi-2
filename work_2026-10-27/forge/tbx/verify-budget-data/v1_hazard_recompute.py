"""verify-budget-data v1: independent recompute of the >61,440 continuation-rate evidence (DATA lens).

Re-derives from the raw files (not from tbx1 code):
  work_2026-10-27/gold_rental/kit/g2c_traces.jsonl (48; md5 identical to work_2026-10-07/qwen38/g2c_results/g2c_traces.jsonl,
      the file the g2c replays were made from), work_2026-10-07/qwen38/g2c_results/g2c_replay.jsonl,
  work_2026-10-27/meas1/holdout_traces.jsonl (56), work_2026-10-27/meas1/holdout_replay.jsonl.
Checks:
  A  per-4K-bin correct-natural-finish hazard from 40,960 (trace bootstrap AND task-cluster bootstrap)
  B  V(c) = right at cap c (natural close <= c, else the commit at c); net rate between checkpoints, all units and the
     61K-SURVIVOR units only (the population a budget extension acts on)
  C  commit-right probability vs cut on the fixed 61K-capped set: trend slope by OLS over ALL checkpoints (per-set
     intercepts), vs the last-window difference that tbx1 uses; permutation test of the 61K jump
  D  window-sensitivity of R_REF: drop the 61K checkpoint (G2c 41->55K), use all adjacent steps, etc.
Run: python v1_hazard_recompute.py > v1_hazard_recompute_output.txt
"""
import json, random, statistics as st
from collections import defaultdict

R = 'C:/Users/eeshs/Downloads/arc-prize-2026/'
FILES = {'G2c': (R + 'work_2026-10-27/gold_rental/kit/g2c_traces.jsonl', R + 'work_2026-10-07/qwen38/g2c_results/g2c_replay.jsonl'),
         'HOLD': (R + 'work_2026-10-27/meas1/holdout_traces.jsonl', R + 'work_2026-10-27/meas1/holdout_replay.jsonl')}
CAP = 61440
T = []
for s, (tp, rp) in FILES.items():
    rep = defaultdict(dict)
    for l in open(rp):
        r = json.loads(l)
        rep[r['key']][r['cap']] = r
    for l in open(tp, encoding='utf-8'):
        r = json.loads(l)
        nat = r['mode'] == 'natural'
        T.append(dict(set=s, key=r['key'], task=r['key'].rsplit('_', 1)[0], nat=nat, ok=bool(r['correct']), n1=r['stage1_tokens'],
                      cap=r['cap'], n2=(r.get('stage2_tokens') or 0), rep=rep[r['key']]))
CK = {'G2c': [24576, 32768, 40960, 49152, 55296], 'HOLD': [32768, 45056]}
print(f"traces {len(T)}; natural {sum(t['nat'] for t in T)} (right {sum(t['nat'] and t['ok'] for t in T)}); "
      f"capped {sum(not t['nat'] for t in T)} (right {sum((not t['nat']) and t['ok'] for t in T)}); tasks {len({t['task'] for t in T})}")


def V(t, c):
    """(right, tokens incl. answer) at cap c, or None if not observed."""
    if t['nat'] and t['n1'] <= c:
        return int(t['ok']), t['n1']
    if c >= t['cap']:
        return int(t['ok']), t['n1'] + t['n2']
    r = t['rep'].get(c)
    if r is None or r['kind'] != 'replay':
        return None
    return int(r['correct']), r['tokens']


def boots(L, fn, B=3000, seed=7, cluster=False):
    rng = random.Random(seed)
    if cluster:
        g = defaultdict(list)
        for t in L:
            g[t['task']].append(t)
        G = list(g.values())
        out = []
        for _ in range(B):
            S = []
            for _ in G:
                S.extend(rng.choice(G))
            out.append(fn(S))
    else:
        out = [fn([rng.choice(L) for _ in L]) for _ in range(B)]
    out.sort()
    q = lambda p: out[int(p * (B - 1))]
    return q(0.05), q(0.5), q(0.95)


# ---------------------------------------------------------------- A
def hz(L, a, b):
    alive = [t for t in L if (t['nat'] and t['n1'] > a) or ((not t['nat']) and t['cap'] > a)]
    tok = sum(min(t['n1'], b) - a for t in alive)
    cor = sum(1 for t in alive if t['nat'] and t['ok'] and t['n1'] <= b)
    fin = sum(1 for t in alive if t['nat'] and t['n1'] <= b)
    return len(alive), fin, cor, tok


print("\n== A. correct natural finishes per 1M alive tokens (90% CI: trace bootstrap | task-cluster bootstrap)")
E = [40960, 45056, 49152, 53248, 57344, 61440]
for a, b in list(zip(E, E[1:])) + [(45056, 61440), (40960, 61440), (24576, 40960)]:
    n, f, c, tok = hz(T, a, b)
    fn = lambda L: 1e6 * hz(L, a, b)[2] / max(1, hz(L, a, b)[3])
    lo, md, hi = boots(T, fn)
    clo, cmd, chi = boots(T, fn, cluster=True)
    print(f"   {a:6d}-{b:<6d} alive {n:3d} finish {f:2d} right {c:2d} tok {tok / 1e6:.3f}M -> {1e6 * c / tok:5.2f}/1M  "
          f"[{lo:5.2f},{hi:5.2f}] | cluster [{clo:5.2f},{chi:5.2f}]")


# ---------------------------------------------------------------- B
def net(L, pairs, only_survivors=False):
    dv = dt = n = 0
    for t in L:
        if only_survivors and t['nat']:
            continue
        for c1, c2 in pairs.get(t['set'], ()):
            a1, a2 = V(t, c1), V(t, c2)
            if a1 is None or a2 is None:
                continue
            dv += a2[0] - a1[0]; dt += a2[1] - a1[1]; n += 1
    return dv, dt, n


def show(name, pairs, surv=False):
    dv, dt, n = net(T, pairs, surv)
    fn = lambda L: 1e6 * net(L, pairs, surv)[0] / max(1, net(L, pairs, surv)[1])
    lo, md, hi = boots(T, fn)
    clo, cmd, chi = boots(T, fn, cluster=True)
    print(f"   {name:58s} units {n:3d} dV {dv:+3d} dTok {dt / 1e6:.3f}M -> {1e6 * dv / max(1, dt):5.2f}/1M  90% [{lo:5.2f},{hi:5.2f}]"
          f" | cluster [{clo:5.2f},{chi:5.2f}]")
    return 1e6 * dv / max(1, dt)


print("\n== B. net marginal value rate dV/dTok (V = right at cap); all alive units vs 61K-survivor units only")
LATE = {'G2c': [(49152, 61440)], 'HOLD': [(45056, 61440)]}
ADJ41 = {'G2c': [(40960, 49152), (49152, 55296), (55296, 61440)], 'HOLD': [(45056, 61440)]}
NO61 = {'G2c': [(40960, 49152), (49152, 55296)]}
EARLY = {'G2c': [(24576, 32768), (32768, 40960)], 'HOLD': [(32768, 45056)]}
r_late = show('late window (tbx1 R_REF def), all alive at c1', LATE)
show('late window, 61K survivors only', LATE, True)
show('adjacent steps >= 40,960, all', ADJ41)
show('adjacent steps >= 40,960, survivors only', ADJ41, True)
show('G2c 41->55K (no 61K checkpoint), all', NO61)
show('G2c 41->55K (no 61K checkpoint), survivors only', NO61, True)
show('early 25->45K, all', EARLY)
show('early 25->45K, survivors only', EARLY, True)

# ---------------------------------------------------------------- C
print("\n== C. commit-right probability vs cut on the fixed 61K-capped set (the population an extension acts on)")
CS = [t for t in T if not t['nat'] and t['cap'] == CAP]
print(f"   capped set at full 61,440: {len(CS)} (G2c {sum(t['set'] == 'G2c' for t in CS)}, HOLD {sum(t['set'] == 'HOLD' for t in CS)})")


def points(L):
    P = []
    for t in L:
        for c in CK[t['set']] + [CAP]:
            v = V(t, c)
            if v is not None:
                P.append((t['set'], c, v[0]))
    return P


def slope(L):
    """OLS slope of right ~ cut with a per-set intercept, in solves per trace per 1M tokens."""
    P = points(L)
    num = den = 0.0
    for s in ('G2c', 'HOLD'):
        Q = [(c, y) for ss, c, y in P if ss == s]
        if len(Q) < 2:
            continue
        mx = st.mean(c for c, _ in Q); my = st.mean(y for _, y in Q)
        num += sum((c - mx) * (y - my) for c, y in Q); den += sum((c - mx) ** 2 for c, _ in Q)
    return 1e6 * num / den if den else 0.0


def lastdiff(L):
    """tbx1-style: (right at 61,440 - right at the last checkpoint) / tokens, per trace-token"""
    dv = dt = 0
    for t in L:
        c1 = CK[t['set']][-1]
        a1, a2 = V(t, c1), V(t, CAP)
        if a1 is None or a2 is None:
            continue
        dv += a2[0] - a1[0]; dt += a2[1] - a1[1]
    return 1e6 * dv / max(1, dt)


for s in ('G2c', 'HOLD'):
    L = [t for t in CS if t['set'] == s]
    row = []
    for c in CK[s] + [CAP]:
        v = [V(t, c) for t in L]; v = [x for x in v if x]
        row.append(f"{c // 1024}K {sum(x[0] for x in v)}/{len(v)}")
    print(f"   {s:4s}: " + "  ".join(row))
lo, md, hi = boots(CS, slope)
clo, cmd, chi = boots(CS, slope, cluster=True)
print(f"   OLS trend over ALL checkpoints (per-set intercepts): {slope(CS):+.2f} per trace per 1M tokens, 90% [{lo:+.2f},{hi:+.2f}] | cluster [{clo:+.2f},{chi:+.2f}]")
lo, md, hi = boots(CS, lastdiff)
print(f"   last-window difference (tbx1 style, survivors):      {lastdiff(CS):+.2f}/1M, 90% [{lo:+.2f},{hi:+.2f}]")
s_wo = slope([dict(t, rep=t['rep']) for t in CS])
# trend without the 61K point: does progress show BEFORE the cap?
def slope_pre(L):
    P = [(s, c, y) for s, c, y in points(L) if c < CAP]
    num = den = 0.0
    for s in ('G2c', 'HOLD'):
        Q = [(c, y) for ss, c, y in P if ss == s]
        if len(Q) < 2:
            continue
        mx = st.mean(c for c, _ in Q); my = st.mean(y for _, y in Q)
        num += sum((c - mx) * (y - my) for c, y in Q); den += sum((c - mx) ** 2 for c, _ in Q)
    return 1e6 * num / den if den else 0.0
lo, md, hi = boots(CS, slope_pre)
print(f"   OLS trend EXCLUDING the 61K checkpoint:               {slope_pre(CS):+.2f}/1M, 90% [{lo:+.2f},{hi:+.2f}]")
# permutation test of the jump: within each trace, is the 61K value exchangeable with its earlier checkpoints?
rng = random.Random(3)
obs = sum(V(t, CAP)[0] for t in CS) - sum(V(t, CK[t['set']][-1])[0] for t in CS if V(t, CK[t['set']][-1]))
cnt = 0; NP = 20000
for _ in range(NP):
    d = 0
    for t in CS:
        vals = [V(t, c)[0] for c in CK[t['set']] + [CAP] if V(t, c)]
        rng.shuffle(vals)
        d += vals[-1] - vals[-2]
    cnt += d >= obs
print(f"   jump (61K right - last-checkpoint right) = {obs:+d}; within-trace permutation p = {cnt / NP:.4f} "
      f"(H0: the 61K commit is exchangeable with the trace's earlier commits)")
base_rate = st.mean(V(t, c)[0] for t in CS for c in CK[t['set']] if V(t, c))
print(f"   pre-61K commit-right rate on the capped set (all checkpoints pooled): {base_rate:.3f}; at 61,440: "
      f"{st.mean(V(t, CAP)[0] for t in CS):.3f}; pf in tb3/tbx2 = 0.07")

# ---------------------------------------------------------------- D
print("\n== D. survivor-specific continuation estimates to feed the simulator (per 1M extension tokens)")
print(f"   tbx1 R_REF (late window, all alive): {r_late:.2f}")
print("   the extension acts only on 61K survivors; the survivor-only late-window rate counts commit flips only; natural")
print("   closes in the extension add value only when they come from a trace whose commit was wrong, which tbx1 shows is")
print("   2 of 7 right natural closes in the late window. See v3 for the prior over the continuation rate.")
