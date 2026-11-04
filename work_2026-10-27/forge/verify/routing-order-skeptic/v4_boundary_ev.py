"""Skeptic check 4: expected gain when the hidden-run boundary (admitted - cand tier per half, k) is uncertain.
gain(k) from the SMOOTH queue at fixed admissions (as in v3); k ~ round(Normal(k0, sd)), sd 7 ~ sqrt(55) for the
hidden cand-tier size; k0 = -1 (tb3 v7 baseline), +3 (tb3 + PC), +4 (faithful walk at bm4 x1.0)."""
import sys, io, contextlib, math, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stdout(io.StringIO()):
    import v3_operating_points as V
S, R7 = V.S, V.R7
ncand = V.ncand
G = {}
for lab, Q, o in (('V0W', V.qs, 'V0W'), ('V0W pure-w', V.qs_w, 'V0W'), ('V0WL', V.qs, 'V0WL'), ('V0WL no-long', V.qs_nl, 'V0WL')):
    for sf in (0.5, 0.35):
        for k in range(-25, 41):
            adm = ncand + k
            if adm <= 12 or adm > len(Q):
                G[(lab, sf, k)] = 0.0; continue
            Bv = V.budget_for_admitted(Q, V.ORD['v7'], adm); Bo = V.budget_for_admitted(Q, V.ORD[o], adm)
            G[(lab, sf, k)] = S.PTS * (V.walk(Q, V.ORD[o], Bo, sf=sf)[0] - V.walk(Q, V.ORD['v7'], Bv, sf=sf)[0])
phi = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
for k0 in (-1, 3, 4, 7):
    for sd in (0.01, 7):
        line = f'k0 {k0:+d} sd {sd:4.1f}:'
        for lab in ('V0W', 'V0W pure-w', 'V0WL', 'V0WL no-long'):
            for sf in (0.5, 0.35):
                ws = [(k, phi((k - k0) / sd)) for k in range(-25, 41)] if sd > 1 else [(k0, 1.0)]
                z = sum(w for _, w in ws)
                e = sum(G[(lab, sf, k)] * w for k, w in ws) / z
                line += f'  {lab} sf{sf}: {e:+.2f}'
        print(line)
