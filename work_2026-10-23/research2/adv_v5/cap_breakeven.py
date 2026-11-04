"""Break-even checks for the 60K-cap component at T420 (bm4 base params, alpha 0.728)."""
import os, sys
os.environ['BM4_QUIET'] = '1'
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/budget_math')
import bm4_designs as D
base45 = D.run(S=420, rv=3, sweep_margin=12)
print('T420 45K rv3 E', base45['E'], ' v3 E', D.run()['E'])
for rr in (0.95, 0.91, 0.85, 0.80, 0.75, 0.70):
    D.RREL[61440] = rr
    r = D.run(S=420, cap=61440, rv=3, sweep_margin=12)
    print(f'RREL60 {rr:.2f}: v5 E {r["E"]:.2f}  (vs T420-45K {r["E"]-base45["E"]:+.2f}, vs v3 {r["E"]-33.01:+.2f})  tokens {r["tokens_M"]}M covered/half {r["covered_half"]}')
D.RREL[61440] = 0.91
# cap multiplier sensitivity (45K-equivalent 9..12 of 48 on G2c)
for p45 in (9/48, 10.5/48, 12/48):
    D.CURVE[45056] = (p45, 42951)
    r = D.run(S=420, cap=61440, rv=3, sweep_margin=12); r45 = D.run(S=420, rv=3, sweep_margin=12); r3 = D.run()
    print(f'45K-equiv {p45*48:.1f}/48 (ratio {0.3125/p45:.2f}): v5 {r["E"]:.2f} T420-45K {r45["E"]:.2f} v3 {r3["E"]:.2f} | v5-v3 {r["E"]-r3["E"]:+.2f} (note: alpha not recalibrated)')
D.CURVE[45056] = (0.219, 42951)
# low tier 60K rate = G2c direct 8/21 instead of G2 x 1.43
D.P45['low'] = (8/21) / 1.43
r = D.run(S=420, cap=61440, rv=3, sweep_margin=12)
print('low-tier 60K rate = G2c direct 0.381 (not 0.467): v5 E', r['E'], ' vs v3 (unchanged 45K low rate) ', round(r['E'] - 33.01, 2))
