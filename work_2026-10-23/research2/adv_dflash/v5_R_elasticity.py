import sys
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
from model_v4h import run
# v5 = T420 + true 60K (rate x1.38 tok x1.27, R 347) + rv3 ; pessimistic rate x1.15
for label, kw in [('v5 central', dict(T_switch=420, rate_mult=1.38, tok_mult=1.27, route_votes=3)),
                  ('v5 pess', dict(T_switch=420, rate_mult=1.15, tok_mult=1.27, route_votes=3))]:
    base = run(R=347, **kw)['E']
    print(label, 'R347 E', round(base, 2))
    for mult in [0.80, 0.85, 0.90, 0.95, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.40]:
        e = run(R=347*mult, **kw)['E']
        print(f'   R x{mult:.2f} ({347*mult:.0f}) E {e:.2f} dE raw {e-base:+.2f} shrunk x0.6 {0.6*(e-base):+.2f}')
