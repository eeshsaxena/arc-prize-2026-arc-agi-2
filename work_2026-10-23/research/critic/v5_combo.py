import sys
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
from model_v4h import run
base = run()
print('base T330 45K rv4', base)
cfgs = {
 'T420 true60K rv4': dict(T_switch=420, rate_mult=1.38, tok_mult=1.27, R=347, route_votes=4),
 'T420 true60K rv3': dict(T_switch=420, rate_mult=1.38, tok_mult=1.27, R=347, route_votes=3),
 'T420 45K rv4': dict(T_switch=420, route_votes=4),
 'T420 45K rv3': dict(T_switch=420, route_votes=3),
 'T330 true60K rv4': dict(T_switch=330, rate_mult=1.38, tok_mult=1.27, R=347),
 'T330 true60K rv3': dict(T_switch=330, rate_mult=1.38, tok_mult=1.27, R=347, route_votes=3),
 'T420 true60K pess rv3': dict(T_switch=420, rate_mult=1.15, tok_mult=1.27, R=347, route_votes=3),
 'T420 true60K pess rv4': dict(T_switch=420, rate_mult=1.15, tok_mult=1.27, R=347, route_votes=4),
 'T330 45K rv3': dict(route_votes=3),
 # flat-per-token variant: rate gain only matches token cost (G2c solves/M flat), throughput -10%
 'T420 cap-flat rv3': dict(T_switch=420, rate_mult=1.27, tok_mult=1.27, R=347, route_votes=3),
 'T330 cap-flat rv4': dict(T_switch=330, rate_mult=1.27, tok_mult=1.27, R=347, route_votes=4),
}
for n, kw in cfgs.items():
    r = run(**kw)
    print(f'{n:24s} E {r["E"]:.2f}  dE {r["E"]-base["E"]:+.2f} (x0.6 {0.6*(r["E"]-base["E"]):+.2f})  N_hidden {r["N_hidden"]}  Nh/half {r["N_hidden"]/2:.0f}  lowvote/half {r["half_tier0"]}  q {r["q_pts"]}')
