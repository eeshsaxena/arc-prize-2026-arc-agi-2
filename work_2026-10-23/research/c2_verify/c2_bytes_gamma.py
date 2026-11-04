"""Bytes-implied Qwen attempt_1 fills per half vs model-predicted fills, as a function of gamma (task time ~ proxy^gamma)."""
import json, sys
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
import model_v4h as M
sol = json.load(open(M.B + 'hybrid/rehearsal/ev2_sol.json'))
gb = {f'{t}_{i}': len(json.dumps(g)) for t in sol for i, g in enumerate(sol[t])}
tot = sum(gb.values()); V2, HY = 787413, 495708
ovh = 2 * len(json.dumps({t: [{"attempt_1": [[0]], "attempt_2": [[0]]} for _ in sol[t]] for t in sol}))
for gamma in (0.6, 0.8, 1.0, 1.2):
    tm = M.time_frac_map(gamma); f = (330 - 5) / 640
    reached = {o['k']: tm[o['t']] <= f + 1e-9 for o in M.OUT}
    share = sum(gb[k] for k in gb if reached[k]) / tot
    nv_b = (V2 - ovh) * share
    room = HY - ovh - nv_b
    nocand = sorted([o for o in M.OUT if (not reached[o['k']]) or (reached[o['k']] and o['v'] == 0)], key=lambda o: o['pl'])
    tier0 = [o for o in M.OUT if reached[o['k']] and 1 <= o['v'] < 4]
    c = 0; n = 0
    for o in nocand:
        if 2 * (c + gb[o['k']]) > room: break
        c += gb[o['k']]; n += 1
    r = M.run(gamma=gamma)
    model_fill = max(0, r['N_hidden'] / 2 + 12 - len(tier0))
    print(f'gamma {gamma}: reached byte share {share:.3f}, room for Qwen grids {room:7.0f} B -> bytes imply ~{n} no-cand attempt_1 fills/half '
          f'(of {len(nocand)}); model predicts ~{model_fill:.0f}/half (N/2 {r["N_hidden"]/2:.0f} + 12 swept - tier0 {len(tier0)}); '
          f'both-[[0]] outputs/half ~{len(nocand)-n} (x2 = {2*(len(nocand)-n)}); model E {r["E"]}')
