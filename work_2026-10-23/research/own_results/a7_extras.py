"""Extras: routed-output task weights, byte-size forensic of the hybrid submission, 10-07 T_switch check."""
import json, sys
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
import model_v4h as M

sol = json.load(open(M.B + 'hybrid/rehearsal/ev2_sol.json'))
gb = {f'{t}_{i}': len(json.dumps(g)) for t in sol for i, g in enumerate(sol[t])}
tm = M.time_frac_map(0.8)
f = (330 - 5) / 640
reached = {o['k']: tm[o['t']] <= f + 1e-9 for o in M.OUT}
t0 = [o for o in M.OUT if reached[o['k']] and 1 <= o['v'] < 4]
t1r = [o for o in M.OUT if reached[o['k']] and o['v'] == 0]
t1u = [o for o in M.OUT if not reached[o['k']]]
allw = sum(o['w'] for o in M.OUT) / len(M.OUT)
for name, s in [('tier0 low-vote', t0), ('tier1 reached no-cand', t1r), ('tier1 unreached', t1u)]:
    print(f'{name:24s} n {len(s):3d}  mean task-weight {sum(o["w"] for o in s) / max(1, len(s)):.2f} (all outputs {allw:.2f})  '
          f'mean solution bytes {sum(gb[o["k"]] for o in s) / max(1, len(s)):.0f}')
# byte forensic: v2 hidden file = 787,413 B; hybrid = 495,708 B (Kaggle API total_bytes)
V2, HY = 787413, 495708
ovh = 2 * len(json.dumps({t: [{"attempt_1": [[0]], "attempt_2": [[0]]} for _ in sol[t]] for t in sol}))
tot = sum(gb.values())
share_reached = sum(gb[k] for k in gb if reached[k]) / tot
nv_bytes = (V2 - ovh) * share_reached
print(f'placeholder overhead (240 tasks) ~{ovh} B; reached share of grid bytes {share_reached:.2f} -> NVARC part ~{nv_bytes:.0f} B')
# Qwen-filled attempt_1 for no-candidate outputs (shortest prompt first): bytes per filled output
q = sorted(t1r + t1u, key=lambda o: o['pl'])
for nfill_half in (13, 25, 37, 50):
    b = sum(gb[o['k']] for o in q[:nfill_half])
    pred = ovh + nv_bytes + 2 * b  # x2: both hidden halves
    print(f'Qwen fills attempt_1 of {nfill_half:2d} no-candidate outputs per half -> predicted file {pred:.0f} B (actual {HY})')
for share in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
    print(f'if NVARC reached grid-byte share were {share:.2f}: NVARC part {ovh + (V2 - ovh) * share:.0f} B, room for Qwen grids {HY - ovh - (V2 - ovh) * share:.0f} B')
print('=== 10-07-style assumptions (R=0.5 out/min ~ 360 tok/s at 43K, gamma 1, no blank adj, rates .33/.18): T_switch sweep ===')
for T in (300, 330, 360, 390, 420):
    r = M.run(T_switch=T, R=360, gamma=1.0, blank_solve=0.0, p0=0.33, p1=0.18, p_unr=0.18, handoff=10, drain=5)
    print(T, r['E'], r['nv_pts'], r['q_pts'])
