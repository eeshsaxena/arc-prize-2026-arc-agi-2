"""C2 skeptic: what NVARC reached grid-byte share would make 495,708 B consistent with ZERO Qwen output?"""
import json, sys
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
import model_v4h as M
sol = json.load(open(M.B + 'hybrid/rehearsal/ev2_sol.json'))
gb = {f'{t}_{i}': len(json.dumps(g)) for t in sol for i, g in enumerate(sol[t])}
tot = sum(gb.values())
V2, HY = 787413, 495708
ovh = 2 * len(json.dumps({t: [{"attempt_1": [[0]], "attempt_2": [[0]]} for _ in sol[t]] for t in sol}))
need = (HY - ovh) / (V2 - ovh)
print(f'share needed for a no-Qwen file of {HY} B: {need:.3f}')
for g in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
    tm = M.time_frac_map(g)
    for T in (330, 345):
        f = (T - 5) / 640
        sh = sum(gb[o['k']] for o in M.OUT if tm[o['t']] <= f + 1e-9) / tot
        print(f'gamma {g:.1f} T {T}: reached task-frac {sum(1 for t in tm if tm[t] <= f+1e-9)/len(tm):.2f}, grid-byte share {sh:.3f}')
