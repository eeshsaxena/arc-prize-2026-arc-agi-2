"""How many cand (votes 1-2) outputs per run are ahead of the no-candidate tier in tb3's REALQ queue (= tb3's routed_at(420)),
vs tb3's admitted counts (REALQ v7 109.5, +PC 117.7, +PC+sw6/ad10/f1.0 123.8; tb3_qwen_phase_sim_realq_output.txt)."""
import sys
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/adv_tswitch')
import model_v4h as _M, model_kaggle_labels as _K
tm = _K.kaggle_tm(_M.order)
for T in (420,):
    f = (T - 5) / 640
    cand = nocand = 0
    for o in _M.OUT:
        r = tm[o['t']] <= f + 1e-9
        v = o['v'] if r else 0
        if v < 3:
            if v > 0: cand += 1
            else: nocand += 1
    print(f'T{T}: per half cand {cand}, no-cand {nocand}; per run cand {2*cand}, no-cand {2*nocand}')
    for name, adm in (('v7', 109.5), ('+PC', 117.7), ('+PC+sw6/ad10/f1.0', 123.8), ('x1.25 v7', 125.0), ('x1.25 +PC', 140.7)):
        print(f'   {name:20s} admitted {adm:6.1f} -> no-cand admitted per run {max(0, adm - 2*cand):5.1f} = per half {max(0, adm - 2*cand)/2:4.1f}')
