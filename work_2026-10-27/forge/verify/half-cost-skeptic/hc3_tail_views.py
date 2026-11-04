import sys, io, contextlib, math
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/verify/half-cost-skeptic')
with contextlib.redirect_stdout(io.StringIO()):
    import hc2_kaggle_view_thinning as H
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/adv_tswitch')
with contextlib.redirect_stdout(io.StringIO()):
    import model_kaggle_labels as K, model_v4h as M
tm = K.kaggle_tm(M.order); f = (420 - 5) / 640
for name, sel in (('reached at T420', lambda t: tm[t] <= f), ('tail (unreached at T420)', lambda t: tm[t] > f)):
    ks = [k for k in H.KG if sel(k.split('_')[0])]
    W = sum(H.w(k) for k in ks)
    q = sum(H.w(k) * H.ind(len(H.views.get(k, ()))) for k in ks) / W if W else float('nan')
    print(f'{name}: kgmon-solved outputs {len(ks)} task-weight {W:.2f}; correct views {sorted(len(H.views.get(k, ())) for k in ks)}; coverage q (indep 8-view) {q:.3f}')
