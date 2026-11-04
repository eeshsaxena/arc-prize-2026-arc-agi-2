"""Smoothed NVARC window share: fit per-task solve weight vs cheap-first time fraction (logistic in mid-fraction),
integrate the fitted density over (f330, f420] relative to the total. Removes the luck of which tasks sit in the window."""
import math, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import nv_boot as NB
import numpy as np
order = sorted(NB.tasks, key=lambda t: NB.ew[t])
T = sum(NB.sec[t] for t in order); c = 0; mid = []
for t in order:
    mid.append((c + NB.sec[t] / 2) / T); c += NB.sec[t]
mid = np.array(mid)
f330, f420 = (330 - 5) / 640, (420 - 5) / 640
for name, lab in (('V100', NB.labV), ('Kaggle', NB.labK)):
    y = np.array([lab[t] for t in order])   # task-weight in [0,1]
    # logistic fit by IRLS on fractional outcomes, features [1, mid, mid^2]
    X = np.stack([np.ones_like(mid), mid, mid ** 2], 1)
    b = np.zeros(3)
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b)); W = p * (1 - p) + 1e-9
        b = b + np.linalg.solve(X.T @ (W[:, None] * X) + 1e-6 * np.eye(3), X.T @ (y - p))
    p = 1 / (1 + np.exp(-X @ b))
    inwin = (mid > f330) & (mid <= f420)
    # share of fitted solve weight in window: use task-level fitted p for tasks in window (by mid-point)
    share_fit = p[inwin].sum() / p.sum(); share_emp = y[inwin].sum() / y.sum()
    print(f'{name:6s} fitted rate early {p[:20].mean():.2f} window {p[inwin].mean():.2f} late {p[-20:].mean():.2f} | n window {inwin.sum()} '
          f'| share emp {share_emp:.3f} -> {28.98*share_emp:.2f} pts | share fitted {share_fit:.3f} -> {28.98*share_fit:.2f} pts')
