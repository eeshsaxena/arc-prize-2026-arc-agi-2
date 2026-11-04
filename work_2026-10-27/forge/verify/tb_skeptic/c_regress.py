"""tb_skeptic: re-derive c = decode tokens displaced per prefilled token from vLLM server logs (10-s logger rows).
OLS gen_tps ~ b0 + b1*running + b2*KV% + (-c)*prompt_tps on rows with running >= R_MIN and waiting == 0 (so the
prompt tokens are mid-run re-prefills / new prompts, not the cold-start wave). Read-only inputs."""
import re, sys
import numpy as np
B = "C:/Users/eeshs/Downloads/arc-prize-2026/"
LOGS = {
    "EXP-T (real caps 61,440, C24)": B + "work_2026-10-27/exp_t_kaggle/out/expt/vllm_server.log",
    "v7 commit": B + "work_2026-10-23/v4b_v7_commit/vllm_server.log",
    "v6 commit": B + "work_2026-10-23/v4b_v6_commit/vllm_server.log",
    "v5 commit": B + "work_2026-10-23/v4b_v5_commit/vllm_server.log",
}
pat = re.compile(r"prompt throughput: ([\d.]+).*?generation throughput: ([\d.]+).*?Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%")
for name, p in LOGS.items():
    rows = []
    for l in open(p, encoding="utf-8", errors="replace"):
        m = pat.search(l)
        if m:
            rows.append(tuple(float(x) for x in m.groups()))
    rows = np.array(rows)
    for rmin in (16, 20):
        sel = rows[(rows[:, 2] >= rmin)]
        sel = sel[sel[:, 1] > 20]    # engine actually decoding
        if len(sel) < 10:
            print(f"{name:32s} R>={rmin}: n {len(sel)} (too few)"); continue
        X = np.column_stack([np.ones(len(sel)), sel[:, 2], sel[:, 4], sel[:, 0]])
        coef, *_ = np.linalg.lstsq(X, sel[:, 1], rcond=None)
        res = sel[:, 1] - X @ coef
        s2 = res @ res / (len(sel) - 4)
        se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
        pf = sel[:, 0] > 200
        print(f"{name:32s} R>={rmin}: n {len(sel):4d} (prefill rows {pf.sum():3d}); c = {-coef[3]:.3f} +- {se[3]:.3f}; "
              f"gen@no-prefill mean {sel[~pf,1].mean() if (~pf).any() else float('nan'):6.1f}; mean prompt tok/s in prefill rows "
              f"{sel[pf,0].mean() if pf.any() else 0:7.1f}")
