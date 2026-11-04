"""Skeptic check of lever nvarc-rows8-dfs.

turbo_dfs (v7 cell 5, lines 112-188) is a lockstep recursive DFS: at every node each row pops its next-best candidate,
one model call serves all rows, rows with no candidate ride along as PAD.  Merging two 4-row batches (A,D or B,C)
into one 8-row batch therefore shares only the part of the two zipped trees that sits at the SAME recursion node:
the greedy spine (all rows' best child, depth 0..L) plus branch points that coincide in depth.  Branch tails of
different geometries (id/rot180 vs the two flips) start at different token depths, so they do not share calls.

Model per output: separate cost = c4 * (calls_A + calls_D);  merged = c8 * (calls_A + calls_D - L),
L = spine length = ntok(solution) (upper bound on the shared part).  calls = DFS seconds / c4.
=> task ratio = (c8/c4) * (1 - c4 * Lspine_saved / D), Lspine_saved = 2 * L per output (two merged pairs per output).

Also anchors the model on the timestamped v7 commit log batches of 36a08778 (8 batches)."""
import json, sys
sys.stdout.reconfigure(encoding="utf-8")
B = "C:/Users/eeshs/Downloads/arc-prize-2026/"
F = B + "work_2026-10-27/forge/nvarc-stage/"
so = json.load(open(B + "work_2026-10-27/quant/kit/arc-agi_evaluation2_solutions.json"))
rows = json.load(open(F + "n3_rows.json"))  # cheap-first order, Kaggle full-cost eval2 per-task seconds
TOT = sum(r["total"] for r in rows)


def ntok(g):
    return len(g) * (len(g[0]) + 1)


# ---- anchor: 36a08778 v7 commit, per-batch DFS seconds (decoding -> first scoring / next decoding), log lines 74-147
L0, L1 = 16 * 17, 30 * 31
bt = {"A0": 493.06 - 439.31, "B0": 561.02 - 502.49, "C0": 914.56 - 886.41, "D0": 971.99 - 919.10,
      "A1": 693.19 - 574.63, "B1": 851.34 - 707.15, "C1": 1215.91 - 985.53, "D1": 1375.89 - 1230.12 - 7.0}
print("36a08778 v7 per-batch DFS s:", {k: round(v, 1) for k, v in bt.items()}, "sum", round(sum(bt.values()), 1))
print(f"  C0 (confident transposes, L={L0}) -> {1000 * bt['C0'] / L0:.0f} ms per 4-row call incl. prefill = c4 anchor at ctx ~2.7K")
for c4 in (0.095, 0.100):
    for r in (1.0, 1.07, 1.15):
        sep = sum(bt.values())
        mer = 0.0
        for (a, d, L) in (("A0", "D0", L0), ("B0", "C0", L0), ("A1", "D1", L1), ("B1", "C1", L1)):
            calls = (bt[a] + bt[d]) / c4 - L
            mer += r * c4 * calls
        print(f"  c4 {c4 * 1000:.0f} ms, c8/c4 {r:.2f}: merged {mer:6.1f} s vs {sep:6.1f} s -> ratio {mer / sep:.3f}")

# ---- all eval2 tasks
def f_of(S):
    return (S - 5) / 640


def reach(times, f):
    c, out = 0.0, []
    for x in times:
        c += x
        out.append(c <= f * TOT + 1e-9)
    return out


base = [r["total"] for r in rows]
R0 = reach(base, f_of(420))
sw0 = sum(r["sw"] for r, ok in zip(rows, R0) if ok)
print(f"\nbaseline T420: reached {sum(R0)} tasks, solved tw {sw0:.2f}")
res = {}
for c4 in (0.095, 0.100):
    for r8 in (1.0, 1.07, 1.15):
        new = []
        dfs_old = dfs_new = 0.0
        for r in rows:
            t = r["t"]
            D = r["dfs"]
            nb = 4 * r["n"]
            if r["ctx"] > 3600 or r["timeout"] or D <= 0 or D / nb >= 500:
                new.append(r["total"])
                continue
            Lsave = sum(2 * ntok(g) for g in so[t])
            m = min(1.0, c4 * Lsave * 2 / D)  # fraction of calls that are spine (4 batches x L per output)
            ratio = r8 * (1 - m / 2)
            dfs_old += D; dfs_new += D * ratio
            new.append(r["total"] - D * (1 - ratio))
        R = reach(new, f_of(420))
        sw = sum(r["sw"] for r, ok in zip(rows, R) if ok)
        # coverage-equivalent T_switch
        need = sum(x for x, ok in zip(new, R0) if ok)
        S_eq = 5 + 640 * need / TOT
        saved_frac = 1 - sum(x for x, ok in zip(new, R0) if ok) / sum(x for x, ok in zip(base, R0) if ok)
        k = 1 / (1 - saved_frac)
        res[f"{c4}_{r8}"] = dict(ratio=dfs_new / dfs_old, reached=sum(R), dtw=sw - sw0, S_eq=S_eq, k=k)
        print(f"c4 {c4 * 1000:.0f} ms c8/c4 {r8:.2f}: DFS ratio on eligible ctx<=3600 tasks {dfs_new / dfs_old:.3f} | T420 reached {sum(R)} (+{sum(R) - sum(R0)}) "
              f"solved tw {sw:.2f} ({sw - sw0:+.2f}) | equal coverage at T_switch {S_eq:.1f} (frees {420 - S_eq:.1f} min) | k {k:.3f}")

# distribution of spine share m over eligible reached tasks, time-weighted
print("\nreached eligible tasks by DFS seconds (c4 100 ms): m = spine share of calls")
el = []
for r, ok in zip(rows, R0):
    if ok and r["ctx"] <= 3600 and not r["timeout"] and r["dfs"] > 0:
        Ls = sum(4 * ntok(g) for g in so[r["t"]])
        el.append((r["dfs"], min(1.0, 0.1 * Ls / r["dfs"]), r["t"], r["sw"]))
el.sort(reverse=True)
tw = sum(d for d, *_ in el)
print(f"  n {len(el)}, DFS {tw:.0f} s; time-weighted mean m {sum(d * m for d, m, *_ in el) / tw:.3f}")
for d, m, t, s in el[:15]:
    print(f"  {t} dfs {d:6.0f} s  m {m:.2f}  solved tw {s:.2f}")
json.dump(res, open(B + "work_2026-10-27/forge/verify/rows8/v1_tree_zip.json", "w"), indent=1)
