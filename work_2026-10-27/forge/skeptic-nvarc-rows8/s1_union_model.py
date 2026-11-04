"""skeptic-nvarc-rows8, step 1: how much DFS time does an 8-row lockstep batch really save?

turbo_dfs (v7 cell 5, arc_solver.py lines 112-188) runs the rows of a batch in LOCKSTEP over the *index path* of each
row's sorted candidate list: iteration j at a node advances every row to its j-th candidate (or PAD). So the calls of a
batch = number of distinct index paths in the union of the rows' trees. Two 4-row batches A (id, rot180 x 2 perms) and
B (T.rot90, T.rot270 x 2 perms) share the main path (index path 1,1,1,...) but their side branches sit at different
token depths (the geometric transform reorders cells), so side branches generally do NOT merge.

Per 4-row batch: calls c = DFS_batch_seconds / c4 (c4 = ms per 4-row call). With L = chain length (output tokens),
excess E = max(0, c - L). Merged 8-row batch calls ~= min(c, L) + E_A + E_B  (no cross-class branch sharing) and at best
min(c, L) + max(E_A, E_B) (full sharing). Time ratio = merged_calls * (1 + delta) / (c_A + c_B).

Inputs: forge/nvarc-stage/n3_rows.json (per-task DFS seconds from the Kaggle eval2 full-cost log), n1_task_times.json
(# decode batches), eval2 solutions (true output size as a proxy for decoded length)."""
import json, sys
sys.stdout.reconfigure(encoding="utf-8")
B = "C:/Users/eeshs/Downloads/arc-prize-2026/"
F = B + "work_2026-10-27/forge/nvarc-stage/"
OUT = B + "work_2026-10-27/forge/skeptic-nvarc-rows8/"
so = json.load(open(B + "work_2026-10-27/quant/kit/arc-agi_evaluation2_solutions.json"))
rows = json.load(open(F + "n3_rows.json"))
T1 = json.load(open(F + "n1_task_times.json"))


def ntok(g):
    return len(g) * (len(g[0]) + 1)


def f_of(S):
    return (S - 5) / 640


TOT = sum(r["total"] for r in rows)


def reach(times, f):
    c, out = 0.0, []
    for x in times:
        c += x
        out.append(c <= f * TOT + 1e-9)
    return out


R0 = reach([r["total"] for r in rows], f_of(420))
sw0 = sum(r["sw"] for r, ok in zip(rows, R0) if ok)

res = {}
for c4 in (0.100, 0.120, 0.137):
    for delta in (0.05, 0.15, 0.30):
        for share in ("none", "half", "full"):
            new_t, saved, dfs_short, ratios = [], 0.0, 0.0, []
            for r, ok in zip(rows, R0):
                t = r["t"]
                if r["ctx"] > 3600 or r["timeout"]:  # timeout tasks spend their full 1200 s budget either way
                    new_t.append(r["total"]); continue
                n = r["n"]
                dec = T1[t]["dec"]
                per_batch = r["dfs"] / max(1, dec)
                c = per_batch / c4
                merged = 0.0; old = 0.0
                for i in range(n):
                    L = ntok(so[t][i])
                    E = max(0.0, c - L)
                    base = min(c, L)
                    m = base + {"none": 2 * E, "half": 1.5 * E, "full": E}[share]
                    # two class pairs per output (A: batches 1+4, B: batches 2+3)
                    merged += 2 * m * c4 * (1 + delta)
                    old += 4 * c * c4
                # tasks that timed out decoded fewer batches; scale by actual batches
                scale = dec / (4 * n) if dec < 4 * n else 1.0
                merged *= scale; old *= scale
                ratio = merged / old if old > 0 else 1.0
                ratios.append((r["dfs"], ratio))
                new_dfs = r["dfs"] * ratio
                new_t.append(r["total"] - r["dfs"] + new_dfs)
                if ok:
                    saved += r["dfs"] - new_dfs
                    dfs_short += r["dfs"]
            R = reach(new_t, f_of(420))
            sw = sum(r["sw"] for r, ok in zip(rows, R) if ok)
            need = sum(x for x, ok in zip(new_t, R0) if ok)
            reached_time0 = sum(r["total"] for r, ok in zip(rows, R0) if ok)
            k = reached_time0 / need
            S_eq = 5 + 640 * need / TOT
            wr = sum(d * q for d, q in ratios) / max(1e-9, sum(d for d, q in ratios))
            key = f"c4={c4*1000:.0f}ms delta={delta:.2f} share={share}"
            res[key] = dict(dfs_ratio=wr, k=k, reached=sum(R), d_reached=sum(R) - sum(R0), d_sw=sw - sw0, S_eq=S_eq)
            print(f"{key:40s} DFS-time-weighted ratio x{wr:.2f}  k {k:.3f}  T420 reached {sum(R)} ({sum(R) - sum(R0):+d}) "
                  f"solved tw {sw - sw0:+.2f}  same-coverage T_switch {S_eq:.0f} (frees {420 - S_eq:.0f} min)")

# per-task detail for the biggest DFS consumers (c4 100 ms, no sharing)
print("\nbiggest DFS consumers among ctx<=3600 (c4 100 ms): calls/batch vs chain L")
det = []
for r in rows:
    if r["ctx"] > 3600:
        continue
    t = r["t"]; dec = T1[t]["dec"]
    c = r["dfs"] / max(1, dec) / 0.100
    Ls = [ntok(so[t][i]) for i in range(r["n"])]
    det.append((r["dfs"], t, dec, c, Ls, r["sw"]))
det.sort(reverse=True)
for d, t, dec, c, Ls, sw in det[:15]:
    print(f"  {t} dfs {d:5.0f}s batches {dec} calls/batch {c:6.0f} chain L {Ls} -> width {c / max(Ls):.2f} solved tw {sw:.2f}")
cum = sum(d for d, *_ in det)
wide = sum(d for d, t, dec, c, Ls, sw in det if c > 1.5 * max(Ls))
print(f"DFS seconds on ctx<=3600 tasks: {cum:.0f}; share in batches with width > 1.5: {wide / cum:.1%}")
json.dump(res, open(OUT + "s1_union_model.json", "w"), indent=1)
