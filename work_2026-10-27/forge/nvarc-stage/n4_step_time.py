"""nvarc-stage lens, step 4: is NVARC's turbo-DFS step overhead-bound or KV-bandwidth-bound on L4?
For CONFIDENT tasks of the eval2 Kaggle full-cost log (every output solved, >= 12 of 16 views produced the correct grid,
max correct beam score < 0.2 => DFS is ~one path per view), per-step time ~= DFS_seconds / steps with
steps = sum over outputs of 4 batches x (output tokens). If ms/step is flat in decode context, the step is
overhead-bound (8-row batches ~free); if it grows ~linearly with ctx, it is KV-bound (8 rows cost ~2x at long ctx)."""
import json, re, html, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
B = "C:/Users/eeshs/Downloads/arc-prize-2026/"
F = B + "work_2026-10-27/forge/nvarc-stage/"
ch = json.load(open(B + "work_2026-10-27/quant/kit/arc-agi_evaluation2_challenges.json"))
so = json.load(open(B + "work_2026-10-27/quant/kit/arc-agi_evaluation2_solutions.json"))
rows = {r["t"]: r for r in json.load(open(F + "n3_rows.json"))}
s = html.unescape(open(B + "work_2026-10-23/research2/notebooks_new/raw/rendered_argszeroreg_arc-agi2-ruler-dev120.txt",
                       encoding="utf-8", errors="replace").read())
views, maxbeam = {}, {}
for beam, aug, h, w, sk in re.findall(r"ALL_CORRECT:\s*([0-9.]+)\s*-\s*([0-9.]+)\s*(\d+)x(\d+)\s*\[([^\]]+)\]", s):
    bk = sk.split(".")[0]
    views.setdefault(bk, set()).add(sk.rsplit(".out", 1)[0])
    maxbeam[bk] = max(maxbeam.get(bk, 0.0), float(beam))


def ntok(g):
    return len(g) * (len(g[0]) + 1)


MINV, MAXB = int(sys.argv[1]) if len(sys.argv) > 1 else 12, float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
pts = []
for t, r in rows.items():
    n = len(ch[t]["test"])
    bks = [f"{t}_{i}" for i in range(n)]
    if all(len(views.get(bk, ())) >= MINV and maxbeam.get(bk, 9) < MAXB for bk in bks) and not r["timeout"]:
        steps = sum(4 * ntok(so[t][i]) for i in range(n))
        ms = 1000 * r["dfs"] / steps / 4  # per DFS call each batch decodes 4 rows; ms per model call = dfs / (steps/... )
        # steps counted as model calls: each of the 4 batches per output makes ~ntok calls (rows in lockstep)
        ms_call = 1000 * r["dfs"] / steps
        pts.append((r["ctx"], ms_call, t, n, steps, r["dfs"]))
pts.sort()
print(f"confident tasks (all outputs solved, >={MINV}/16 correct views, max correct beam<{MAXB}):", len(pts))
for c, ms, t, n, st, d in pts:
    print(f"  {t} ctx {c:6.0f} outputs {n} model-calls {st:6d} dfs {d:6.0f}s -> {ms:6.1f} ms per 4-row call")
if len(pts) >= 4:
    X = np.array([[1.0, c / 1000] for c, *_ in pts]); y = np.array([m for _, m, *_ in pts])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    med = np.median(y)
    print(f"fit ms/call = {coef[0]:.1f} + {coef[1]:.1f} * ctx/1k  (median {med:.1f} ms; n {len(y)})")
    print(f"implied 4-row call at ctx 2k: {coef[0] + 2 * coef[1]:.0f} ms; KV part {2 * coef[1]:.0f} ms")
    for c in (1000, 2000, 3000, 3600):
        four = coef[0] + coef[1] * c / 1000
        eight = coef[0] + 2 * coef[1] * c / 1000
        print(f"  ctx {c}: 8-row call ~{eight:.0f} ms vs 2 x 4-row {2 * four:.0f} ms -> DFS time x{eight / (2 * four):.2f} (equal trees)")
# commit-log anchors (timestamped, n2): 981571dc 4 batches 372-382 s for 930 tokens; aa4ec2a5 4 batches 287-339 s for 728
print("commit-log anchors: 981571dc ctx 7260 -> %.0f ms/call; aa4ec2a5 ctx 3936 -> %.0f ms/call" % (1000 * 376 / (4 * 930), 1000 * 313 / (4 * 728)))
