"""engine-layout EL4: replay the 56 MEAS-1 holdout outputs (file order = v5 routing order) through the EL2 engine sim
on Kaggle's 917-block pool vs the rental's 1,070, for v7 (none mode) and prefix caching in align mode, to check the sim
against MEAS-1's 0 preemptions and to show the KV-headroom risk of align mode. Read-only inputs."""
import json, el2_kv_pressure_sim as m
H = []
for l in open(m.BASE + "meas1/holdout_traces.jsonl"):
    r = json.loads(l); f = r["mode"] == "forced"
    H.append((r["prompt_tokens"], r["stage1_tokens"], f, (r.get("stage2_tokens") or 0) if f else 0))
src = open("el2_kv_pressure_sim.py").read()
src = src.replace("    order = [rng.randrange(len(TR)) for _ in range(400)]", "    order = list(range(len(TR)))")
src = src.replace("        tr = TR[order[oi % len(order)]]; oi += 1",
                  "        if oi >= len(TR):\n            slot_busy[slot] = True; return\n        tr = TR[order[oi]]; oi += 1")
ns = {}
exec(compile(src, "el2_replay", "exec"), ns)
ns["TR"][:] = H
print("56 holdout outputs, C=24, until all finish (kappa 1 = rental-L4 step model):")
for nb in (1070, 917):
    ns["N_BLOCKS"] = nb
    for name, kw in (("v7 none G9", {}), ("align G12, no reuse", dict(G=12)), ("align G12 + prefix reuse hit .9", dict(G=12, prefix=True)),
                     ("prefix reuse, G9 (hypothetical)", dict(G=9, prefix=True)), ("attention fix", dict(b=m.B_FIX))):
        r = ns["run"](0, T_min=400, **kw)
        # time to finish all 56: approximate from generated tokens / tps is not stored; rerun with shrinking T
        lo, hi = 50.0, 400.0
        for _ in range(14):
            mid = (lo + hi) / 2
            if ns["run"](0, T_min=mid, **kw)["outputs"] >= 56: hi = mid
            else: lo = mid
        print(f"  blocks {nb:4d} {name:34s} preempt {r['pre']:4d} recompute {r['recompute'] / 1e6:5.2f}M  all 56 done at {hi:6.1f} min")
