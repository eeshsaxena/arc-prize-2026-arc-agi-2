"""skeptic: how many in-flight traces are PREEMPTED (KV recomputed from scratch, so their commit cannot hit the
prefix cache) at the moment the deadline sweep fires?  Re-runs the engine-layout EL2 engine sim (read-only import;
same constants, kappa 0.782) and stops at the sweep time, reporting the waiting/preempted requests and their contexts.
Variants: v7 (G9, no caching) and v7.2 (align, G12, stage-2 cached, hit .97)."""
import math, random, statistics as st, sys
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/engine-layout')
import el2_kv_pressure_sim as m
TR, BLK = m.TR, m.BLK

def end_state(seed, T_min=280.0, C=24, G=9, kappa=0.782, prefix=False, hit=0.97, K=10):
    rng = random.Random(seed)
    order = [rng.randrange(len(TR)) for _ in range(400)]
    oi = 0; t, T = 0.0, T_min * 60
    waiting, running = [], []
    free = m.N_BLOCKS; adm_counter = 0
    slot_busy = [False] * C
    pre_hist = []
    def new_output(slot):
        nonlocal oi
        tr = TR[order[oi % len(order)]]; oi += 1
        waiting.append(m.Req(slot, tr, 1, tr[0], tr[1])); slot_busy[slot] = True
    while t < T:
        for s in range(C):
            if not slot_busy[s]:
                new_output(s)
        while waiting and len(running) < C:
            r = waiting[0]
            need = G + math.ceil(min(r.ctx_target - r.computed, 2048 * K) / BLK) + (math.ceil(r.computed / BLK) if r.computed else 0)
            if need > free: break
            waiting.pop(0); adm_counter += 1; r.adm = adm_counter
            free -= G + (math.ceil(r.computed / BLK) if r.computed else 0); running.append(r)
        if not running:
            t += 1.0; continue
        running.sort(key=lambda x: x.adm)
        n_dec = sum(1 for r in running if r.computed >= r.ctx_target)
        budget = max(0, 2048 - 3 * n_dec) * K
        i = 0; pf_tokens = 0
        while i < len(running):
            r = running[i]; old_b = math.ceil(r.computed / BLK)
            if r.computed < r.ctx_target:
                take = min(r.ctx_target - r.computed, budget); is_pf = True
            else:
                take = min(r.gen_left, m.TPS * K); is_pf = False
            new_b = math.ceil((r.computed + take) / BLK)
            while new_b - old_b > free and len(running) > i + 1:
                v = running.pop(); free += math.ceil(v.computed / BLK) + G
                v.ctx_target = max(v.ctx_target, v.computed); v.computed = 0; v.adm = None; waiting.insert(0, v)
                pre_hist.append(t)
            if new_b - old_b > free:
                v = running.pop(i); free += old_b + G
                v.ctx_target = max(v.ctx_target, v.computed); v.computed = 0; v.adm = None; waiting.insert(0, v)
                pre_hist.append(t); continue
            free -= new_b - old_b; r.computed += take
            if is_pf: budget -= take; pf_tokens += take
            else: r.gen_left -= take
            i += 1
        kv_gb = sum(r.computed for r in running) * 8192 / 1e9
        t += K * kappa * (m.A_MS + m.B_MTP * kv_gb) / 1000.0 + pf_tokens / m.R_PF
        still = []
        for r in running:
            if r.computed >= r.ctx_target and r.gen_left <= 0:
                P, s1, forced, s2 = r.trace
                if r.stage == 1 and forced:
                    if prefix:
                        r2 = m.Req(r.slot, r.trace, 2, P + s1 + m.FC, max(1, s2)); r2.computed = int(hit * (P + s1)); r2.adm = r.adm
                        still.append(r2); free += math.ceil(r.computed / BLK) - math.ceil(r2.computed / BLK)
                    else:
                        free += math.ceil(r.computed / BLK) + G
                        waiting.append(m.Req(r.slot, r.trace, 2, P + s1 + m.FC, max(1, s2)))
                else:
                    free += math.ceil(r.computed / BLK) + G; slot_busy[r.slot] = False
            else:
                still.append(r)
        running = still
    # at the sweep: requests whose KV is gone (waiting with a context to rebuild) vs resident
    lost = [r.ctx_target for r in waiting if r.ctx_target > 0 and r.computed == 0 and r.ctx_target > r.trace[0] + 200]
    last30 = sum(1 for x in pre_hist if x > T - 1800)
    return len(running), len(lost), sum(lost), 1 - free / m.N_BLOCKS, last30

for name, kw in (("v7 (no cache, G9)", {}), ("v7.2 (align G12, stage-2 cached)", dict(G=12, prefix=True))):
    res = [end_state(s, **kw) for s in range(40)]
    ks = [r[1] for r in res]
    print(f"{name:34s} running {st.mean(r[0] for r in res):4.1f}  preempted-in-flight k: mean {st.mean(ks):.2f} "
          f"dist {sorted(ks)}  their context to re-prefill mean {st.mean(r[2] for r in res)/1e3:5.0f}K  "
          f"KV used {st.mean(r[3] for r in res):.0%}  preemptions in last 30 min {st.mean(r[4] for r in res):.1f}")
