"""skeptic-int4-awq-c32 SK2: does the EL2 block-pool simulator (which drives INT4's C24 'KV relief' gain and its
C32 loss) reproduce the one real Kaggle 4x L4 long-cap run we have? EXP-T = 48 G2c outputs, client concurrency 24,
max_num_seqs 24, cap 61,440, v7 server flags, ThinkingCap-27B (same architecture, same speed class).
Observed (work_2026-10-27/exp_t_kaggle/out/expt/vllm_server.log, 10-s logger lines): engine activity 05:50:13 ->
08:25:04 = 154.9 min; last 'Waiting > 0' at 07:16:33 (86.3 min); queue phase: mean running 22.3, running<24 with
waiting>0 in 44% of intervals, KV >= 95% in 35%; MTP mean acceptance length 2.53.
Replay the 48 EXP-T traces (g2c_traces_T.jsonl) through the EL2 mechanics with a finite queue; report the makespan,
the queue-phase mean running, KV>=95% share, and preemptions / recompute, at several kappa (step-time scale).
EXP-F v2 steady decode (C24, ~42K ctx, 391 tok/s, 2.59 tok/step) gives kappa_decode ~0.94 vs the rental fit."""
import json, math, sys, statistics as st
sys.path.insert(0, "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/engine-layout")
import el2_kv_pressure_sim as M

T = [json.loads(l) for l in open("C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/exp_t_kaggle/out/expt/g2c_traces_T.jsonl", encoding="utf-8")]
TRS = [(r["prompt_tokens"], r["stage1_tokens"], r["mode"] == "forced", (r.get("stage2_tokens") or 0)) for r in T]
BLK, FC = 1600, 30


def replay(n_blocks=917 * 1.2215e6 / 1.231485e6 * 11.78 / 11.78, C=24, G=9, kappa=0.94, A=70.8, b=11.91, tps=2.53, R_PF=1600.0,
           K=10, order=None):
    order = order or list(range(len(TRS)))
    pend = [TRS[i] for i in order]
    t = 0.0
    waiting, running = [], []
    free = int(n_blocks)
    adm = 0
    n_pre = recompute = 0
    slots_free = C
    stats = []   # (t, running, waiting, kv_usage)
    done = 0
    while done < len(TRS):
        while slots_free > 0 and pend:
            P, s1, forced, s2 = pend.pop(0)
            waiting.append(M.Req(0, (P, s1, forced, s2), 1, P, s1)); slots_free -= 1
        while waiting and len(running) < C:
            r = waiting[0]
            need = G + math.ceil(min(r.ctx_target - r.computed, 2048 * K) / BLK) + (math.ceil(r.computed / BLK) if r.computed else 0)
            if need > free:
                break
            waiting.pop(0); adm += 1; r.adm = adm
            free -= G + (math.ceil(r.computed / BLK) if r.computed else 0)
            running.append(r)
        if not running:
            t += 1.0; continue
        running.sort(key=lambda x: x.adm)
        n_dec = sum(1 for r in running if r.computed >= r.ctx_target)
        budget = max(0, 2048 - 3 * n_dec) * K
        i = 0; pf = 0
        while i < len(running):
            r = running[i]
            old_b = math.ceil(r.computed / BLK)
            if r.computed < r.ctx_target:
                take = min(r.ctx_target - r.computed, budget); grow, is_pf = take, True
            else:
                take = min(r.gen_left, tps * K); grow, is_pf = take, False
            new_b = math.ceil((r.computed + grow) / BLK)
            while new_b - old_b > free and len(running) > i + 1:
                v = running.pop(); free += math.ceil(v.computed / BLK) + G; n_pre += 1; recompute += v.computed
                v.ctx_target = max(v.ctx_target, v.computed); v.computed = 0; v.adm = None; waiting.insert(0, v)
            if new_b - old_b > free:
                v = running.pop(i); free += old_b + G; n_pre += 1; recompute += v.computed
                v.ctx_target = max(v.ctx_target, v.computed); v.computed = 0; v.adm = None; waiting.insert(0, v)
                continue
            free -= new_b - old_b; r.computed += grow
            if is_pf:
                budget -= take; pf += take
            else:
                r.gen_left -= take
            i += 1
        kv_gb = sum(r.computed for r in running) * 8192 / 1e9
        dt = K * kappa * (A + b * kv_gb) / 1000.0 + pf / R_PF
        t += dt
        used = n_blocks - free
        stats.append((t, len(running), len(waiting), used / n_blocks, dt))
        still = []
        for r in running:
            if r.computed >= r.ctx_target and r.gen_left <= 0:
                P, s1, forced, s2 = r.trace
                free += math.ceil(r.computed / BLK) + G
                if r.stage == 1 and forced:
                    waiting.append(M.Req(0, r.trace, 2, P + s1 + FC, max(1, s2)))
                else:
                    done += 1; slots_free += 1
            else:
                still.append(r)
        running = still
    # queue phase = until the last moment with waiting > 0 (as in the log analysis)
    last_w = max((s[0] for s in stats if s[2] > 0), default=0)
    q = [s for s in stats if s[0] <= last_w]
    wsum = sum(s[4] for s in q) or 1
    mrun = sum(s[1] * s[4] for s in q) / wsum
    blocked = sum(s[4] for s in q if s[1] < C and s[2] > 0) / wsum
    kv95 = sum(s[4] for s in q if s[3] >= 0.95) / wsum
    return dict(makespan=t / 60, qphase=last_w / 60, mrun=mrun, blocked=blocked, kv95=kv95, pre=n_pre, recompute=recompute)


if __name__ == "__main__":
    print("observed EXP-T: makespan 154.9 min, queue phase 86.3 min, mean running 22.3, blocked 44%, KV>=95% 35%")
    # Kaggle pool in EXP-T: 11.78 GiB (log) vs 11.9 GiB in v7 -> 917 * 11.78/11.9 = 908 blocks
    nb = 917 * 11.78 / 11.9
    for kappa in (0.78, 0.86, 0.94, 1.0):
        r = replay(n_blocks=nb, kappa=kappa)
        print(f"FP8 pool {nb:.0f} blk kappa {kappa:.2f}: makespan {r['makespan']:6.1f} min  queue phase {r['qphase']:5.1f}  "
              f"mean running {r['mrun']:4.1f}  blocked {r['blocked']:.0%}  KV>=95% {r['kv95']:.0%}  preempt {r['pre']}  "
              f"recompute {r['recompute'] / 1e3:.0f}K")
    print("-- same 48 outputs, INT4 pools (kappa 0.94; A reduced by d)")
    for nbl, nbk in (("AWQ 14.3GiB", 917 * 14.3 / 11.9), ("AWQ pess 13.8GiB", 917 * 13.8 / 11.9)):
        for d in (0, 5, 10):
            for C in (24, 28, 32):
                r = replay(n_blocks=nbk, kappa=0.94, A=70.8 - d, C=C)
                print(f"{nbl:16s} d={d:2d} C{C}: makespan {r['makespan']:6.1f} min  mean running {r['mrun']:4.1f}  "
                      f"blocked {r['blocked']:.0%}  preempt {r['pre']}  recompute {r['recompute'] / 1e3:.0f}K")
    print("-- no-preemption counterfactual (pool x10) kappa 0.94")
    r = replay(n_blocks=9170, kappa=0.94)
    print(f"pool x10: makespan {r['makespan']:6.1f} min  mean running {r['mrun']:4.1f}")
