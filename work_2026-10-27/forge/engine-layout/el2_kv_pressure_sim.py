"""engine-layout EL2: Qwen-phase engine simulation on the KV block pool (vLLM V1-like preemption), to price
 (1) the attention-kernel fix (KV slope), (2) a warm compile cache (more engine minutes), (3) prefix caching in
 mamba 'align' mode (12 instead of 9 GDN blocks per running request; stage-2 re-prefill mostly cached), (4) C and
 first-wave stagger. Output: generated tokens per run relative to the v7 baseline, preemptions, recompute tokens.

Inputs (read-only): trace lengths from work_2026-10-27/gold_rental/kit/g2c_traces.jsonl (48) and
 work_2026-10-27/meas1/holdout_traces.jsonl (56); pool/step constants from el1_kv_layout_step.py output.
Model: macro-steps of K engine steps; decode 2.6 tok/step/seq (MTP2 at acceptance ~0.8); step = kappa*(a + b*KV_GB)
 + prefill_tokens/R_PF; per-step token budget 2048 (decode uses 3 per seq); preemption = drop the lowest-priority
 (latest admitted) running request, which must recompute its whole context later (vLLM V1 recompute policy).
"""
import json, math, random, statistics as st, sys

BASE = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/"
TR = []
for p in (BASE + "gold_rental/kit/g2c_traces.jsonl", BASE + "meas1/holdout_traces.jsonl"):
    for l in open(p):
        r = json.loads(l)
        forced = r["mode"] == "forced"
        TR.append((r["prompt_tokens"], r["stage1_tokens"], forced, (r.get("stage2_tokens") or 0) if forced else 0))

N_BLOCKS, BLK = 917, 1600
A_MS, B_MTP, B_FIX = 70.8, 11.91, 7.94          # el1 fit (rental 10-07)
R_PF = 1600.0                                   # prefill tok/s of engine time (v7 commit 1,335 mixed / EXP-F 1,443-1,558 pure)
TPS = 2.6
FC = 30


class Req:
    __slots__ = ("slot", "ctx_target", "computed", "gen_left", "stage", "trace", "adm", "done_gen")

    def __init__(self, slot, trace, stage, prefill, gen):
        self.slot, self.trace, self.stage = slot, trace, stage
        self.ctx_target = prefill          # tokens that must be in KV before decoding
        self.computed = 0                  # tokens whose KV exists
        self.gen_left = gen
        self.adm = None
        self.done_gen = 0


def run(seed, T_min=280.0, C=24, G=9, b=B_MTP, kappa=1.0, prefix=False, hit=0.9, stagger_s=0.0, K=10,
        step_penalty=0.0):
    rng = random.Random(seed)
    order = [rng.randrange(len(TR)) for _ in range(400)]
    oi = 0
    t, T = 0.0, T_min * 60
    waiting, running = [], []
    free = N_BLOCKS
    gen_total = recompute = 0
    n_pre = outputs = 0
    adm_counter = 0
    slot_next_time = [i * stagger_s for i in range(C)]
    slot_busy = [False] * C

    def blocks(r):
        return math.ceil(r.computed / BLK) + G if r.computed > 0 or r.adm is not None else 0

    def new_output(slot):
        nonlocal oi
        tr = TR[order[oi % len(order)]]; oi += 1
        P, s1, forced, s2 = tr
        waiting.append(Req(slot, tr, 1, P, s1))
        slot_busy[slot] = True

    while t < T:
        for s in range(C):
            if not slot_busy[s] and t >= slot_next_time[s]:
                new_output(s)
        # admit (FCFS) while room: need G + blocks for the first chunk
        while waiting and len(running) < C:
            r = waiting[0]
            need = G + math.ceil(min(r.ctx_target - r.computed, 2048 * K) / BLK) + (math.ceil(r.computed / BLK) if r.computed else 0)
            if need > free:
                break
            waiting.pop(0)
            adm_counter += 1
            r.adm = adm_counter
            free -= G + (math.ceil(r.computed / BLK) if r.computed else 0)
            running.append(r)
        if not running:
            t += 1.0
            continue
        # per engine step: decode seqs use 3 budget tokens each; remaining budget goes to prefill FCFS by priority
        running.sort(key=lambda x: x.adm)
        n_dec = sum(1 for r in running if r.computed >= r.ctx_target)
        budget = max(0, 2048 - 3 * n_dec) * K
        # grow each running request; allocate blocks; preempt from the tail if needed
        i = 0
        pf_tokens = dec_tokens = 0
        while i < len(running):
            r = running[i]
            old_b = math.ceil(r.computed / BLK)
            if r.computed < r.ctx_target:
                take = min(r.ctx_target - r.computed, budget)
                grow, is_pf = take, True
            else:
                take = min(r.gen_left, TPS * K)
                grow, is_pf = take, False
            new_b = math.ceil((r.computed + grow) / BLK)
            while new_b - old_b > free and len(running) > i + 1:
                v = running.pop()              # preempt lowest priority
                free += math.ceil(v.computed / BLK) + G
                n_pre += 1
                recompute += v.computed
                v.ctx_target = max(v.ctx_target, v.computed)
                v.computed = 0
                v.adm = None
                waiting.insert(0, v)
            if new_b - old_b > free:           # cannot grow even alone at the tail: preempt itself
                v = running.pop(i)
                free += old_b + G
                n_pre += 1
                recompute += v.computed
                v.ctx_target = max(v.ctx_target, v.computed)
                v.computed = 0
                v.adm = None
                waiting.insert(0, v)
                continue
            free -= new_b - old_b
            r.computed += grow
            if is_pf:
                budget -= take
                pf_tokens += take
            else:
                r.gen_left -= take
                r.done_gen += take
                dec_tokens += take
            i += 1
        kv_gb = sum(r.computed for r in running) * 8192 / 1e9
        step_ms = kappa * (A_MS + b * kv_gb) * (1 + step_penalty)
        dt = K * step_ms / 1000.0 + pf_tokens / R_PF
        t += dt
        gen_total += dec_tokens
        # completions
        still = []
        for r in running:
            if r.computed >= r.ctx_target and r.gen_left <= 0:
                P, s1, forced, s2 = r.trace
                if r.stage == 1 and forced:
                    if prefix:   # stage-2 reuses the trace's KV: keep blocks, recompute only the uncached tail
                        r2 = Req(r.slot, r.trace, 2, P + s1 + FC, max(1, s2))
                        r2.computed = int(hit * (P + s1))
                        r2.adm = r.adm
                        still.append(r2)
                        # blocks: keep r's blocks; release the part beyond the cached prefix
                        free += math.ceil(r.computed / BLK) - math.ceil(r2.computed / BLK)
                    else:
                        free += math.ceil(r.computed / BLK) + G
                        waiting.append(Req(r.slot, r.trace, 2, P + s1 + FC, max(1, s2)))
                else:
                    free += math.ceil(r.computed / BLK) + G
                    outputs += 1
                    slot_busy[r.slot] = False
            else:
                still.append(r)
        running = still
    return dict(gen=gen_total, tps=gen_total / T, pre=n_pre, recompute=recompute, outputs=outputs)


def summarize(name, res, base=None):
    g = [r["gen"] for r in res]
    m = st.mean(g)
    s = f"{name:44s} gen {m / 1e6:5.3f}M ({st.mean(r['tps'] for r in res):5.1f} tok/s)"
    if base:
        rel = [a["gen"] / b["gen"] - 1 for a, b in zip(res, base)]
        s += f"  vs v7 {st.mean(rel):+6.1%} (paired sd {st.pstdev(rel):.1%})"
    s += f"  preempt {st.mean(r['pre'] for r in res):5.1f}  recompute {st.mean(r['recompute'] for r in res) / 1e3:6.0f}K  outputs {st.mean(r['outputs'] for r in res):5.1f}"
    print(s, flush=True)
    return m


if __name__ == "__main__":
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 24)
    # calibrate kappa so the v7 baseline averages ~355 tok/s (Kaggle: 341 overall, ~372 at full load, 10-07 report)
    k = 1.0
    for _ in range(3):
        tps = st.mean(run(s, kappa=k)["tps"] for s in range(6))
        k *= tps / 355.0
    print(f"kappa = {k:.3f} (Kaggle-speed calibration); traces {len(TR)}; forced share "
          f"{sum(1 for x in TR if x[2]) / len(TR):.0%}; mean prompt {st.mean(x[0] for x in TR):.0f}, stage1 {st.mean(x[1] for x in TR):.0f}")
    base = [run(s, kappa=k) for s in seeds]
    summarize("v7 baseline (none, G9, 280 min)", base)
    V = [
        ("warm compile cache (+4.7 min engine)", dict(T_min=284.7)),
        ("attention fix (slope 11.9 -> 7.9 ms/GB)", dict(b=B_FIX)),
        ("attention fix, half effect (9.9 ms/GB)", dict(b=(B_MTP + B_FIX) / 2)),
        ("prefix cache align (G12, hit 0.9)", dict(prefix=True, G=12)),
        ("prefix cache align, hit 0.6", dict(prefix=True, G=12, hit=0.6)),
        ("prefix cache align + 4% step penalty (no async)", dict(prefix=True, G=12, step_penalty=0.04)),
        ("prefix cache if it cost no extra GDN blocks (G9)", dict(prefix=True, G=9)),
        ("C=22", dict(C=22)),
        ("C=26", dict(C=26)),
        ("stagger first wave 60 s/slot", dict(stagger_s=60)),
        ("no KV limit (pool x10) [upper bound]", dict(G=0)),
        ("attention fix + warm cache", dict(b=B_FIX, T_min=284.7)),
        ("attention fix + warm cache + prefix align", dict(b=B_FIX, T_min=284.7, prefix=True, G=12)),
    ]
    for name, kw in V:
        if name.startswith("no KV limit"):
            globals()['N_BLOCKS'] = 9170
            res = [run(s, kappa=k) for s in seeds]
            globals()['N_BLOCKS'] = 917
        else:
            res = [run(s, kappa=k, **kw) for s in seeds]
        summarize(name, res, base)
