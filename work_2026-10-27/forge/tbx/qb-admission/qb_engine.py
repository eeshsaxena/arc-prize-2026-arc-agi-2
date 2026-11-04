"""qb_engine: Qwen-phase engine model that follows vLLM 0.27.1's V1 scheduler, calibrated on Kaggle 4xL4 logs.

Why a new engine (reconciling forge/engine-layout/el2_kv_pressure_sim.py and
forge/skeptic-inline-commit-tb/sk2_engine_ev.py, which imports el2):
  * el2 admits a waiting / preempted request when G + the blocks of its next 10-step chunk are free. vLLM 0.27.1
    (scheduler.py line 982, kv_cache_manager.allocate_slots full_sequence_must_fit; SchedulerConfig
    scheduler_reserve_full_isl = True, watermark = 0.0; sources in work_2026-10-23/research/c4_verify/raw/v0271/)
    admits only when the request's FULL current sequence (prompt + output so far, i.e. the whole recompute) fits in
    the free blocks, and admits nothing in a step that preempted. el2's rule lets a resumed request start a recompute
    it cannot finish, so it is preempted again: el2's v7 baseline shows 146 preemptions / 2.58M recompute tokens in
    280 min (about 27 min of prefill), which a faithful rule does not produce.
  * el2's decode step (rental fit 70.8 + 11.91 ms/GB) x kappa 0.782 predicts 447-807 tok/s at C24 where Kaggle
    measures 346-453 (qb1_step_fit_output.txt); el2 reaches its 355 tok/s target only by charging those large
    preemption losses. Here the step is fitted on Kaggle rows directly and nothing is tuned to an average.
  * sk2's "TB = prefix=True, G=9, hit=1.0" (stage 2 continues in place, keeps priority) is kept as the TB semantics:
    one request per output, the 30 forced phrase tokens and the answer are decoded in place.
Step (ms) = 62.0 + 2.33 x scheduled requests + 6.12 x KV_GB(scheduled contexts, 8192 B/token/GPU)
            + CPF x prefill tokens in the step (CPF 0.72 ms/token: EXP-T initial ramp 197K prompt tokens in ~145 s;
            stage-2 stall rows gen ~30 tok/s at R 20 => 1.42 s per ~1,990-token chunk; critic c4 c = 0.264 at 363
            tok/s gives the same 0.73). Decode advances ACC = 2.5 tokens/step/sequence (EXP-T acceptance median 2.49).
Scheduler per step (vLLM 0.27.1 schedule()): token budget 2,048; running list in admission order; a decode schedules
1 + 2 spec tokens and needs slots for computed + 3 + 2 lookahead; a prefill / recompute chunk takes the remaining
budget; when allocate fails, pop the LAST running request (FCFS), free its blocks, num_computed = 0, prepend it to
waiting, repeat (stop if it was the request itself); only if nothing was preempted this step, admit waiting requests
FCFS while running < max_num_seqs and blocks(full sequence) + G + watermark <= free. Blocks: ceil(tokens / 1,600) +
G (= 9 GDN state blocks per request, el1) out of N_BLOCKS (917 = v7 log 1,231,485 tokens; 908 = EXP-T).
Pure-decode stretches are advanced in exact multi-step jumps up to the next block allocation / completion / client
event (the step time is held at its value at the jump start; the KV grows < 1 block per request inside a jump).
Client (work_2026-10-07/hybrid/qwen_phase.py main_async / Runner.solve / sweep): `conc` slots; a slot admits the
next queued output immediately when it frees, while now < admit_until; cap = min(think_cap, length_cap, cap_time =
(sweep_at - now - 60) x rate x 0.85) with rate = EMA(0.8/0.2) of stage-1 tokens / seconds (prior 15); v7: a forced
output's stage 2 (prompt + trace + 30 commit tokens, answer <= 6,144) is a NEW request at the waiting tail; TB: it is
decoded in place. Optional client-side stagger: slot limit L(t) (qwen_phase.py change, see qb4).
At sweep_at everything is aborted and every in-flight output is force-committed from its partial trace (new request,
answer <= 3,072), until end - 90 s.
"""
import math, random, collections

BLK, G, NSPEC, LOOK, BUDGET, FC = 1600, 9, 2, 2, 2048, 30
A0, AR, BKV, CPF, ACC = 62.0, 2.33, 6.12, 0.72, 2.5


def nblk(tok):
    return int(math.ceil(tok / BLK))


class Req:
    __slots__ = ("P", "gen", "target", "computed", "blocks", "out", "stage", "pre")

    def __init__(self, P, target, out, stage):
        self.P, self.gen, self.target, self.out, self.stage = P, 0.0, target, out, stage
        self.computed, self.blocks, self.pre = 0.0, 0, 0


class Out:
    __slots__ = ("P", "s1", "forced", "s2", "t_sub", "t_done", "think", "idx", "req", "phase")

    def __init__(self, P, s1, forced, s2, idx=-1):
        self.P, self.s1, self.forced, self.s2, self.idx = P, s1, forced, s2, idx
        self.t_sub = self.t_done = None
        self.think, self.req, self.phase = 0.0, None, 0


def simulate(source, *, mode="tb", conc=24, max_seqs=None, nblocks=917, t_sweep=None, admit_margin=20 * 60.0,
             sweep_window=10.5 * 60, think_cap=61440, answer_cap=6144, sweep_answer=3072, max_model_len=81920,
             limit=None, watermark=0.0, step_penalty=0.0, acc=ACC, cpf=CPF, use_captime=True, timeline=False,
             t_max=None, full_isl=True):
    """source: iterator of (P, s1_natural_or_None, s2) for new outputs (s1 None = runs past any cap);
    limit(t) -> client slot limit at time t (stagger); full_isl=False replaces vLLM 0.27.1's admission gate (full
    sequence must fit) by a first-chunk gate (blocks of the first <= 2,048-token chunk + G), el2's assumption;
    returns a metrics dict."""
    max_seqs = max_seqs or conc
    t = 0.0
    free = nblocks
    wm_blocks = int(watermark * nblocks)
    running, waiting = [], collections.deque()
    inflight = []           # outputs currently held by a client slot
    finished = []
    rate = 15.0
    gen_main = gen_sweep = 0.0
    npre = recompute = pf_tok = 0.0
    busy = 0.0              # time-integral of running requests
    tl = []
    next_tl = 0.0
    swept = False
    admit_until = (t_sweep - admit_margin) if t_sweep is not None else float("inf")
    t_end = (t_sweep + sweep_window) if t_sweep is not None else (t_max or float("inf"))
    src = iter(source)
    exhausted = False
    lim = limit or (lambda tt: conc)
    sweep_reqs = []
    pre_log = []
    nsub = [0]

    def submit_new():
        nonlocal exhausted
        try:
            P, s1n, s2 = next(src)
        except StopIteration:
            exhausted = True
            return False
        lcap = max_model_len - P - answer_cap - FC - 128
        cap = min(think_cap, lcap)
        if use_captime and t_sweep is not None:
            cap = min(cap, int(max(0.0, t_sweep - t - 60) * rate * 0.85))
        cap = max(512, cap)
        if s1n is not None and s1n <= cap:
            o = Out(P, s1n, False, 0)
        else:
            o = Out(P, cap, True, min(s2, answer_cap))
        o.t_sub = t
        o.idx = nsub[0]
        nsub[0] += 1
        tgt = o.s1 + ((FC + o.s2) if (o.forced and mode == "tb") else 0)
        r = Req(P, tgt, o, 1)
        o.req = r
        waiting.append(r)
        inflight.append(o)
        return True

    def client(tt):
        if swept:
            return
        while not exhausted and len(inflight) < lim(tt) and tt < admit_until:
            if not submit_new():
                break

    def preempt(v):
        nonlocal free, npre, recompute
        free += v.blocks
        v.blocks = 0
        pre_log.append((t, v.computed))
        recompute += v.computed
        v.computed = 0.0
        v.pre += 1
        npre += 1
        waiting.appendleft(v)

    def complete(r):
        nonlocal free, rate
        free += r.blocks
        r.blocks = 0
        o = r.out
        if r.stage == 9:            # sweep commit
            o.t_done = t
            finished.append(o)
            return
        if r.stage == 1:
            o.think = r.gen if not (o.forced and mode == "tb") else o.s1
            if o.forced and mode == "v7":
                r2 = Req(o.P + o.s1 + FC, o.s2, o, 2)
                o.req = r2
                waiting.append(r2)
                return
        o.t_done = t
        el = t - o.t_sub
        if o.s1 > 2000 and el > 60:
            rate = 0.8 * rate + 0.2 * (o.s1 / el)
        inflight.remove(o)
        finished.append(o)

    def step_time(sched_n, kv_tok, pf):
        return ((A0 + AR * sched_n + BKV * kv_tok * 8192 / 1e9) * (1 + step_penalty) + cpf * pf) / 1000.0

    def do_sweep():
        nonlocal swept, free
        swept = True
        for r in list(running) + list(waiting):
            free += r.blocks
            r.blocks = 0
        running.clear()
        waiting.clear()
        for o in list(inflight):
            r = o.req
            th = (r.gen if r.stage == 1 else o.s1)
            if mode == "tb" and r.stage == 1 and o.forced:
                th = min(r.gen, o.s1)
            if th < 60:
                continue
            a = min(sweep_answer, max(300, o.s2 if o.forced else 900))
            P2 = o.P + th + FC
            a = max(64, min(a, max_model_len - P2 - 16))
            r2 = Req(P2, a, o, 9)
            o.req = r2
            sweep_reqs.append(r2)
            waiting.append(r2)
        inflight.clear()

    client(t)
    while t < t_end:
        if t_sweep is not None and not swept and t >= t_sweep:
            do_sweep()
        if not running and not waiting:
            if swept or (exhausted and not inflight):
                break
            # idle: advance to the next client event (stagger release)
            nt = t + 1.0
            t = nt
            client(t)
            continue
        if timeline and t >= next_tl:
            used = nblocks - free
            tl.append((t, len(running), len(waiting), used / nblocks, gen_main + gen_sweep))
            next_tl += 10.0
        # ---- decide: jump (pure decode, no allocation, no admission possible) or one scheduler step
        all_dec = all(r.computed >= r.P + r.gen for r in running)
        can_admit = False
        if waiting and len(running) < max_seqs:
            h = waiting[0]
            gate = nblk(h.P + h.gen) if full_isl else nblk(min(h.P + h.gen, BUDGET) + LOOK)
            can_admit = gate + G + (wm_blocks if running else 0) <= free
        n = 0
        if all_dec and not can_admit and running:
            nf = min(int(((r.blocks - G) * BLK - (1 + NSPEC) - LOOK - r.computed) // acc) + 1 for r in running)
            if nf >= 1:
                fin = min(int(math.ceil((r.target - r.gen) / acc)) for r in running)
                n = max(1, min(nf, fin))
        if n >= 1:
            kv = sum(r.computed for r in running)
            dt = step_time(len(running), kv, 0)
            # do not jump over a client / phase event
            ev = []
            if t_sweep is not None and not swept:
                ev.append(t_sweep)
            if limit is not None and not swept:
                ev.append(t + 60.0)   # stagger limits are re-read at least once a minute
            if timeline:
                ev.append(next_tl)
            if ev:
                n = max(1, min(n, int((min(ev) - t) / dt) + 1))
            done = []
            for r in running:
                g = min(r.target - r.gen, n * acc)
                r.gen += g
                r.computed = r.P + r.gen
                if swept:
                    gen_sweep += g
                else:
                    gen_main += g
                if r.gen >= r.target - 1e-9:
                    done.append(r)
            t += n * dt
            busy += n * dt * len(running)
        else:
            budget = BUDGET
            preempted = False
            sched = []
            i = 0
            while i < len(running) and budget > 0:
                r = running[i]
                ntok = r.P + r.gen
                if r.computed < ntok:
                    nn = min(ntok - r.computed, budget)
                    pf = True
                else:
                    nn = min(1 + NSPEC, budget)
                    pf = False
                need = nblk(r.computed + nn + LOOK) + G - r.blocks
                gone = False
                while need > free:
                    v = running.pop()
                    preempt(v)
                    preempted = True
                    if v is r:
                        gone = True
                        break
                if gone:
                    break
                if need > 0:
                    free -= need
                    r.blocks += need
                sched.append((r, nn, pf))
                budget -= nn
                i += 1
            if not preempted:
                while waiting and budget > 0 and len(running) < max_seqs:
                    h = waiting[0]
                    gate = nblk(h.P + h.gen) if full_isl else nblk(min(h.P + h.gen, budget) + LOOK)
                    full = gate + G + (wm_blocks if running else 0)
                    if full > free:
                        break
                    waiting.popleft()
                    ntok = h.P + h.gen
                    nn = min(ntok - h.computed, budget)
                    need = nblk(h.computed + nn + LOOK) + G - h.blocks
                    free -= need
                    h.blocks += need
                    running.append(h)
                    sched.append((h, nn, True))
                    budget -= nn
            pf_n = sum(nn for _, nn, p in sched if p)
            kv = sum(r.computed for r, _, _ in sched)
            dt = step_time(len(sched), kv, pf_n) if sched else 0.05
            done = []
            for r, nn, p in sched:
                if p:
                    r.computed += nn
                    pf_tok += nn
                else:
                    g = min(r.target - r.gen, acc)
                    r.gen += g
                    r.computed = r.P + r.gen
                    if swept:
                        gen_sweep += g
                    else:
                        gen_main += g
                    if r.gen >= r.target - 1e-9:
                        done.append(r)
            t += dt
            busy += dt * len(running)
        for r in done:
            running.remove(r)
            complete(r)
        client(t)
    n_sweep_done = sum(1 for r in sweep_reqs if r.gen >= r.target - 1e-9)
    outs = [o for o in finished if o.t_done is not None]
    return dict(gen=gen_main + gen_sweep, gen_main=gen_main, gen_sweep=gen_sweep, pre=npre, recompute=recompute,
                pf=pf_tok, outputs=len(outs), outputs_main=len(outs) - n_sweep_done, swept=len(sweep_reqs),
                sweep_done=n_sweep_done, t=t, busy=busy, finished=finished, tl=tl, pre_log=pre_log,
                forced=sum(1 for o in outs if o.forced))


# ---------------------------------------------------------------- inputs
BASE = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/"


def load_traces():
    import json
    tr = []
    for p in (BASE + "gold_rental/kit/g2c_traces.jsonl", BASE + "meas1/holdout_traces.jsonl"):
        for l in open(p, encoding="utf-8"):
            r = json.loads(l, strict=False)
            nat = r["mode"] == "natural"
            tr.append((r["prompt_tokens"], r["stage1_tokens"] if nat else None,
                       max(300, int(r.get("stage2_tokens") or 900))))
    return tr


def random_source(tr, seed):
    rng = random.Random(seed)
    while True:
        yield tr[rng.randrange(len(tr))]


# v7 rerun clock (forge/time-budget/tb3_qwen_phase_sim.py): T_switch 420, server up at 428.5, qwen end 700 min,
# sweep 12 min before the end, admit margin 20 min, sweep deadline end - 90 s.
T_SWEEP = (700 - 12 - 428.5) * 60.0
SWEEP_WINDOW = (12 - 1.5) * 60.0
