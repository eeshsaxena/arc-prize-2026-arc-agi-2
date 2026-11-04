#!/usr/bin/env python3
"""verify-feasibility [M]: end-to-end feasibility attack on the most promising gold-scale path named by the miners:

    PATH P1 = Qwen3.8-Flash-Next EXL3 3.05 bpw (kibuna/qw-mirror-d = turboderp 3.05bpw_h5_ng5) served by exllamav3
    (1.6.5, cp312 cu128) + tabbyAPI, TP4 native backend, MTP k=2, C24, swapped into v7's Qwen stage (NVARC kept).

Claim under attack: it can be built, commit-tested on Kaggle after the Sat 10-31 reset and submitted by 11-01 for
>= +5 public points over ~35.

Sections:
  1. Environment facts (constants copied from primary files; source path printed next to each).
  2. Per-rank VRAM fit on 4x L4 at 60-80K contexts (MTP draft model + its full-size cache sit on ONE GPU).
  3. Calendar / slot enumeration (1 submission per day, one pending at a time, 14-23 h scoring).
  4. Gain Monte Carlo if shipped (throughput x per-token quality -> points under three conversions).
  5. Probability that a healthy scored draw exists by 11-01 23:59 UTC.

Pure stdlib, deterministic seed, reads nothing, writes only stdout. Run:  python -I feas_exl3_fn.py
Labels in the printout: [V] read from the cited file this session, [U] unverified guess, [M] arithmetic here.
"""
import math
import random

random.seed(20261028)
N = 200_000

def line(s=""):
    print(s)

def q(xs, ps=(0.1, 0.5, 0.9)):
    s = sorted(xs)
    return [s[min(len(s) - 1, int(p * len(s)))] for p in ps]

def lognorm_from_p10_p50_p90(p10, p50, p90):
    """Two-piece lognormal sampler matching p10/p50/p90."""
    sl = math.log(p50 / p10) / 1.2816
    sh = math.log(p90 / p50) / 1.2816
    def draw():
        z = random.gauss(0, 1)
        return p50 * math.exp(z * (sh if z > 0 else sl))
    return draw

# ----------------------------------------------------------------------------------------------------------------
line("=" * 110)
line("1. ENVIRONMENT FACTS (all [V] unless marked)")
line("=" * 110)
facts = [
    ("Kaggle /dev/shm 86G, overlay / 1.1T free, /kaggle/working 20G, nproc 46, RAM total 188G",
     "work_2026-10-23/research/own_results/qdebug_out/qwen-kaggle-debug.log lines 42-88"),
    ("RAM available at Qwen load 135.79 GiB", "work_2026-10-23/v4b_v5_commit/vllm_server.log l.62 (via forum2 7.5)"),
    ("exllamav3 1.6.5 ships cp312 linux wheels cu128 torch 2.8-2.11 (~160 MB each)",
     "gold2/integration/raw/exl3_releases.json"),
    ("wheels built on ubuntu-22.04 (glibc 2.35 OK) with cudaarch 7.5 8.0 8.6 8.9 9.0 10.0 12.0+PTX (sm_89 in)",
     "gold2/integration/raw/exl3_build.yml l.35,56"),
    ("kibuna/qw-mirror-d: 7 shards 52.33 GB + ngram_embedding 32.64 GB + mtp_hyper_connection_mixer_patch 13 MB",
     "gold2/integration/raw/kibuna_qw-mirror-d_files.txt"),
    ("tabby encodes string prompts with encode_special_tokens=True (chat-template tokens survive)",
     "gold2/integration/raw/tabby/backends_exllamav3_model.py l.1951-1971"),
    ("tabby loads the MTP draft with AUTOSPLIT before the TP trunk; draft cache 'must be same size as main cache'",
     "tabby backend l.1128-1160, 616-619; exl3 v1.6.3 generator.py l.84-90"),
    ("Qwen4ExpMTPModel caps supports_tp False; head input-combine is 'a semantic guess that must be confirmed by "
     "acceptance rate on the full model'", "gold2/integration/raw/exllamav3_architecture_qwen4_exp_mtp.py l.18-27, 114-120"),
    ("generator docstring: 'speculative decoding with many parallel jobs is likely not advantageous'",
     "gold2/miner-engine/raw/exl3/v1.6.3/exllamav3_generator_generator.py l.86"),
    ("open #474: native TP + MTP + concurrent long context -> all TP workers die, tabby often wedged at 503 "
     "(2 crashes / 3 attempts at 4 x 64.5K); turboderp: 'not a known bug'", "gold2/miner-engine/raw/exl3/issues/i474.md"),
    ("1.6.4 notes: 'Fix context overrun when requeuing and drafting is enabled' (kibuna's bundle is 1.6.3)",
     "gold2/miner-engine/raw/exl3/releases.jsonl"),
    ("under TP every rank preads n-gram rows from disk (tp_import forces stream_from_disk=True; ngram_ram ignored)",
     "gold2/integration/raw/exllamav3_modules_ngram_embedding.py l.192-232"),
    ("requeue every max_rq_tokens (=chunk 2048): pages released, recurrent checkpoint stashed, job re-admitted first",
     "exl3 v1.6.3 generator.py l.1799-1815, job.py l.1193-1260"),
    ("turboderp card: GPQA only for self-calibrated quants; the 3.05 plain quant kibuna mirrors has no quality number",
     "work_2026-10-27/forum2/web/readme_turboderp_fn_exl3.md l.17-47"),
    ("Rules: max 1 submission/day, 2 final picks", "work_2026-10-23/research/c8_verify/raw/page_rules.md l.66-68"),
    ("one pending submission at a time", "work_2026-10-24/gold/HANDOFF_GOLD.md l.193"),
    ("scoring turnaround 19-23 h this week (forum), task text 14-18 h", "forum2/FORUM_UPDATE_2026-10-27b.md s.1.5"),
    ("budget-model deltas get the x0.6 shrink unless stated", "work_2026-10-23/ENDGAME_ADDENDUM_R2_2026-10-23.md l.7"),
]
for f, src in facts:
    line(f" - {f}\n     [{src}]")

# ----------------------------------------------------------------------------------------------------------------
line()
line("=" * 110)
line("2. PER-RANK VRAM FIT, 4x L4 (22.49 GiB each) [M from V sizes/config]")
line("=" * 110)
GiB = 1024 ** 3
usable = 22.49 * GiB - 0.55 * GiB           # CUDA context of the TP worker on each card [U]
shards = 8494539639 + 8175800810 + 4 * 8175819368 + 2959581433  # model-0000{1..7} exact sizes [V]
mtp_w = 1.3e9                                # MTP block: 512-expert MoE layer + QSA layer at mtp_bits 3 [M]
embed_off = 0.8e9                            # input embedding held in host RAM by exllamav3 [U]
trunk_per_rank = (shards - mtp_w - embed_off) / 4
gdn_per_rank_per_slot = 36 * 48 * 128 * 128 * 2 * 2 / 4   # fp16, two rows per slot, heads split over 4 ranks [V cfg]
work = 1.5 * GiB                             # activations / Triton workspace / TP pinned staging [U]
master_ctx_gpu0 = 0.5 * GiB                  # master process also holds a CUDA context + the autosplit draft [U]
line(f" checkpoint shards {shards/1e9:.2f} GB; trunk per rank ~{trunk_per_rank/1e9:.2f} GB; MTP draft on GPU0 "
     f"~{mtp_w/1e9:.1f} GB")
KVB = {"16,16": 2048, "8,8": 1024, "6,6": 768, "4,4": 512}  # K+V bytes / token / QSA layer (2 kv heads x 256) [V cfg]
PLANES = 320                                 # fp16 indexer raw key 128 + pooled 32 values [V cache_qsa.py]
line(f" {'cache':6} {'GPU1-3 pool':>12} {'GPU0 pool (+draft)':>19} {'pool':>9}  24x60K  24x81,920  max seqs @81,920")
for mode, kv in KVB.items():
    per_layer = kv + PLANES
    free_r = usable - trunk_per_rank - work - 24 * gdn_per_rank_per_slot
    free_0 = free_r - mtp_w - master_ctx_gpu0
    pool_r = free_r / (3 * per_layer)        # 12 QSA layers -> 3 per rank
    pool_0 = free_0 / (4 * per_layer)        # 3 trunk QSA layers + the draft's own full-size cache layer
    pool = min(pool_r, pool_0)
    line(f" {mode:6} {pool_r/1e6:10.2f}M {pool_0/1e6:17.2f}M {pool/1e6:8.2f}M  {'fits' if pool >= 24*60000 else 'NO':>6}"
         f"  {'fits' if pool >= 24*81920 else 'NO':>9}  {int(pool // 81920):>4}")
line(" v7 reference: vLLM pool 1,231,485 tokens with admission of whole sequences [V HANDOFF l.276]")
line(" Reading: 8,8 gives a pool about v7's size (not miner_facts' 2.1M, which left out the fp16 indexer planes and")
line(" the full-size MTP draft cache on one GPU). 24 x 81,920 only fits at ~4,4. Memory is NOT the first blocker.")

# ----------------------------------------------------------------------------------------------------------------
line()
line("=" * 110)
line("3. CALENDAR: P(an EXL3 draw is SCORED by 11-01 23:59 UTC | the stack works and Eesh OKs it) [M]")
line("=" * 110)
# t = hours after Sat 10-31 00:00 UTC; 11-01 23:59 = 48.0
def calendar(policy, p_attempt_pass=0.5, max_attempts=3, n=100_000, tat=(14, 23)):
    ok = 0; never = 0
    for _ in range(n):
        r = random.random()
        reset = 0.0 if r < 0.6 else (7.0 if r < 0.8 else 24.0)       # Sat 00:00 [U, Eesh: 'Saturday'] / later
        start = reset + (1.2 if random.random() < 0.5 else 0.0)       # 2-concurrent-GPU-session limit [U]
        t = None
        for k in range(max_attempts):
            done = start + 1.5 + 3.0 * k                              # 80-90 min commit; 1.5 h fix between tries
            if random.random() < p_attempt_pass:
                t = done + 0.5; break                                 # readout + Eesh OK
        if t is None:
            never += 1; continue
        T2 = random.uniform(*tat)
        if policy == "EXL3_is_S1":
            sub = t                                                   # Saturday's slot (v7.3 S1 displaced)
        else:                                                         # v7.3 S1 first (runbook), EXL3 = S2
            s1_sub = reset + 1.5 + 0.5
            s1_done = s1_sub + random.uniform(*tat)
            day_of_s1 = math.floor(s1_sub / 24)
            sub = max(t, s1_done, 24.0 * (day_of_s1 + 1))
        if sub + T2 <= 48.0:
            ok += 1
    return ok / n, never / n
for tat in ((14, 18), (19, 23)):
    for pol in ("EXL3_is_S1", "EXL3_after_v73_S1"):
        for pa in (0.35, 0.5, 0.7):
            p, nv = calendar(pol, pa, tat=tat)
            line(f" scoring {tat[0]}-{tat[1]} h  policy {pol:18} p(pass/attempt) {pa:.2f}: P(scored by 11-01) {p:.2f}"
                 f"  (never passes in 3 tries {nv:.2f})")
line(" Reading: at most ONE EXL3 draw can be scored by 11-01. As S1 it displaces v7.3's Saturday draw (v7.3 is then")
line(" left with one pre-deadline draw + the blind 11-02 slot); as S2 it lands in the last hours of 11-01 or after,")
line(" and v7.3 loses its second draw (the best-of-2 bonus, ~0.9 pts at sd 1.65, wildcard note).")

line()
line(" Quota (30 h/week from the reset, 4xL4 bills 2x) [V HANDOFF_GOLD l.190; HANDOFF runbook]:")
book = [("rows8 Kaggle bench", 2.8), ("v7.3 commit G-C", 3.0), ("v7.4 commit (if rows8 passes)", 3.0)]
for i in (1, 2, 3):
    tot = sum(h for _, h in book) + 3.2 * i
    line(f"   runbook {sum(h for _, h in book):.1f} h + {i} EXL3 commit tries x 3.2 h = {tot:.1f} of 30 h")
line("   Quota is NOT binding; wall clock and the 1/day + one-pending rule are.")

# ----------------------------------------------------------------------------------------------------------------
line()
line("=" * 110)
line("4. GAIN IF SHIPPED (public points over v7) [M]")
line("=" * 110)
R_cal = lognorm_from_p10_p50_p90(0.87, 1.09, 1.35)    # miner-engine P1 MTP2 Q8 C24, anchor X1 calibrated [V output]
R_raw = lognorm_from_p10_p50_p90(1.21, 1.40, 1.62)    # same, uncalibrated bottom-up [V output]
R_nomtp = lognorm_from_p10_p50_p90(0.58, 0.72, 0.88)  # P1 without MTP [V output]
q_draw = lognorm_from_p10_p50_p90(0.90, 1.20, 1.55)   # FN/27B per-output ARC accuracy, unconstrained [U miner_facts]

def w1_grid(deep, fast):
    """wildcard w1 hybrid table, alpha 0.728, deltas vs 34.72 [V w1_elasticity_output.txt]."""
    D = [1.0, 1.5, 2.0]; F = [1.0, 1.5, 2.0, 2.7, 4.0]
    G = [[0.00, 2.69, 4.88, 7.19, 9.23], [5.64, 9.68, 13.36, 16.17, 17.56], [10.53, 16.03, 21.51, 24.36, 24.66]]
    def axis(v, A):
        lv = math.log(max(v, 1e-6))
        if v <= A[0]:
            return 0, (lv - math.log(A[0])) / (math.log(A[1]) - math.log(A[0]))
        for i in range(len(A) - 1):
            if v <= A[i + 1]:
                return i, (lv - math.log(A[i])) / (math.log(A[i + 1]) - math.log(A[i]))
        return len(A) - 2, 1.0
    i, a = axis(deep, D); j, b = axis(fast, F)
    g00, g01, g10, g11 = G[i][j], G[i][j + 1], G[i + 1][j], G[i + 1][j + 1]
    return (1 - a) * (1 - b) * g00 + (1 - a) * b * g01 + a * (1 - b) * g10 + a * b * g11

def gold34(deep, R, coef):
    """GOLD_TRACK_PLAN 3.4 token model: 0.174 pts per output-solve, 5.5M tokens at 5.73 solves/1M, 0.55x beyond."""
    T0, lam = 5.5, 5.73
    T = T0 * R
    S = lam * deep * (min(T, T0) + 0.55 * max(T - T0, 0.0))
    return coef * (S - lam * T0)

res = {"gold34": [], "w1_shrunk": [], "w1_raw": []}
gated = {"gold34": [], "w1_shrunk": [], "w1_raw": []}
for _ in range(N):
    mtp_ok = random.random() < random.uniform(0.5, 0.8)       # MTP under TP works at C24 [U]
    if mtp_ok:
        R_eng = R_cal() if random.random() < 0.7 else R_raw()  # batched anchor X1 weighted 0.7 [M]
    else:
        R_eng = R_nomtp()
    R_eng *= random.uniform(1.00, 1.08)                        # cheaper prefill for 6B-active [M/U]
    # crashes (#474 class): Poisson over the ~4.35 h Qwen window; each ~10 min restart + lost in-flight traces
    lam_h = math.exp(random.uniform(math.log(0.02), math.log(0.5)))
    k = 0; t = random.expovariate(lam_h)
    while t < 4.35:
        k += 1; t += random.expovariate(lam_h)
    R_eff = R_eng * max(0.3, 1 - k * random.uniform(0.10, 0.16))
    startup_fail = random.random() < 0.10                      # tabby not healthy by +30 min -> v7 vLLM fallback
    s = random.uniform(1.25, 1.6)                              # FN thinks s x longer [V AA 108k/67k; M]
    trunc = random.uniform(0.73, 0.82)                         # cap 61,440 truncation [V cap_scaling_output.txt]
    tokf = 1.0 + 0.2 * (s - 1.0)                               # 1.10x at s 1.5 [V cap_scaling_output.txt]
    quant = random.uniform(0.93, 1.00)                         # 3.05 plain quant, no published quality [U]
    a = q_draw() * trunc * quant                               # per-output solve ratio at the same cap
    deep = a / tokf                                            # solves per token ratio
    if startup_fail:
        deep, R_eff = 1.0, 0.88                                # v7 on a late start (-12% tokens)
    coef = 0.174 * random.uniform(0.65, 1.35)                  # GOLD 3.4 coefficient, +-35% [V l.723]
    g = {"gold34": gold34(deep, R_eff, coef),
         "w1_shrunk": 0.6 * w1_grid(deep, R_eff),
         "w1_raw": w1_grid(deep, R_eff)}
    R_meas = R_eng * random.uniform(0.92, 1.08)                # what a 40-min commit smoke would show
    ship = mtp_ok and R_meas >= 1.0 and not startup_fail
    for kk, v in g.items():
        res[kk].append(v)
        if ship:
            gated[kk].append(v)

for kk in res:
    a = res[kk]; b = gated[kk]
    p5a = sum(1 for v in a if v >= 5) / len(a); p5b = sum(1 for v in b if v >= 5) / len(b)
    qa = q(a); qb = q(b)
    line(f" {kk:10} all draws  p10/p50/p90 {qa[0]:+6.2f} {qa[1]:+6.2f} {qa[2]:+6.2f}  mean {sum(a)/len(a):+5.2f}  P(>=+5) {p5a:.3f}")
    line(f" {'':10} commit-gated (MTP ok, smoke >= 1.0x; {len(b)/len(a):.2f} of draws) p10/p50/p90 "
         f"{qb[0]:+6.2f} {qb[1]:+6.2f} {qb[2]:+6.2f}  mean {sum(b)/len(b):+5.2f}  P(>=+5) {p5b:.3f}")
line(" gold34 = GOLD_TRACK_PLAN 3.4 token model (reproduces v5 34.44); w1_shrunk = wildcard w1 grid x0.6 per the")
line(" addendum rule; w1_raw = wildcard grid as printed (no shrink, optimistic bound).")

# what it takes
line()
line(" What +5 needs (deep = solves-per-token ratio, R = Qwen token-supply ratio) [M]:")
for R in (1.0, 1.3, 1.62, 2.0):
    lo, hi = 0.5, 4.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if gold34(mid, R, 0.174) >= 5: hi = mid
        else: lo = mid
    d_g = hi
    lo, hi = 0.5, 4.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if 0.6 * w1_grid(mid, R) >= 5: hi = mid
        else: lo = mid
    d_w = hi
    line(f"   R {R:4.2f}: gold34 needs deep >= {d_g:4.2f} (FN q >= {d_g*1.10/0.78:4.2f});  w1_shrunk needs deep >= {d_w:4.2f}"
         f" (q >= {d_w*1.10/0.78:4.2f})   [q = deep x 1.10 tokens/output / 0.78 truncation]")
line("   FN q prior p90 is 1.55 [U miner_facts]; no primary source has any FN ARC-AGI-1/2 score [V arcprize JSON].")

# ----------------------------------------------------------------------------------------------------------------
line()
line("=" * 110)
line("5. P(a HEALTHY scored draw of P1 exists by 11-01 23:59 UTC) [M; every factor U]")
line("=" * 110)
chain = [
    ("Eesh OKs the CPU builder-kernel push (cp312 exllamav3 1.6.5 + torch cu128 + tabby deps) and the work", 0.80, 0.60, 0.95),
    ("bundle + ~550-800 lines + mock tests ready by Fri 10-30", 0.85, 0.70, 0.95),
    ("stack works on Kaggle 4xL4 within 3 commit tries (load, TP native, MTP-under-TP, n-gram pread, client)", 0.50, 0.30, 0.70),
    ("smoke shows >= 1.0x of 391 tok/s, so it is worth a slot (P1 calibrated p50 1.04-1.09)", 0.60, 0.45, 0.75),
    ("Eesh gives it Saturday's slot ahead of v7.3 S1 (no quality evidence; every miner says do not port)", 0.30, 0.10, 0.60),
    ("calendar: scored by 11-01 given Saturday's slot (section 3)", 0.85, 0.70, 0.95),
    ("scored run healthy: no wedged TP (#474), load inside the deadline, 12 h not overrun, no scorer incident", 0.75, 0.60, 0.88),
]
pc = pl = ph = 1.0
for d, c, lo, hi in chain:
    pc *= c; pl *= lo; ph *= hi
    line(f" {c:.2f} ({lo:.2f}-{hi:.2f})  {d}")
line(f" PRODUCT central {pc:.3f}   low {pl:.4f}   high {ph:.3f}")
mech = pc / chain[4][1]
line(f" Mechanical (if Eesh always gave it Saturday's slot): {mech:.3f}")
