# FORGE 2 miner: S2 micro-levers (2026-10-30)

Research only. Nothing was pushed, submitted, rented or edited in the pipeline. CPU work: four small sims (seconds to
~6 min, single core). Paths are relative to the repo root unless they start with `s2-micro/` (= this folder).

## 0. Bottom line

- **Every parked micro-lever is ~0 for the final score.** The best one, EOR-safe under TB, is worth about +0.01
  unconditional (+0.04 if it ships). Warm compile cache, spec3d and NCCL are +0.001 to +0.005. None of them justifies
  any extra risk to S1 or to the S2 plan.
- **The structural reason: a lever that only reaches S2 is worth about half its per-draw gain.** The final score is
  the max of 2 picks, and S1 (v7.4) is the other pick. For d well below the draw sd, E[max(A, B+d)] - E[max(A, B)] is
  0.50-0.54 d (`s2-micro/s2_value_and_x1tk_output.txt` (1)). A broken S2 costs 0.15-0.33 pts, because the picks then
  fall back to a v7 draw.
- **Micro-levers only matter in the X1-T-K NO-GO branch.** On GO, S2 is the T twin under Eesh's approved rule 2. Every
  micro-lever build also sits outside rule 3, so it needs Eesh's explicit OK.
- **Keep X1-T-K. Do not drop it to fund probes.**
  - X1-T-K is worth +0.02 to +0.06 in the final (twin in S2, speed rule included) and needs no new approval.
  - Dropping it frees ~12 quota h. The best use of that quota (EOR + WCC in one S2 build, or the spec3d/NCCL chains)
    returns at most ~+0.02.
  - EOR fits in the spare quota of the NO-GO branch anyway.
- **#4 eor-retune DOES apply to TB, but only its safe subset.** The subset is sweep 12 to 6 min and admit 20 to 10 min,
  with the cap factor kept at 0.85.
  - Under TB, every forced commit is inline. So in the base the sweep finds nothing in flight (swept 0.0 in both
    engines), and the last ~16 min are mostly idle slots.
  - Gain per draw on v7.4: +0.07 at nominal speed, +0.10..+0.12 at 0.85x / 1.15x / 1.25x speed. There are 0 swept
    and 0 lost commits.
  - It is negative if TB is off (-0.03, 11-17 lost sweeps), and there is no runtime guard without a qwen_phase.py
    edit.
  - The f1.0 part is dead under TB: with no prefix cache, every swept trace re-prefills in full.
- **New fact: no Kaggle commit test can see EOR.** The G-C commit run uses its own margins (`--sweep-margin 480
  --admit-margin 300` in the commit string). The rerun literal is never executed in commit mode, so an EOR build's
  own G-C is only another health sample of v7.4 code.

## 1. Saturday quota and S2 window, as they bind these levers

- **Quota:** 30 h. Wave 1 is ~20.7 h (v73 3 + v74 3 + rows8 2.8 + x1t 11.9) and NTL takes up to 5.4 h, which leaves
  ~3.9 h. That fits exactly one 3 h G-C, and only if no noTB commit, twin G-C or repush is needed. In the NO-GO branch
  P(fits) is about 0.77.
- **Timing:** S1 lands Sun ~04:00+ (24 h+ turnaround), and S2 is submitted then. An S2 build must have passed its own
  G-C by about Sun 02:00 UTC.
  - Free GPU slots exist from Sat ~08:00, after x1t lands. Calendar time is not binding; quota and approval are.
- **Approval:** none of these builds is "a further draw of the best healthy config" (rule 3). Each needs Eesh's
  explicit OK before S2.

## 2. Levers

### 2.1 #4 eor-retune, safe subset, under TB (build "v74e" / "v73e")

- **Mechanism:**
  - qwen_phase.py sizes every request's thinking cap so that it ends before sweep_at:
    `cap_time = (sweep_at - now - 60) x rate x 0.85` (line 664). The rate counts thinking tokens over the whole
    request time (line 712), so it already carries the answer time.
  - Under TB the forced commit is decoded in place. Requests therefore finish by themselves before the sweep, and the
    12-min sweep window plus the 20-min admit margin are mostly idle slots.
  - Moving to sweep 6 / admit 10 admits ~4-10 more outputs and lets late requests think longer.
- **Build-time patch:** append ` --sweep-margin 360 --admit-margin 600` to the RERUN qwen_extra literal of S1's TB
  build (v74_build or v73_build, cell 11).
  - No qwen_phase.py edit: the embedded sha stays 2c8e552c and the holder 3e93158a.
  - The commit string stays byte-identical. Both are existing CLI args (qwen_phase.py lines 1844-1845, 1880-1881).
  - build_hybrid has no EOR flag (it was never implemented), so this is a copy of the build dir plus a one-line edit,
    or a new build flag. Either is pipeline work for the owner, not done here.
- **Evidence (paired sims, CPU):**

  | Run | Speed | Gain | Swept / lost |
  |---|---|---|---|
  | tb3 copy, TB world (`s2-micro/eor_tb_sim_output.txt`, N=120, C1 0.19 pts/solve) | 1.0 | +0.364 +- 0.046 solves = **+0.069** | 0 / 0 |
  | same | 0.85 / 1.15 / 1.25 | +0.102 / +0.101 / +0.124 | 0 / 0 |
  | same | 0.5 (slow host) | +0.215 | 0 / 0 |
  | Calibrated engine qb_engine, TB (`s2-micro/qb_eor_wcc_check_output.txt`, N=40) | 1.0 | +3.90% tokens (SE 0.08%), outputs 107.4 -> 117.4 | 0 / 0 |
  | Slow hosts, calibrated engine (`s2-micro/qb_eor_slowhost_output.txt`) | 1.25x-2x slower | +4.2..+5.0% tokens | 0-0.3 lost |
  | same | 3x slower (extreme) | +2.8% tokens, but outputs 48.0 vs 49.7 | 8.8 lost |
  | **Downside, TB off** (engine death -> plain restart, or a guard flip), tb3 v7 world | 1.0 | -0.030 | lost 2.6 -> 16.9 |
  | same, calibrated engine v7 mode | 1.0 | outputs 94.6 -> 92.2 | 11.0 lost |

  - The C2 token conversion on the calibrated engine (+0.11 for +3.9%) overstates the value, because late tokens go
    to short-cap forced commits. Use the tb3 value numbers.
- **Corrected EV on v7.4 (TB on):** per draw +0.08 central (+0.03..+0.12).
  - Adjusted for P(TB off in a scoring run | G-C showed TB on) of ~0.04: +0.076.
  - Final value if it ships (S2 only): +0.038 (+0.015..+0.06).
  - Unconditional: x P(ship) 0.30 = about +0.011.
- **P(ship by S2) ~0.30** = S1 is a TB build 0.9 x no twin ships 0.8 x quota 0.77 x Eesh OK 0.7 x engineering + G-C
  0.85 (rounded).
- **Cost:**
  - 3 quota h for its own G-C. Eesh could waive it, because the G-C cannot see the change.
  - $0.
  - ~2 eng h before Saturday: the build copy, the diff check, the argparse check and a FakeServer TB rerun test at a
    compressed clock.
- **Decisive gate (pre-register before any result):**
  - CPU:
    - the notebook differs from S1's build only in the rerun literal;
    - argparse gives sweep_margin 360 and admit_margin 600;
    - the commit string is byte-identical;
    - the mock TB rerun shows 0 'sweep timed out' and no in-flight loss against a 12/20 control.
  - Kaggle (Sat, after the X1TK verdict is NO-GO or INVALID and S1 is decided):
    - its own G-C reads PASS with the base build's exact readouts (`v8_commit_readout.py --mode off --expect-route-order
      r1 --inline-commit` (+ `rows8_commit_check.py`));
    - TB_ONLY or any TB-off line is a kill.
- **Kills:**
  - S1 is a noTB build (EOR is negative there; never put it into v73notb/v74notb);
  - S1's or its own G-C shows TB off;
  - a T twin ships (S2 is taken);
  - less than 3 h of quota after the S1-path contingencies;
  - no OK from Eesh by Sun ~00:00 UTC.
- **Verdict:** the only micro-lever with a visible sign and no Kaggle-quota probe. Still ~+0.01. Offer it to Eesh as
  optional; do not build anything that touches S1.

### 2.2 admit-10-only (the robust half of #4)

- Rerun literal ` --admit-margin 600` only.
- **Evidence:** TB +0.018 (x1.0), +0.016..+0.061 across speeds. v7 world +0.006..+0.037 with 0-1 lost. Calibrated engine
  +1.40% tokens.
- **EV:** +0.018 per draw, final +0.009 if shipped, ~+0.003 unconditional.
- It is the zero-downside variant if Eesh wants none of the TB-off risk. It costs the same G-C. **~0.**

### 2.3 #6 warm-compile-cache

- **Mechanism:** v7's server start is 386 s (vllm_server.log 20:55:25 -> 21:01:51), of which torch.compile is 154 s
  for the backbone and 10 s for the eagle head ("init engine ... 290.19 s (compilation: 166.03 s)") plus a 91 s
  profiling/warmup run. A preloaded AOT/inductor cache saves ~3.9-4.8 min of the ~270-min Qwen window
  (`work_2026-10-27/forge/verify/warm-compile-cache/wcc_verify_output.txt`).
- **Evidence:**
  - Calibrated engine, server up 4.4 min earlier: +1.70% tokens (SE 0.05%) = +0.048 (`s2-micro/qb_eor_wcc_check_output.txt`).
  - tb3 "REALQ + compile cache -3.8": +0.21 solves = +0.04.
  - The KV side effect is ~0 (warm-cache-skeptic/wc4: +0.19%).
  - Stacked with EOR: +5.76% tokens.
- **Build-time:** yes, as a new cell before the run cell that untars a builder kernel's output into ~/.cache/vllm
  (+ ~/.triton), plus a new kernel_source in the metadata. No qwen_phase.py edit.
  - It needs a BUILDER kernel that starts S1's exact TB server AND the plain server (they have different cache hashes,
    HANDOFF defect 2) on /tmp/qwen and saves the caches.
  - Cache keys depend on the model path. If the storage copy to /tmp/qwen fails, the cache simply misses (a cold
    compile, no harm).
- **Side benefit:** a warm plain restart (~150-200 s) would fit inside RESTART_S 360, and it lowers the 2a risk on slow
  hosts. Both are rare events.
- **EV:** per draw +0.045 (+0.03..+0.06); final +0.022 if shipped; P(ship) ~0.2 (builder 0.7 + G-C 3.0 = 3.7 quota h,
  over the ~3.9 h spare with no margin; the cache load cannot be tested on CPU) = ~+0.005 unconditional.
- **Gate (FORGE #6):**
  - 'Directly load AOT compilation' for the backbone AND the eagle_head in its own G-C;
  - server up <= 150 s;
  - KV pool >= 1,231,485 tokens;
  - all v7.4 G-C checks PASS.
- **Kills:** no cache hit in the G-C, quota, or no Eesh OK. **~0.**

### 2.4 #7 spec-verify-attn-3d

- **Mechanism:**
  - vLLM 0.27.1 sends every MTP verify batch (q_len 3) to the 2D Triton kernel (`use_3d` is False whenever
    max_seqlen_q > 1).
  - The patch: split-KV 3D + BLOCK_M 32 for 1 < q_len <= 4.
  - `tuned_large_head` is B200-only (capability family 100), so on L4 the patch condition holds. seq_threshold_3D =
    128 // 1 KV head = 128 >= 72 query tokens.
- **Evidence:**
  - The KV term is 32-35% of a Kaggle step (`forge/verify/spec3d/v2_out.txt`, `forge/skeptic-spec-verify-attn-3d/sk3_output.txt`).
  - The 2D path already reads 156 GB/s per pass-equivalent. If it reads 2 passes, that is ~305 GB/s, at the L4 peak,
    and leaves no room (`v4_bandwidth_check.txt`).
  - At kernel ratio r 0.60: +16% decode, +9-10.5% tokens, +0.27. At r 0.85: +0.09.
  - The expected outcome (0.64-1.1) is above the 0.60 gate. P(G-S pass) ~0.15, P(A/B >= +10% | G-S) ~0.5.
- **Build-time:** yes. A cell after `/tmp/qenv_ok` would apply the sha-checked OLD -> NEW replacement of
  `attn_spec3d_bench.py` to the venv's `triton_unified_attention.py`, with no qwen_phase.py edit.
  - The probe itself is NOT ready: it slices a fused kv tensor, and FORGE's G-S asks for the real KV layout plus an
    fp32 teacher-forced reference first.
- **Cost:**
  - probe ~1.3 quota h (L4x4 bills 2x), engine A/B ~1.5 h and own G-C 3 h: ~5.8 quota h, more than the spare unless
    X1-T-K is dropped;
  - 6-8 eng h.
- **EV:**
  - if every gate passes, +0.24 per draw (+0.18..+0.40);
  - expected per draw +0.016;
  - P(ship by S2) ~0.02;
  - unconditional final ~+0.002.
- **Gate:** G-S as in FORGE 3 (<= 0.60 at 39K and 60K, max|d| <= 3e-2, no NaN), then stock/patched/stock >= +10% gen
  tok/s with acceptance within +-0.02, then its own G-C.
- **Verdict: dead for 11-02.**

### 2.5 #8 nccl-p2p-probe / NCCL env

- **Mechanism:** v7's log says "Custom allreduce is disabled because it's not supported on more than two PCIe-only
  GPUs" and uses PYNCCL (`work_2026-10-23/v4b_v7_commit/vllm_server.log` l.42-46).
  - That rule disables custom AR for >2 PCIe GPUs whatever the P2P status, so the line says nothing about P2P.
  - If P2P worked, NCCL would already use it by default on a flat root bus. The remaining upside is SHM/protocol
    tuning: realistic +0.03..+0.16 (`forge/skeptic-nccl/sk_nccl_bounds_output.txt`); comm is <= 19-23% of a step
    (`forge/verify/nccl-p2p-probe/vn1_output.txt`).
- **Forum 753315 makes it worse, not better:** inter-GPU speed varies up to 10x by host. A probe on one host does not
  transfer to the scoring host, and an env tuned on one host can hurt on another.
- **Build-time:** yes, via the existing `--server-env` JSON in both qwen_extra strings, with no qwen_phase.py edit.
- **EV:** per draw +0.02..+0.04 expected (+0.08 if a variant passes G-N and the A/B); P(ship) ~0.03; unconditional
  final ~+0.001.
- **Cost:** probe ~0.5-1.3 quota h, A/B 1.5 h, G-C 3 h.
- **Gate:** G-N (FORGE 3).
- **Verdict: dead for 11-02.**

### 2.6 #4's f1.0 part (cap factor 1.0) under TB

- **Evidence:**
  - tb3 TB world: +0.003 at x1.0 with 11.9 lost sweeps; -0.022 at x0.85; +0.15..+0.17 at x1.15/1.25.
  - v7 world: -0.017..-0.051 with ~20 lost sweeps.
  - Without a prefix cache, every swept trace re-prefills in full.
- **Verdict: dead.**

### 2.7 Other parked items, checked

- **vLLM `--watermark 0.05`** (qb3 aside, +0.58% tokens = +0.016 under TB): this is a server CLI argument. qwen_phase
  builds the server argv itself, and only `--server-env` passes through, so it cannot be a build-time patch. Dead.
- **qwen_phase defect 2 as a build-time patch** (RESTART_S 360 -> 480 in the embedded copy, QWEN_TEMP-style):
  - a death in that window loses its in-flight keys either way, so the fix only avoids a futile restart;
  - P(engine death) x window ~0;
  - it would change the embedded sha and need its own G-C. Dead.
- **Defect 1:** commit-only (the rerun has no --abort-at). It is irrelevant to scoring.
- **qwen_end +5 min:** tb3 +0.24 solves = +0.05, but it is on FORGE's Do-not list. The forum's infra degradation argues
  for keeping every end buffer. Dead.
- **TB budget > 61K, C24 stagger, WP-F replay:** resolved or measurement-only (HANDOFF 10-27 critic (4)+(5b);
  FORGE 4). Not levers.

## 3. X1-T-K: keep or drop (12 quota h)

- **Model** (`s2-micro/s2_value_and_x1tk.py`):
  - prior over the true T 1.0 effect m;
  - P(GO | m) from `x1t_kaggle/x1tk_power_output.txt`;
  - Q_true ~ U(0.89, 0.96) (MTP acceptance 2.54 -> 2.26-2.42);
  - the speed rule rho x Q >= 1.10;
  - twin G-C 0.9;
  - points 0.7 x (mQ - 1) / 0.25.

  | Prior | P(GO) | P(twin ships) | Per draw | Final (S2 only) |
  |---|---|---|---|---|
  | Skeptical | 0.19 | 0.14 | +0.038 | **+0.019** |
  | Neutral | 0.28 | 0.22 | +0.122 | **+0.061** |

- **Dropping it buys:** P(no twin) 1.0 instead of ~0.8 and quota for the EOR G-C at ~0.95 instead of ~0.77.
  - That lifts EOR from ~+0.011 to ~+0.019.
  - Spending the rest on WCC + spec3d + NCCL adds <= +0.01, because only ONE build can be S2.
  - **Net about -0.02 to -0.05. Keep X1-T-K.**
- **Quota priority on Saturday:**
  1. S1-path contingencies (noTB, repush);
  2. the twin G-C on GO;
  3. an EOR G-C on NO-GO / INVALID, only with Eesh's OK.
- **Minor finding, the speed rule's Q source:**
  - `v8_tests/t_speed_check.py` reads Q from decode tok/s across two G-C runs first, and those run on different Kaggle
    hosts (forum: hosts differ by ~30%, extreme 3x). The MTP acceptance length (its fallback, path 2) is host-free and
    is exactly the T effect.
  - With a host sd of 0.12 the tok/s path blocks ~15% of good twins and passes some bad ones. The EV difference is
    small: +0.001..+0.006 for acceptance-first.
  - Any change must be pre-registered before Saturday and needs the pipeline owner + Eesh. It is NOT edited here.

## 4. Files (all new, this folder)

| File | What it is |
|---|---|
| `eor_tb_sim.py`, `eor_tb_sim_output.txt` | EOR variants on the verify lens's tb3 copy, TB world and v7 world, 5 speeds, N=120 paired |
| `qb_eor_wcc_check.py`, `qb_eor_wcc_check_output.txt` | EOR and WCC on the calibrated qb_engine, TB and v7 modes, N=40 |
| `qb_eor_slowhost.py`, `qb_eor_slowhost_output.txt` | EOR under TB on 1.25x-3x slower hosts |
| `s2_value_and_x1tk.py`, `s2_value_and_x1tk_output.txt` | the S2-only factor, the broken-S2 cost, and the X1-T-K EV |
