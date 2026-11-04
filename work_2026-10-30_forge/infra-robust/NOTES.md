# MINER infra-robustness (forge 2, 2026-10-30)

Question: how much would a degraded Kaggle host (slow dataset / notebook-output IO, slow model IO, slow inter-GPU
links) cost v7.4, and are there zero-risk mitigations? Research only. Nothing was pushed, submitted or rented, and no
pipeline file was edited. CPU work was log parsing only.

Scripts in this folder (standard library, CPU only, run with `python -X utf8 <script>` from anywhere):
- `dump_log.py <kaggle log> [--grep RE] [--skip-server]`: flattens a Kaggle notebook log to `t stream text`.
- `nvarc_start.py`: NVARC start-up timeline of the v4-v7 commit runs.
- `server_startup.py`: per-stage vLLM start-up for all 17 server logs on disk (Kaggle + rental).
- `host_health.py <out_dir>...` / `--selftest`: host-health readout for any Kaggle output dir (section 7).
- `infra_ev.py`: the cost and EV arithmetic of sections 4-5.

## 0. Bottom line

- **v7.4 is already hardened against slow IO.** At the NVARC -> Qwen switch nothing big is read from `/kaggle/input`:
  - the 27B weights were copied to local `/tmp/qwen` about 5-6.5 min into the run (the v6 "storage insurance");
  - the vLLM venv was built in the background starting at t = 15 s;
  - every deadline is anchored at cell 1, so a slow phase only eats its own time and can never overrun.
- **The cold server start (~400 s) is CPU-deterministic, not IO-bound.** In 8 cold starts on 8 Kaggle sessions
  (10-23..10-27):
  - torch.compile took 153-156 s and the warm-up run 88-92 s every time;
  - weights loaded in 2.8-2.9 s from the copy (35-66 s straight from NFS).
  - Only a warm compile cache shortens the start (+0.05..0.07), and it cannot ship by S2.
- **Biggest residual exposure: a slow inter-GPU link in the Qwen phase.**
  - A 10x slower link costs about **-1.5 pts** (range -0.3..-1.9 at C2's conversion, up to -4 at model scale).
  - At P ~0.07 per run that is about **-0.10 per draw**.
  - No zero-risk fix exists. No NCCL env setting is safe without measuring, and a measure-then-choose probe needs a new
    build, its own G-C and Eesh's OK.
- **Total expected infra cost per v7.4 draw vs a perfect host: about -0.13 pts.** That is already inside v7's draw band to
  the extent the host mix is unchanged.
- **Recommendation: no infra build for S2.** Every candidate mitigation is worth <= +0.02 per draw before P(ship), and
  S2 should stay a further draw of S1's certified build.
- **One zero-cost tool for Saturday: `host_health.py`.** It diagnoses a 2a-only G-C FAIL (IO vs engine) in a minute, and
  it flags host-confounded speed comparisons (the T-twin Q). Selftest: 8/8 real healthy runs are flag-free.

## 1. What v7.4 reads, from where, and when

Mount types are the v6/v7 commit logs' own `[storage]` line (`work_2026-10-23/v4b_v7_commit/arc-agi2-hybrid-v4b.log`,
t 1543.7). Sizes come from `work_2026-10-27/INPUTS_CHECK.md` section 2.

| Input | Size | Mount (v7 log) | Read when | On a critical path? | Already in place |
|---|---|---|---|---|---|
| sorokin unsloth utility script (NVARC's whole py3.11 stack: torch 2.8, nvidia libs, unsloth...) | 9.31 GB, 44,148 files | kernel output, on PYTHONPATH (same class as the vLLM bundle: `fuse.gcsfuse kaggle-script-versions`) | notebook start: the main process plus **4 serialized rank imports** (rank k waits for `/kaggle/worker{k-1}`, the "Unsloth patching" fix in starter.py) | **YES, NVARC start** | nothing (see L9) |
| sorokin 4B NVARC model | 7.27 GB | Kaggle Model, NFS | rank 0 cold read 49-73 s; ranks 1-3 hit the page cache in 1-3 s | rank 0 only | NFS fills the page cache |
| our vLLM bundle (python312.tar.gz + 198 cp312 wheels) | ~3-4 GB | `fuse.gcsfuse kaggle-script-versions` | background `tar` + `pip install`, nice 10, from t = 15 s (cell 1) | no: ~7 h of slack; cell 11 waits 900 s more, then skips Qwen | yes |
| Qwen3.8-27B-FP8 (mikedan7) | 28.77 GiB, 82 files | Kaggle Model, `nfs 192.168.x.2:/data/kagglesdsdata/models/...` | copied to `/tmp/qwen` once NVARC is on all 4 GPUs + 60 s (292-312 s after cell 1), 8 streams, ionice idle | **no** in a rerun (window ~413 min); in a COMMIT run the window is only ~20 min (section 3) | yes (v6 storage insurance; cell 11 uses the copy only if rc 0 and every size matches, else it kills the copy and reads NFS) |
| `/tmp/qwen`, `/tmp/qenv` at the switch | n/a | `overlay on /` (local disk) | vLLM load | yes, but local and page-cached: weights 2.8-2.9 s (v6/v7) | yes |

RAM headroom:
- Kaggle 4x L4 has 188 GB RAM (182 free), 46 CPUs and /dev/shm 86 GB, from the 10-07 qdebug run
  (`work_2026-10-23/research/own_results/qdebug_out/qwen-kaggle-debug.log`, t 3.5).
- The page cache held the whole 28.77 GiB copy through about 20 min of 4-rank NVARC (v6/v7 weights load 2.8 s), so the
  cgroup leaves at least ~60 GB.
- NVARC's RSS is never logged. Nothing in the run competes for the cache, so eviction before a rerun's switch is
  unlikely; even if it happened, a local-disk reload is <= ~2 min (L7).

## 2. The real timeline (commit runs v4-v7, 10-23; EXP kernels 10-26/27)

From `nvarc_start.py` (times in the Kaggle log's own clock):

| run | cell 1 | main import | rank 0 / 1 / 2 / 3 start | max rank gap | rank-0 4B read | switch | server up | copy |
|---|---|---|---|---|---|---|---|---|
| v4 | 21 | 78 s | 213 / 279 / 340 / 395 | 66 s | 73 s | 1683 | 473 s (465 after GPU-free) | none |
| v5 | 14 | 48 s | 124 / 167 / 210 / 246 | 44 s | 58 s | 1514 | 437 (430) | none |
| v6 | 15 | 47 s | 121 / 170 / 208 / 246 | 50 s | 49 s | 1523 | 407 (400) | +292 s, 63 s, 492 MB/s |
| v7 | 15 | 51 s | 122 / 177 / 222 / 264 | 55 s | 58 s | 1544 | 408 (400) | +312 s, 77 s, 399 MB/s |

v4 is a "slow-import host": the whole start-up ran 1.3-1.6x slower. Its GPU speed was normal: NVARC TTT
`train_runtime` for 981571dc was 830 / 833 / 839 / 837 s on v4 / v5 / v6 / v7.

vLLM start-up per stage, from `server_startup.py` / `host_health.py --selftest` (all on vLLM 0.27.1, TP4, FP8 KV, MTP 2):

| run | weights from | weights | boot | spawn (serial workers) | NCCL | torch.compile | warm-up | banner -> graphs | steady decode at KV |
|---|---|---|---|---|---|---|---|---|---|
| v4 commit | NFS | 65.5 s | 39 | 37 | 9 | 154 | 91 | 445 | 468 tok/s at 45% |
| v5 commit | NFS | 34.9 | 39 | 38 | 8 | 153 | 88 | 410 | 476 at 42% |
| v6 commit | /tmp copy | 2.8 | 39 | 37 | 9 | 154 | 92 | 380 | 508 at 35% |
| v7 commit | /tmp copy | 2.9 | 39 | 38 | 9 | 154 | 91 | 381 | 507 at 34% |
| exp1 10-26 | NFS | 52.2 | 41 | 38 | 8 | 154 | 91 | 435 | n/a |
| EXP-T 10-27 | NFS (ThinkingCap) | 44.7 | 40 | 38 | 8 | 153 | 88 | 419 | 363 at 66% |
| EXP-P OFF 10-27 | NFS | 56.9 | 43 | 38 | 9 | 153 | 91 | 456 | 457 at 48% |
| EXP-F A 10-27 | NFS | 38.7 | 40 | 37 | 9 | 153 | 88 | 414 | 396 at 87% |
| EXP-P/F 2nd/3rd starts, same host | NFS, page cache | 3.3-3.5 | 16-17 | 37-38 | 9 | **2** (AOT) | **2-3** | 87-113 | 391-450 |

The v7 commit's 400 s split ("GPU memory used" -> "server up"; banner 20:55:25 -> up 21:01:53):
- ~12 s qwen_phase -> API banner;
- 39 s engine init;
- 37 s spawning the 4 workers (one at a time, ~9 s each);
- 9 s NCCL;
- 3 s weights (+1 s drafter);
- 26 s to the compile;
- 154 s torch.compile;
- 91 s profiling/warm-up (Triton JIT);
- 10 s eagle head;
- ~13 s KV + CUDA graphs;
- ~7 s to /health.

That is ~250 s of CPU-bound compile/JIT, ~100 s of process/import overhead and ~3 s of IO. **Nothing IO-heavy sits on
the critical path at the switch.** The first token follows at once: every request is admitted when the server comes up,
and the commit's PROBE_STAGE2 returned 64 s later.

Host-variance summary (our own data, 8 sessions on 10-23..10-27):
- compile/JIT: +-1%;
- GPU compute (NVARC TTT): +-2%;
- steady decode at matched KV band: +-5%;
- IO: NFS cold weights 35-66 s, rank import gap 41-66 s, copy 399-492 MB/s.

This matches Kaggle staff (topic 753315): "IO is what has had the most variance". **No slow-link host appears in 8
sessions, and v7's three draws (34.44/34.72/34.86) look healthy too.**

## 3. Does the run's own deadline logic absorb slow phases? Yes, with one gap

- Cell 1 sets `global_end_time = t1 + 12 h - 600 s` and `nvarc_end_time = t1 + 420 min`. starter.py runs to that end
  time (+ PASSA_GRACE 120 s).
- Cell 11 (rerun) sets `qwen_end = global_end - 600` = t1 + 11 h 40 min.
- qwen_phase derives the rest from that end time:
  - `sweep_at = end - 12 min` and `admit_until = sweep_at - 20 min`;
  - `--min-start` 40 min;
  - the server-wait loop polls /health until `admit_until`, with no fixed timeout (qwen_phase.py 1951-1960).
- So a slow NVARC start eats NVARC minutes only, a slow server start eats Qwen minutes only, and the notebook ends by
  ~t1 + 11 h 41 min whatever happens. NVARC also flushes a complete submission.json early and repeatedly.
- **The gap:** whatever runs before cell 1 (container start, input mounts) is outside the anchor. The margin is about
  19 min (2 x 600 s minus teardown).
  - Unknown whether Kaggle's 12 h clock includes the mounts. v7's three draws fit.
  - Each extra 10 min of margin costs -0.14..-0.23 pts (Qwen marginal 0.0138-0.0229 pts/min, tb5) against ~+0.003 of
    protection: **do not add margin.**
- **Commit-mode-only hazard (affects Saturday's G-C, not scores):**
  - In a commit run the copy starts at ~300 s and the switch comes at ~1,520 s, so the copy needs >= ~25 MB/s aggregate
    over its 8 streams.
  - Below that it is killed at the switch, the server reads NFS, and **2a (server up <= 600 s) FAILs**. 2a needs >= ~150
    MB/s for a direct NFS load; the part already copied still comes out of the NFS page cache.
  - The worst NFS rates the forum reported on 10-21 (26-40 MB/s, topic 751344) sit right at that edge. Our copy since
    10-23 ran at 399-492 MB/s.
  - P ~0.02-0.03 per commit. A rerun is immune: its window is ~413 min, so it would need NFS < 1.2 MB/s.

## 4. What a degraded host costs v7.4 (`infra_ev.py`)

Conversions:
- tb5: Qwen solves ~ engine minutes^0.65;
- C1: 0.31 pts per solve x 0.6 haircut, scaled to C2's +0.28 per +10% tokens;
- NVARC marginal at 420: 0.0142-0.0203 pts per phase-minute.

| Regime | Mechanism | Cost if it happens | P per run (basis) | Expected per draw |
|---|---|---|---|---|
| Slow inter-GPU link | TP4 does 2 all-reduces per layer per step. Comm is 10-25 ms of a 162 ms 24 x 39K step (skeptic-nccl, el1), and NVARC is unaffected (1 GPU per rank) | link 3x: -0.3..-0.7. **Link 10x: -1.1..-1.9, central -1.48** (model scale -2.4..-4.1); tokens -36..-58% | **0.07** (0.02-0.2). Forum 753315: one rank-20 team's probe, "decode >3x slower in extreme cases"; staff doubt GPUs. Ours: 0 of 8 sessions + 3 draws | **-0.10** |
| Slow gcsfuse (notebook outputs) | the 4 NVARC rank imports are serialized and read the utility script from gcsfuse; the forum says gcsfuse reads do not fill the page cache (751344) | imports 3x: -0.04..-0.10; 10x: -0.20..-0.47 (NVARC loses ~23 phase-min); 10-21's extreme (hours per 10 GiB) could cost -1..-3 | 0.04 (10x) + 0.01 (extreme); staff say fixed 10-23 | **-0.03** |
| Slow NFS (Kaggle Models) | rank 0's cold 4B read (5 min late = -0.01..-0.03); the 27B is copied in the background | ~-0.03 | 0.03 | ~0 |
| Page-cache eviction before a rerun's switch | 28.77 GiB re-read from the local overlay disk | <= 2 min of Qwen = <= -0.04 | <= 0.1 | ~0 |
| Transient read error (EIO) during the venv install or the copy | venv: no `/tmp/qenv_ok`, so Qwen is skipped (~-5.7). Copy: rc != 0, so NFS is read at the switch (fine unless NFS also errors) | -5.7 | ~0.005 (0 failures in 12 installs) | -0.03 |

**Total: about -0.13 per draw** (range -0.05..-0.5). Scores cannot be corrected for it.

What matters downstream is the shape:
- a slow-link draw of v7.4 (expected ~35.6) typically reads **~34.1** (33.7-35.3);
- a slow-IO-only draw reads within ~0.3 of normal.

## 5. Mitigations considered (all checked against FORGE_PLAN's Dead table: none were on it)

Each is a build-time change to cells 1/11 (build_hybrid.py style; qwen_phase.py sha 2c8e552c untouched), unless
stated otherwise. Each therefore needs a new notebook, its own Saturday G-C (3 quota h of ~4 spare, competing with the
S1-path noTB commit, the twin G-C and a repush) and Eesh's OK, and can reach the LB only via S2.

| # | Lever | EV per shipped draw | P(ship by S2) | Verdict |
|---|---|---|---|---|
| L1 | `host_health.py` screen on every Saturday output (no build) | +0.01 (0..+0.05), via decisions | 0.9 | **do it** (zero cost) |
| L2 | adaptive NCCL probe-and-choose | +0.015 (0..+0.3) | 0.05 | dead for S2 |
| L3 | blind NCCL env (P2P_DISABLE, PROTO, NCHANNELS) | unknown sign, ~0 | 0 | dead |
| L4 | retry loops for the venv install and the copy | +0.02 | 0.05 | rider only, dead for S2 |
| L5 | defer the venv install until rank 3 has started | +0.006 | 0.05 | rider only, dead |
| L6 | parallel prefetch of the 4B NVARC model at cell 1 | +0.004 | 0.03 | dead |
| L7 | re-warm `/tmp/qwen` into the page cache 10 min before T_SWITCH | +0.004 | 0.03 | dead |
| L8 | TP2 x 2 replicas on slow-link hosts | negative | 0 | dead |
| L9 | copy the 9.31 GB utility script to local disk + sys.path | +0.01..0.02, NOT zero-risk | 0.01 | dead |
| L10 | move both bundles to Kaggle Models (staff advice) | +0.01..0.02 | 0.02 | dead |
| L11 | warm compile cache (FORGE #6), not an infra lever | +0.05..0.07 constant | 0.03 | dead for S2 (10-30 cut-off passed) |
| L12 | 10 more min of end margin | -0.14..-0.23 | 0 | dead |

Details:
- **L2 adaptive NCCL probe.**
  - At cell 1, before NVARC loads (the GPUs are idle until ~120 s), the utility script's torch 2.8 / NCCL 2.27.3 runs a
    30 s 4-GPU all-reduce microbench at 737 KB: default vs `NCCL_P2P_DISABLE=1` (vs `NCCL_SHM_USE_CUDA_MEMCPY=1`).
  - A variant is passed to the server via cell 11's `--server-env` (the flag already exists; qwen_phase.py 452-461) only
    if it is >= 1.5x faster.
  - On a healthy host it changes nothing.
  - EV = 0.07 x 0.3 (fixable share) x 0.8 x 1.48 - 0.01 (probe time). Cost ~1.5 eng h + 3 quota h.
  - Its switching branch cannot be validated on a healthy host.
- **L3 blind NCCL env.** No safe setting (section 6).
- **L4 retry loops.**
  - `for i in 1 2 3; do ... && break; sleep 60; done` around cell 1's tar/pip, and a re-copy of mismatched files.
  - Zero cost on a healthy host.
  - Protects against a transient gcsfuse/NFS EIO that skips the whole Qwen phase: P 0.005 x 0.7 x 5.7.
- **L5 venv-install defer.**
  - Start tar/pip when `/kaggle/worker3` exists (or at 15 min at the latest) instead of at t = 15 s.
  - Then it never competes with NVARC's serialized imports for gcsfuse bandwidth.
  - It helps only if gcsfuse is aggregate-limited (on 10-21 it was per-stream-limited: 10.5 vs 107 MB/s at 1 vs 16
    streams).
- **L6 4B prefetch.** Healthy rank-0 saving ~55 s = 14 s of 4-GPU NVARC.
- **L7 page-cache re-warm.** P(evicted) <= 0.1 x <= 2 min.
- **L8 TP2 x 2.** It holds 10.7 seqs at 39K vs 27 on TP4 (el1). A big qwen_phase change.
- **L9 utility-script copy.** It changes NVARC's import paths and unsloth's compiled-cache paths, and the 9.31 GB copy
  itself runs on the slow mount.
- **L10 bundles to Kaggle Models.** It would publish new Models, and the unsloth stack would lose the utility-script
  PYTHONPATH mechanism. The vLLM bundle gains nothing in a rerun (7 h slack).
- **L11 warm compile cache.** +5.1 min of Qwen (el7: cold 6.89 vs warm 1.77 min). It needs a builder run, an exact
  config-hash match (the TB and plain servers differ) and a G-C.
- **L12 end margin.** Section 3.

Other ideas, ~0 and not zero-risk: reorder cells so the vLLM start overlaps cell 8's ~23 s NVARC selection (+0.01, a
qwen_phase/notebook restructure); a background `import vllm` warm-up during NVARC (+~20 s of the 39 s cold boot,
+0.007).

## 6. NCCL on Kaggle L4 with vLLM 0.27.1: what it does today, and whether a setting is safe

- **What the v7 server log says** (`work_2026-10-23/v4b_v7_commit/vllm_server.log`, lines 37-46):
  - `vLLM is using nccl==2.29.7`;
  - `SymmMemCommunicator: Device capability 8.9 not supported`;
  - `Custom allreduce is disabled because it's not supported on more than two PCIe-only GPUs`;
  - so the TP all-reduce is PYNCCL only.
- **Which transport NCCL picks (P2P vs SHM) has never been logged.** No run set NCCL_DEBUG, and the FORGE #8 probe
  (`forge/engine-layout/kaggle_probe/nccl_probe.py`) never ran.
- **What the topology suggests:**
  - The GPUs sit on a flat virtual root bus (00:03.0-00:06.0, FORGE section 6).
  - NCCL then most likely sees host-bridge paths and uses SHM through host memory. In that case `NCCL_P2P_DISABLE=1` is
    a no-op.
  - If a bad host instead uses cross-socket P2P, the same variable would fix it.
  - If the bad host's problem is host-memory bandwidth or a down-trained PCIe link, no variable helps.
- **No blind setting is safe.**
  - `NCCL_PROTO`, `NCCL_ALGO` and `NCCL_MIN/MAX_NCHANNELS` change the healthy path.
  - `NCCL_SHM_DISABLE` would fall back to sockets, which is far slower.
- **The only defensible form is measure-then-choose (L2).**
- **Zero-behavior information for any future build:** `--server-env '{"NCCL_DEBUG":"INFO","NCCL_DEBUG_SUBSYS":"INIT,GRAPH"}'`
  logs the transport, at the cost of a few hundred log lines at init.

## 7. host_health.py (L1): how to use it Saturday

`python -X utf8 work_2026-10-30_forge/infra-robust/host_health.py work_2026-10-27/sat_out/<name>`

**What it prints:**
- the copy state, MB/s and mount types;
- the NVARC rank-import gap and the rank-0 4B read;
- server-up seconds (the 2a basis);
- per server log: boot / spawn / NCCL / weights / compile / warm-up / AOT loads;
- the median steady decode tok/s (>= 16 running, 0 waiting, < 100 prompt tok/s) at its KV band, as a ratio to the
  healthy reference built from the 8 real runs on disk (1,282 ten-second windows).

**Flags:** `IO_SLOW_COPY`, `IO_SLOW_WEIGHTS`, `IMPORT_SLOW`, `CPU_SLOW`, `STARTUP_2A`, `DECODE_SLOW` (< 0.75x the
healthy reference). The thresholds are about 1.5x the healthy range of section 2.

**Selftest:** 8/8 healthy runs are flag-free, and the decode ratios are 0.98-1.12.

**Read it this way:**
- **2a-only FAIL + IO_SLOW_COPY (+ weights read from the input mount) + normal compile/warm-up = IO signature, not
  code.** That is what Eesh needs to accept a 2a-only FAIL by hand (runbook section 6 row). A code or engine defect shows
  up in compile/warm-up/NCCL or in the other G-C lines.
- **DECODE_SLOW or CPU_SLOW on a commit run = that run's tok/s is host-confounded.** See policy finding 3.
- It never gates anything by itself. The pre-registered gates stay as they are.

## 8. Policy findings

1. **No infra build for S2.** S2 stays a further draw of S1's certified build, the approved rule. Every mitigation is
   worth <= +0.02 per draw and would spend the one spare commit that the S1-path fallbacks need.
2. **On a 2a-only G-C FAIL, run host_health.py before asking Eesh, and put its verdict in the ask.**
   - P(a commit hits the slow-NFS 2a edge) is ~0.02-0.03; P(both TB builds) is ~0.001-0.01.
   - A 2a-only FAIL with an IO signature does not predict anything about the rerun, which has a 413 min copy window.
3. **The T-twin speed rule's method-1 Q compares decode tok/s across two different commit hosts.**
   - A slow-link host on either run moves Q by 0.5-0.85x.
   - If the twin's run is the slow one, Q is inflated, the unsafe direction.
   - If host_health flags either run DECODE_SLOW or CPU_SLOW, read Q by method 2 instead (MTP acceptance length, which
     does not depend on the host). This changes a pre-registered rule, so it needs Eesh's OK.
   - Expected value is small (~+0.005): it bites only if X1TK says GO and the T build is near the 0.88 Q edge. Same-box
     designs (X1-T-K's rho, the rows8 G-R bench) are host-robust already.
4. **Pick floor interplay** (for the endgame miner):
   - A slow-link host costs a v7.4 draw ~-1.5, so a degraded v7.4 draw typically reads ~34.1. That is just ABOVE the
     proposed 34.0 floor, so the floor catches only severe (10x, high-comm) cases.
   - A slow-IO-only host costs <= 0.3, and such a draw is fine to pick.
   - A v7.4 draw below v7's own best (34.86) is more likely degraded than unlucky: v7.4's healthy sd is ~0.2-0.5 around
     ~35.6. A config-relative check would catch it.
5. **Expected infra cost per draw is ~-0.13 vs a perfect host, and the forum suggests degradation rose after 10-27.**
   Treat Saturday/Sunday draws as slightly more variable than v7's 34.44-34.86 band. That argues for the max-of-2 picks
   over two healthy draws, not for a new build.
6. **The deadline logic needs no change.** Everything is anchored at cell 1. The only unprotected time is before cell 1
   (~19 min margin), and adding margin costs more than it protects.
