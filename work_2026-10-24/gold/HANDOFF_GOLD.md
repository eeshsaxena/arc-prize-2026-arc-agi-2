# HANDOFF: ARC Prize 2026, GOLD TRACK

Written 2026-10-24 ~14:45 UTC for a fresh Claude session. Eesh will top up Vast, then ask that session to test the gold tracks. Read this file first; the full design and its critic are in `GOLD_TRACK_PLAN_2026-10-24.md`, in this folder.

---

## 0. Standing rules (Eesh's decisions; keep them)

**Submissions**
- **Ask Eesh before EVERY submission.** He approves each one individually, e.g. "yes submit v7".
- **No resubmitting old versions** unless he asks. Pushing new kernel versions and commit-testing them is OK.

**Rental spend**
- **Vast rental is Eesh's money**, so be judicious. Always run an auto-stop watcher (pattern in section 4), and stop the box when idle.
- **Never enter 2FA codes, passwords or payment details.** Eesh runs the `vastai tfa login` command himself.
- Never print or echo the Vast API key or the instance_api_key. Never put the Kaggle token or SSH private keys on the rental.

**Compute and file hygiene**
- No heavy compute on his laptop (RTX 4050). Small CPU tests are fine.
- Keep `/c/Users/eeshs/Downloads/arc-prize-2026/HANDOFF.md` and memory (`project-arc-prize-2026.md`) updated as you go.

**Background jobs die with the Claude session**
- Session restarts kill local background loops (watchers, timers, monitors), and "failed (exit 4)" loops can survive as **orphans**.
- After any restart, run `ps -ef | grep -E "watch_|mon_"` and kill strays.
- Anything that must survive a restart (e.g. a 00:00 UTC submit) should be a one-shot Windows scheduled task.

---

## 1. Where we stand (2026-10-24 14:45 UTC)

| Submission | What | Public |
|---|---|---|
| 56179362 | v2, NVARC repro | 30.14 |
| 56908332 | v3, NVARC + pass B | 28.06 |
| 56925036 | hybrid-v4b **version 3** (NVARC 330 min + Qwen3.8, 45K cap) | 31.53 |
| **57568191** | hybrid-v4b **version 5** (overflow fix, T420, 60K cap, max-len 81920, route < 3 votes) | **34.44, BEST, rank #105/3,252** |
| 57592836 | hybrid-v4b **version 7** (v5 + storage insurance + 3-vote merge; A1 abort code present but OFF) | **PENDING**, submitted 10-24 11:33 UTC, result ~02-06 UTC 10-25 |

**Dates**
- Today's slot (10-24) is used.
- Final deadline **2026-11-02 23:59 UTC**. 11-01 is the last safe slot; results land ~15-18 h after submission.
- Plan a code freeze on **10-31**.

**Lines (10-24 LB)**

| Line | Score |
|---|---|
| top-100 | 34.86 |
| silver | ~32.64 (rank 159) |
| bronze | ~31.81 |
| gold | ~66.5 (rank 16) |

**Final picks (Eesh selects by hand before 11-02 23:59)**
- Two scored runs.
- The default is the best v5-family runs.
- A gold-track run is picked only if it is clearly better (rule in plan §4).

---

## 2. Gold-track decision so far

**Plan:** `GOLD_TRACK_PLAN_2026-10-24.md`, sections 0-6, with the `## Critic review` at the end.

- **P(gold) is about 1-3%.** Realistic outcomes:

  | P | Outcome | Public |
  |---|---|---|
  | ~50% | KILL: stay on the v5 family | 34-37 |
  | ~35% | hybrid + code harness | 37-43 |
  | ~5-15% | near-pure harness | 45-60 |

- **Approach, "Mode R":** a stateless, Poetiq-style code harness. Qwen writes `transform(grid)`; we run it on every train pair and feed back cell diffs; it retries; train-passing programs vote. It runs on the **unchanged v5 vLLM server**, so no engine change is needed. It is built for our measured weakness: direct CoT solves 1/20 outputs of ≥600 cells.
- **Mode A** (multi-turn REPL + prefix caching) is a later, gated upgrade.
  - vLLM 0.27.1 *does* support prefix caching for the hybrid model with `--enable-prefix-caching` (opt-in); we never passed it.
  - MTP + align mode has a garbage-output race (#53912). A vLLM 0.32.0 bundle is the fallback engine.

**EXP-1 is the first decisive test.**
- **Run:** Mode R on the 43 eval2 tasks behind the 48 NVARC-failed outputs that have G2c traces.
- **Baseline:** G2c direct CoT, 15/48 at 3.067M DET tokens.
- **Pre-registered gates (G1), from plan §5 as corrected by the critic:**
  - **KILL:** ρ < 1.0, or H ≤ 12.
  - **MARGINAL:** 1.0 ≤ ρ < 1.25.
  - **HYBRID-GO:** ρ ≥ 1.25, H ≥ 15, verified precision ≥ 0.5, and no sandbox failure that lost a result. Then build v8.
  - **GOLD-ALIVE:** H ≥ 27/48 within ≤3.2M generated tokens, and precision ≥ 0.6. Then also run EXP-1b and plan a near-pure harness.
- `exp1_score.py` computes the verdict mechanically. Gate on **H_deploy**, the deployable score merged with the real NVARC attempts.

---

## 3. The code and the runbook (all ready, CPU-tested)

| Path (under `work_2026-10-24/gold/`) | What |
|---|---|
| `duck_harness/port/arc_code_harness.py` | Mode R / Mode A harness: prompts, sandbox, feedback, routing, merge, `--eval`, `--selftest`, pilot gate, request log. The original is kept as `.orig_2026-10-24.py` |
| `duck_harness/port/exp1_score.py` | scoring: H@1, H@2, H_deploy, ρ (overall and per bucket), bootstrap lower bound, G1 verdict, Phase B cap curve |
| `duck_harness/port/RUN_EXP1.md` | **exact step-by-step runbook** for the rental box: kit copy, setup, CPU checks, server, metrics poller, G0 smoke, pilot gate, Phase A, Phase B, score, copy back and stop |
| `duck_harness/port/meas_g2c_tasks_ordered.txt` | the 43 tasks, code-routed first |
| `duck_harness/port/g2c_baseline_per_output.json` | the paired baseline, per output |
| `port_tests/` | `test_port.py`, `test_exp1_verify.py`, `mock_vllm_server.py` (offline suite) |
| `critic/` | the critic's check scripts and corrected baseline numbers |
| `duck_harness/`, `kaggle_assets/`, `engine/`, `forum_harness/` | harvested evidence (licences noted in plan §1.1; Tufa duck-harness has **no licence**, so it is ideas only) |

**Pre-flight fix workflow**
- A workflow in the previous session (run id `wf_27ff8ad3-0e4`) fixed critic defects D1-D5 and D7, then tested, reviewed and re-fixed.
- At handoff time the fixes and the runbook were written and the tests were running. **The review and re-fix stages may not have finished.**
- Before renting, run the offline suite yourself and confirm everything passes:
  - `python port_tests/test_port.py`
  - `python port_tests/test_exp1_verify.py`
  - `python duck_harness/port/arc_code_harness.py --selftest`
- Re-check the critic's C2 list (D1-D8) against the code. **D6** (time-aware caps + an inflight sweep for code chains) and **D8** (the notebook scheduler, `--harness off` byte-identical to v7) are **v8 requirements**, not EXP-1 requirements.

---

## 4. Rental (Vast.ai)

**CLI**
- Path: `/c/Users/eeshs/AppData/Local/Programs/Python/Python312/Scripts/vastai.exe`.
- Always set `PYTHONIOENCODING=utf-8`. The key is in `~/.config/vastai/vast_api_key` (never print it).

**2FA (expired as of 10-23)**
1. Run `vastai tfa send-email`. It emails Eesh a code and prints a secret.
2. Give Eesh exactly this to run:
   `vastai tfa login --method-type email --secret <SECRET> -c <CODE>`
3. Verify with `vastai show user --raw | python -c "import json,sys; print(json.load(sys.stdin)['credit'])"` (print only the credit).

**Credit:** unknown. Eesh is topping up now; the plan needs ≥$20 for the full track and ~$6-7 for EXP-1 alone.

**Existing instance 54604662** (Israel 4x L4, $1.12/h)
- STOPPED.
- Its disk had `/workspace/venv` (uv, py3.12, vLLM 0.27.1, torch 2.13 cu130), `/workspace/models/Qwen3.8-27B-FP8` (rev 017b9c7) and the kit in `/workspace/kit`.
- SSH: `ssh -p 25564 root@ssh5.vast.ai`; re-check with `vastai show instance`.
- Restarting fails if its GPUs were rented out meanwhile. Then create a fresh box and use `RUN_EXP1.md` §2 (or `work_2026-10-07/qwen_box/setup.sh`).

**Critic's suggestion:** rent **1x H100 80GB** for EXP-1/2/4.
- ρ is token-based, so it does not depend on the hardware, and the wall time roughly halves.
- Confirm in the first 15 min that TP1 FP8 + MTP 2 serves; drop TRITON_ATTN on the H100.
- Use 4xL4 when timing realism matters (EXP-3).

**Auto-stop watcher: required for every rental session**
- Example: `/c/Users/eeshs/AppData/Local/Temp/claude/C--Users-eeshs-Downloads/1b7c0b47-b215-4b83-9dc0-5daae9affa17/scratchpad/watch_g2c.sh`.
- Copy and adapt it. It polls the box log for a DONE marker, a wall-clock cap and a credit floor, then runs `vastai stop instance <ID>`.
- Copy results back **before** the watcher stops the box. The watcher race lost a fetch once; restart, fetch, then stop again.

**Box gotchas**
- Never `pkill` a pattern that appears in your own ssh command line; use the `[b]racket` trick.
- Track server liveness by the PID of `serve.sh`, not by `pgrep "vllm serve"`.
- Write scripts locally, `scp` them over, then run `sed -i 's/\r$//'`.

---

## 5. After EXP-1 (plan §4 day table + critic C5)

**HYBRID-GO or better:** build **v8** = v7 + the Mode R harness phase.
- Settings: T420, code route for tasks with an expected output ≥600 cells, NVARC first.
- It must include D6 (time-aware caps, an inflight registry swept at the deadline) and D8 (an iteration-major scheduler; `merge_attempts` replaces `merge()` while keeping A3 and atomic writes; `--harness off` identical to v7).
- Commit-test it; criteria G3 in plan §4.
- Optional: EXP-2 (Mode A + prefix caching, with a correctness probe) and EXP-3 (a 120-task eval2 rehearsal at Kaggle-scaled time) decide v9 (T_switch 300/240/0, mode, engine).

**KILL:** the gold track ends.
- Fall back to the addendum plan: `work_2026-10-23/ENDGAME_ADDENDUM_R2_2026-10-23.md`, MEAS-1 for the A1 abort rule.
- Spend the remaining slots on v5-family draws, each approved by Eesh.

---

## 6. Kaggle mechanics (hybrid kernel)

**Kernel and versions**
- Kernel: **`eeshsaxena/arc-agi2-hybrid-v4b`**. Never use `...-v4`, whose slug is stuck.
- Version 3 = 31.53. Version 5 = v5 (34.44). Version 6 = the v6 test with 8192 batched tokens. **Version 7** = the v6 final, submitted.

**Build and push**
- Sources: `work_2026-10-07/hybrid/qwen_phase.py` and `build_hybrid.py`.
- Build: `cd work_2026-10-07/hybrid && T_SWITCH_MIN=420 MAX_BATCHED=0 python build_hybrid.py && cp hybrid_nb/arc-agi2-hybrid-v4.ipynb hybrid_nb_b/`.
- Push: `kaggle kernels push -p hybrid/hybrid_nb_b` from `work_2026-10-07`.
- The submitted v5 sources are snapshotted in `work_2026-10-23/v5_snapshot/`. The v6/v7 notebook is the current `hybrid_nb_b/` (sha256 of the version 6 build: 3bcfe7e4...; version 7 = that minus the 8192 flag).

**Reading a commit**
- Readout: `python work_2026-10-23/v6_commit_readout.py <commit_dir> --baseline v4b_v5_commit --max-batched-expected 0`, run from `work_2026-10-23`.
- Download a commit's output first: `kaggle kernels output eeshsaxena/arc-agi2-hybrid-v4b -p <dir> --file-pattern ".*\.(log|json|jsonl)$"`, with `PYTHONUTF8=1`.

**Sources**
- Offline engine bundle: `eeshsaxena/qwen38-vllm0271-py312` (standalone CPython 3.12.15 + cp312 wheels; vLLM 0.27.1 needs Python ≥3.12).
- Model: `mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1` (third-party mirror; check it still exists before each submission).
- Source order in the metadata: the wheelhouse first, the Qwen mirror first among the models.

**Submitting (only with Eesh's OK)**
- Duplicate-safe poller: `work_2026-10-07/hybrid/submit_poller.sh <VERSION>`. It submits once, when nothing is pending and today's slot is unused.
- Run it via a Windows scheduled task if it must survive a session restart. The old `submit_hybrid.sh` dedupe is stale; don't use it.

**Quota and rules**
- Kaggle GPU quota is ~30 h/week. L4x4 bills 2x, so a commit test costs ~2 quota hours.
- About 8 quota hours were used 10-23/24 (v4-v7 commits). Ask Eesh for the remaining quota if unsure.
- Kaggle "Error" refunds the slot. Timeouts and exceptions do not.
- One pending submission at a time.

---

## 7. Key data

| Path | What |
|---|---|
| `work_2026-10-07/qwen38/g2c_results/g2c_traces.jsonl` | the 48 G2c direct-CoT traces with full reasoning text (the EXP-1 baseline) |
| `work_2026-10-07/qwen38/g2c_results/g2c_replay.jsonl` | the G2c cap replays |
| `work_2026-10-07/qwen38/g2_results/g2.jsonl` | the 98 G2 records |
| `work_2026-10-07/qwen38/route_feats_eval2.json` | NVARC votes per eval2 output |
| `work_2026-10-07/hybrid/rehearsal/nvarc_submission.json` | NVARC attempts on eval2 |
| `work_2026-10-07/hybrid/rehearsal/ev2_ch.json` + `ev2_sol.json` | the V100 eval2 copy, consistent with the NVARC/G2c keys. The laptop copy in `kaggle/combined/` differs on 5 keys |
| `work_2026-10-23/qwen38_tokenizer/` | Qwen3.8 tokenizer + chat template (rev 017b9c7) |

**Plans and research**

| Path | What |
|---|---|
| `work_2026-10-23/ENDGAME_PLAN_2026-10-23.md` | round-1 endgame plan |
| `work_2026-10-23/ENDGAME_ADDENDUM_R2_2026-10-23.md` | round 2 (what the top band does; trace mining; A1/A2/A3) |
| `work_2026-10-24/gold/GOLD_TRACK_PLAN_2026-10-24.md` | the gold plan |
