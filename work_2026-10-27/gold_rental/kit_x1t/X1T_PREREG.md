# X1-T pre-registration: sampling temperature 1.0 vs v7's 0.6 on the 48 G2c outputs

Written 2026-10-27 ~23:45 UTC, before any X1-T token. Source: GOLD2_PLAN.md critic 5.2.1 (the gate) and 5.2.2 (the
budget rule). No rental has been started for it.

## Why
v7 hard-codes `temperature 0.6` (top_p 0.95, top_k 20) for every Qwen request (work_2026-10-07/hybrid/qwen_phase.py
line 554, stage 1 and stage 2 alike). Both Qwen3.8 model cards and the shipped generation_config.json say thinking
mode is T 1.0 / top_p 0.95 / top_k 20. No run so far has varied T: G2c, MEAS-1, EXP-T, EXP-2/2b and G-TB1 all ran
0.6. 32/48 G2c outputs end in a forced commit, and sampling below the trained temperature can lengthen loops in a
thinking model. The direction is unknown: T 1.0 could also add grid-copy errors.

## Protocol: the 15/48 G2c baseline, unchanged except the temperature
Baseline = work_2026-10-07/qwen_box/g2c.py + run_g2c.sh on a 4x L4 rental, 10-07; traces in gold_rental/kit/
g2c_traces.jsonl, rows in g2c_baseline_per_output.json. X1-T (g2c_x1t.py) keeps:
- the same 48 keys in the same order (g2c_targets.json = qwen_box/g2c_targets.json);
- the same task copy, kaggle/combined eval2. The baseline's pairing note says its b6f77b65_0 row is the NVARC copy's
  b6f77b65_1. X1-T uses kaggle/combined, so all 48 rows pair with the baseline. (EXP-T ran the NVARC copy, so its
  b6f77b65_0 was a different input; that is past and changes nothing here.)
- the same prompt and parser: `qwen_phase.build_text` / `parse_grid` / `FORCE_COMMIT` from meas1/qwen_phase.py
  (= v7_snapshot; FORCE_COMMIT and PROMPT_HEAD are byte-identical to v7's file). Through the 27B's own chat template
  with `enable_thinking=True`, `reasoning_effort="xhigh"`, all 48 prompt token counts equal the baseline's. This was
  checked on the laptop with the 27B tokenizer, and the runner re-checks it on the box before the run
  (PROMPT_MISMATCH = no run);
- think cap 61,440, cap = min(61,440, 81,920 - prompt - 4,096 - 64), answer cap 4,096, forced commit on length,
  concurrency 24, non-streaming /v1/completions, top_p 0.95, top_k 20;
- **changed: temperature 1.0 for both stages** (v7's single request body would carry it the same way).

Engine: vLLM 0.27.1, Qwen3.8-27B-FP8 @ 017b9c7a, with the baseline's server flags:
- FP8 KV cache; TRITON_ATTN for the model and the drafter;
- max-model-len 81,920, 24 sequences;
- `--reasoning-parser qwen3`, `--language-model-only`, VLLM_USE_FLASHINFER_SAMPLER=0;
- vLLM's defaults for prefix caching and async scheduling;
- MTP k=3, as the baseline ran: its g2c_gen.txt shows 3.000 draft tokens per step. k=2 is the fallback if k=3 does
  not start, as in run_g2c.sh.

Two differences, both speed only: TP 4 -> 1 (one RTX PRO 6000 96 GB) and gpu-memory-utilization 0.94 -> 0.92 (the
value EXP-1, MEAS-1 and G-TB1 ran on this box type). They change the KV pool and tok/s, never a request's distribution.
Seeds: each request carries seed (20261028 + crc32(key)) mod 2^31 (stage 2: +1), the same in both arms. A seed does
not change a request's distribution. If the server rejects seeds, the run logs SEED_OFF and both arms run unseeded;
the run stays valid.

## Designs, and which one the gate uses
Which design runs depends on the budget. It is fixed at launch (`DESIGN=a|ab`, written to /workspace/x1t/DESIGN)
before any token.
- **Design A (T 1.0 only, 48 requests).** The gate compares against the 10-07 baseline (the critic's gate, verbatim).
- **Design AB (T 1.0 plus a same-box T 0.6 control, 96 requests).**
  - One server session and one FIFO queue: the 48 T 1.0 requests are admitted first, then the 48 T 0.6 requests.
  - A deadline can therefore only cut the control.
  - **The gate compares against the same-box control**, so host differences (GPU arch, TP, k, kernels) cancel. The
    10-07 baseline is a secondary readout.
  - AB rather than ABA: the metrics are token counts and solves. Time drift on one host changes tok/s, not those, so a
    third arm would buy nothing for about 55 more minutes.
- **Fallback (completion-based, not outcome-based):** if AB was launched but the control arm has fewer than 48
  outputs or any request error, the readout falls back to design A on the T 1.0 arm.

Why the design matters [M; `python x1t_power.py`, output in x1t_power_output.txt]. The model:
- a heterogeneous per-output model, conditioned on the baseline;
- 2,000 sims, 1,000 bootstrap draws;
- DET assumed equal across arms.

| Rental host vs 10-07 host | true T effect | P(GO) A | P(GO) AB | P(GO) pooled (not used) |
|---|---|---|---|---|
| same | x0.8 (harm) | 0.01 | 0.03 | 0.01 |
| same | none | 0.12 | 0.17 | 0.10 |
| same | x1.25 solves | 0.48 | 0.46 | 0.45 |
| solves x0.85 | none / x1.25 | 0.03 / 0.20 | 0.15 / 0.46 | 0.07 / 0.33 |
| solves x1.15 | none / x1.25 | 0.30 / 0.72 | 0.12 / 0.39 | 0.14 / 0.52 |

- AB is the only design whose error rates do not depend on the host: false GO 0.12-0.17, power about 0.4-0.46.
- A is slightly better when the hosts truly match. But a rental that solves 15% more raises A's false GOs from 0.12 to
  0.30, and one that solves 15% less cuts A's power from 0.48 to 0.20.
- At n = 48 neither design is decisive. A GO means "T 1.0 is not worse and plausibly better". It does not mean "+25%
  proven".
- A false GO is cheap: T 1.0 is the model's own default, and a neutral change costs about 0. The gate's real job is
  to block harm: P(GO | x0.8) <= 0.03 in AB and <= 0.06 in A.

## Metric (exp_t_score.py's, unchanged)
- DET = generated + 0.17 x (prompt + re-prefill), with re-prefill = prompt + stage 1 for forced / continued commits.
- Baseline: 15/48 at 3,067,027 DET.
- rho = (H / DET) / (H_ref / DET_ref).
- lb80 = the 20th percentile of rho over 4,000 paired task-level resamples of the 43 tasks (random.Random(7)). In AB,
  both same-box arms are resampled together.

## Gates (x1t_score.py)
- **Design A**, GO only if all hold:
  1. H >= 14/48;
  2. rho vs the baseline >= 1.25;
  3. lb80 vs the baseline >= 1.00;
  4. 48/48 outputs, no request errors.
- **Design AB**, GO only if all hold:
  1. H >= 14/48 and H >= H_control - 1;
  2. rho vs the same-box control >= 1.25;
  3. lb80 vs the same-box control >= 1.00;
  4. 48/48 in both arms, no request errors in either.
- Anything else is NO-GO.
- A T 1.0 arm below 48/48 is INCOMPLETE: no decision, and v7 stays at T 0.6 for 11-02 unless Eesh funds a resume.
  The runner resumes: finished keys are skipped.
- Validity conditions:
  - the server is up with MTP (k=3, or the k=2 fallback);
  - PROMPT_CHECK ok;
  - no early stop on interim results. pull_x1t.sh copies the outputs and prints row counts only. The verdict is read
    after JOB_DONE.
- Secondary readouts, never gates:
  - T 1.0 vs the 10-07 baseline (in AB);
  - control vs baseline (the host check);
  - T 1.0 vs the pooled T 0.6;
  - code / direct lines;
  - mean stage-1 tokens, modes and unparsed counts;
  - MTP acceptance and tok/s (x1t_metrics.txt).
- **On GO:**
  - Add one field to v7's design: a `QWEN_TEMP=1.0` build flag.
  - qwen_phase.py stays frozen while the v7.3 rehearsal runs. The flag goes in after the rehearsal verdict, and the
    Saturday builds are redone with it.
  - G-C validates it on Kaggle. Eesh decides before any submission.
- **On NO-GO:** nothing changes.

## Box time and cost (1x RTX PRO 6000, $1.55/h) [M]
Inputs:
- G-TB1: setup.sh took 1 m 51 s, and the cold server started in 345 s.
- MEAS-1, the same box type at TP1: 56 outputs at the 61,440 cap took 84 min from server-up. It averaged about
  770 tok/s at full load, then a 20-25 min drain tail.
- Baseline G2c: 48 outputs, 2.62M generated tokens.

| | setup (boot + setup.sh + cold server) | run | score + copy | box minutes | $ central | hard deadline (= destroy) | $ max |
|---|---|---|---|---|---|---|---|
| (a) T 1.0 only | ~13 (est. 20) | ~75 (est. 85) | ~5 | **~93** | **$2.40** | 20 + 85 + 15 = **120 min** | **$3.10** |
| (b) T 1.0 + same-box T 0.6 | ~13 (est. 20) | ~128 (est. 150) | ~5 | **~146** | **$3.77** | 20 + 150 + 15 = **185 min** | **$4.78** |

Disk adds a few cents. The hard deadline counts from the instance's start_date.
- run_x1t.sh stops the runner 12 min before the deadline, which leaves time to score, write JOB_DONE and copy.
- It admits no new request in the 30 min before that stop.
- The guard destroys the box 10 min after JOB_DONE, or at once when pull_x1t.sh has copied and touched RELEASE.

Budget rule (critic 5.2.2):
- Start no X1-T rental until the rehearsal box (wf_d9130a9d-353) is destroyed and the balance has been read.
- Run (b) if the credit is at least $4.9. Run (a) if it is at least $3.2, which covers the worst case up to the hard
  deadline (the critic's $2.6 covers only the central case).
- These two thresholds hold at $1.55/h only. For the actual offer, the worst case is dph_total x 2.0 h (a) or
  x 3.08 h (b), plus its download cost for ~35 GB (inet_down_cost); the 10-27 PRO 6000 boxes billed $1.53-1.63/h,
  and at $1.63/h the worst cases are $3.26 / $5.03. Pick an offer with no download fee, or raise the threshold by it.
- Below $3.2, a top-up is Eesh's call.
- A GO must land by Friday to ride the Saturday builds.

## Runbook (not executed; a session with Eesh's rental OK runs it)
1. `python make_kit_x1t.py` (re-stages the inputs and rewrites MANIFEST.sha256), then `python -I x1t_score.py
   --selftest` (must print SELFTEST PASS).
2. Create a 1x RTX PRO 6000 WS instance: image `pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime` (not the devel
   image), disk >= 80 GB. Copy this directory to `/workspace/kit_x1t` (scp -r).
3. Start the job:
   `ssh ... 'DESIGN=ab nohup bash /workspace/kit_x1t/start_x1t.sh > /workspace/logs/start_x1t.log 2>&1 &'`
   (DESIGN=a for design A).
4. Within 1 min, `start_x1t.log` must show KIT_OK and `SELF_GUARD_ARMED`.
   - On KIT_BAD or SELF_GUARD_NOT_ARMED, nothing runs: destroy the box from the laptop at once.
   - For a supervised run instead, set REQUIRE_SELF_GUARD=0 and arm the laptop guard.
   - Precondition for an unattended run: the v7.3 rehearsal's self_guard.log shows `SELF_GUARD_DESTROY ok`. ARMED
     only proves the instance key can read the instance (the GET); no box has yet been destroyed with it. Without
     that line, keep the laptop guard armed with the same hard deadline for the whole run.
5. `bash pull_x1t.sh <host> <port>` (from the laptop session; it dies with the session, and copies already made are
   kept).
6. Readout:
   `python -I x1t_score.py --traces ../x1t_out/x1t_T100.jsonl --design ab --control ../x1t_out/x1t_T060.jsonl`
   (design A: drop `--control`, use `--design a`). Log the verdict and the MANIFEST sha in HANDOFF.
7. A funded resume (INCOMPLETE) runs on a new box: copy only `x1t_T100.jsonl` (and `x1t_T060.jsonl`) into
   /workspace/x1t before step 3. start_x1t.sh clears stale JOB_DONE / RELEASE / DEADLINE and rotates an old
   self_guard.log, and pull_x1t.sh releases only on a JOB_DONE in its fresh copy.

## Files (MANIFEST.sha256 covers all of them)
| File | Role |
|---|---|
| g2c_x1t.py | the runner, with `--temperature` (default 0.6 = the baseline) |
| run_x1t.sh | the box run: server, runner, score |
| start_x1t.sh | box entry: kit check, guard, setup, run, JOB_DONE |
| x1t_self_guard.py | the on-box self-destroy |
| x1t_score.py | the readout plus `--selftest` |
| pull_x1t.sh | the laptop copy loop |
| make_kit_x1t.py | stages the inputs |
| x1t_power.py | the design simulation (laptop only; output in x1t_power_output.txt) |
| x1t_score_selftest_output.txt | the recorded selftest output (not in the manifest; it records a run) |
| qwen_phase.py, arc-agi_evaluation2_*.json, g2c_targets.json, g2c_baseline_per_output.json, setup.sh | the frozen inputs |
