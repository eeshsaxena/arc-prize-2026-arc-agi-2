# FORGE 2 PLAN: what can still move the final score, 2026-10-30 to 11-02

Planner output of forge 2 (wf_0b36fd68-da1). Inputs: the 4 miners' notes in `work_2026-10-30_forge/` (infra-robust,
s2-micro, endgame-policy, wildcard), their 41 mined levers and 31 policy findings. The skeptic list came back EMPTY,
so section 6 records the checks the planner ran itself. Research only: nothing was pushed, submitted or rented, and no
pipeline file was edited. Paths are relative to the repo root `C:/Users/eeshs/Downloads/arc-prize-2026/`.

E[final] below means E[max private score of the 2 final picks] minus v7's private mean, in public-LB points, from
`work_2026-10-30_forge/endgame-policy/endgame_sim.py` (60k draws per cell). v7's three public draws: 34.44 / 34.72 /
34.86 (mean 34.67, sd 0.21). Keeping the two v7 draws scores +0.198 on this scale.

## 0. Bottom line

1. **What we submit now:** S1 = v7.4 (P ~0.42; else v7.3, else noTB) at ~35.6 expected public per draw (v7.3 ~35.2).
   E[final] under today's rules = v7 mean + 0.73 = **~35.4** (+0.62..+0.80 across turnaround worlds; endgame_sim Q1,
   wait9 K1). Silver is safe. Top-100 (36.53 today, ~37-37.7 by 11-02) is out of reach (P < 0.1).
2. **Build side: nothing material.** No infra, engine or micro lever is worth more than +0.02 to the final. The best one
   (EOR-safe as an S2 variant) is about +0.01 unconditional. v7.4 already copies the weights to /tmp, installs vLLM in
   the background and anchors every deadline at cell 1, so the infra mitigations are ~0.
3. **Policy side: about +0.065 central (0..+0.12) at 0 quota and $0.** Pick floor 34.0 (+0.028), picks at the deadline
   when S2 lands late (+0.017), wave-1 reorder (+0.012), S2 upgrade/retry (+0.012..0.019). Each needs one yes from Eesh.
   None touches S1's build.
4. **Keep:** S1 rows 1-4 and the 9 h cutoff; S2 = a second draw of S1's config, or the T twin (rule 2); X1-T-K with a
   quota guard (+0.02 net); S3 pre-approved as a lottery ticket (P(counts) 0.00-0.08).
5. **The remaining risks are execution, not levers:** a dead session at the reset, S2 landing after Eesh's Monday
   bedtime (P 0.14 central, 0.76-0.82 if scoring is slow), and only ~4.2 spare quota h (one 3 h commit) after NTL.

## 1. Ranked table of surviving levers (corrected)

EV = gain in E[final]. "Applies" = P that it ships by S2 or is applied at the picks.

| # | Lever | Slot: what ships | EV central (range) | Applies | Cost: quota h / $ / eng h | Decisive gate (pre-registered) | Build effort | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | **Pick floor 34.0 (K2)** | Final picks. A new draw is pick-eligible only if public >= 34.0. 2+ eligible: order by offline EV. 1 eligible: it + 57675966. 0: 57675966 + 57592836 | **+0.028** (0 without degradation .. +0.09 at SD 0.8 + degradation 0.30; -0.01 only at SD 1.65, ~20x less likely than SD 0.2 given our 3 draws) | 0.85 | 0 / 0 / 0.2 | Fixed before S1 lands: floor 34.0 on public. G-H 31 still decides S2 | Runbook 7 addendum. Applied by hand at the picks; decide's PICKS line stays G-H 31 | **ADOPT. Needs Eesh's OK** |
| 2 | **Deadline-time picks** | Picks. At bedtime (Mon 17:30 UTC): K2 if S2 has landed. If S2 is still scoring: an alarm at Tue 04:45 IST (Mon 23:15 UTC) to re-pick by K2. Leave the selection empty for Kaggle's auto-pick only if the Submissions page confirms "best public score" | **+0.017** (+0.004 at T 18-27 h .. +0.074 at T 24-34 h) | 0.6 | 0 / 0 / 0 | Sunday: Eesh reads the auto-pick wording on the Submissions page [U]. CPMP (751292): no checkbox while scoring | None (Eesh's own action) | **ADOPT. Eesh's action** |
| 3 | **S2 upgrade + retry** | S2. Upgrade: S1 became v7.3 only through the cutoff and v7.4 (G-R + own G-C) passed later, so S2 = v7.4 draw 1. Retry: S1 status "Kaggle Error", so S2 = the same version again; a notebook exception, timeout or < 31 means v7.3 | **+0.019** alone; **+0.012** on top of #4 (0..+0.035 at commit-queue PQ 0.4) | 0.7 (fires in ~5-15% of branches) | 0 / 0 / 0.3 | Upgrade only if v7.4 G-R PASS + own G-C PASS are read before S2's submit and S1 (v7.3) is healthy. Retry only on a Kaggle-side error status | A cron-prompt rule, no code (WP-C) | **ADOPT. Needs Eesh's OK** (outside rule 3) |
| 4 | **Wave-1 reorder: v74 + rows8 first** | S1 timing. Run `python work_2026-10-27/saturday_go.py push 1 --only v74 rows8` at the reset, then plain `go` (v73 takes the first freed slot, x1t the next). Row 1 resolves at ~R+2.1 h instead of ~R+3.9 h; under 24 h+ scoring S1's landing is S2's submit time | **+0.012** (+0.003 with fast commits .. +0.021 at T 24-34 h) | 0.9 if OK'd | 0 extra (same 4 kernels) / 0 / 0.2 | `push 1 --only v74 rows8 --dry-run` on a scratch state lists exactly v74, rows8 (push_cmd filters WAVE1 by --only, verified) | Cron-prompt change (WP-B) | **ADOPT. Needs Eesh's OK** (pre-registered order; no submission rule changes) |
| 5 | **X1-T-K kept, with a quota guard** | S2 via approved rule 2 (T twin), only on GO + twin G-C + T SPEED | **+0.02 net** (-0.005..+0.04; +0.04 gross at P(GO) 0.27, minus ~0.01 of repush insurance) | twin = S2 ~0.15 | 11.6 (11.4-11.9; time box 13.8) / 0 / 0 | X1TK GO (H_T >= 14, H_T >= H_C - 1, rho >= 1.25, lb80 >= 1.00), twin G-C PASS, rho x Q >= 1.10 | Built and tested | **KEEP (FYI to Eesh).** Hold with `go --skip x1t` while the S1 path needs an extra commit (WP-E) |
| 6 | **host_health.py on every Saturday output** | Diagnostic only. Separates an IO-only 2a FAIL from a code defect; flags host-confounded T-twin Q | +0.01 (0..+0.05, indirect) | 0.9 | 0 / 0 / 0 (done) | Selftest 8/8 healthy runs flag-free: re-run by the planner 10-30, PASS | None | **USE.** Acting on it (accepting a 2a-only FAIL) is Eesh's call |
| 7 | **EOR-safe S2 variant (v74e / v73e)** | S2 in the X1TK NO-GO/INVALID branch only, instead of a plain second draw of S1's TB config. The rerun literal gains ` --sweep-margin 360 --admit-margin 600`; commit string, embedded qwen_phase 2c8e552c and holder 3e93158a unchanged | **+0.013 if Eesh OKs it Friday** (0..+0.03); +0.040 in the final if it ships (+0.076 per draw, TB on); 0 without his OK | 0.42 if OK'd (TB build 0.9 x NO-GO 0.8 x quota 0.77 x G-C 0.9 x Friday work 0.85) | **3 / 0 / 3-4** (corrected, section 6) | CPU prereg Fri (diff = rerun literal + slug only; the rerun string parses with the embedded qwen_phase's argparse to 360/600; FakeServer TB rerun at a compressed clock: 0 'sweep timed out', no in-flight loss vs a 12/20 control). Kaggle Sat: own G-C PASS with TB ON (any TB_ONLY or TB-off line kills it) | Build-dir copy + 1 literal + slug; poller and driver handling (WP-F) | **OPTIONAL, default NO.** Only positive build lever; not worth Eesh's attention unless he wants the idle NO-GO quota used |
| 8 | S1 cutoff 9 h -> 12 h | S1 rule | +0.005 on top of #3 + #4 (combo_check: 0.795 -> 0.800); +0.02 alone | n/a | 0 / 0 / ~1 + a 10-min timeline run on a throttled laptop | test_saturday_go 73/73, timeline 16/16 | 1 constant + test expectations | **PARK.** #3 + #4 capture ~90% of it without changing approved rule 1 |
| 9 | S3 as a lottery ticket | S3 at max(Mon 00:00 UTC, S2 landing), before Mon 11:59 UTC when possible (a proposed "submitted >= 12 h before the deadline counts" rule, 753723) | ~0 (0..+0.01) | 0.95 | 0 / 0 / 0 | Already approved (rule 3) | None | **KEEP as is** |

Not in the table because they are ~0 or dead: every other infra, engine, sampling and slot idea (section 5).

**Precedence for S2 if #3 and #7 are adopted** (first match wins):
1. S1 unhealthy or errored: retry on "Kaggle Error", else v7.3 (ask Eesh);
2. T twin under rule 2 (GO + G-C + T SPEED);
3. upgrade to v7.4 (S1 = v7.3 by the cutoff, v7.4 passed later). If 2 and 3 both qualify, take the higher offline EV
   (saturday_go `ev()`);
4. the EOR variant of S1's config (only if OK'd, its G-C PASS with TB on, and S1 itself is a TB build);
5. a second draw of S1's config (today's rule 3).

## 2. Recommended endgame policy

| Item | Recommendation | Change? |
|---|---|---|
| **S1 rule** | Keep rows 1-4 (v7.4 if G-R + own G-C, else v7.3, else noTB). Keep waiting for v7.4: "S1 = v7.3 at its first PASS" loses -0.03 (central) to -0.11 (T 28-38 h). | No change |
| S1 cutoff | Keep 9 h. 12 h adds only +0.005 once #3 and #4 are in. Never tighten (6 h -0.02, 4.5 h -0.09). | No change |
| **Wave-1 order** | v74 + rows8 at the reset, v73 into the first freed slot, x1t into the next (lever #4). The failure mode is benign: if the reorder push is refused (reset not yet live), the next plain `go` pushes the current order. | **Needs Eesh's OK** |
| **S2 choice** | A second draw of S1's config (G-H 31 as the health test, not 34.0: a low healthy S1 is more likely infra than config), or the T twin under rule 2. Add the upgrade and retry branches (#3). Diversifying (-0.03) and switching to v7.3 after a low-but-healthy v7.4 (-0.015) are dead. | **Upgrade + retry need Eesh's OK** (outside rule 3). The EOR variant (#7) also needs it; default no |
| **Picks rule** | Floor 34.0 + offline EV (lever #1). Provisional picks on Sunday evening IST: {S1 if >= 34.0 else 57592836, 57675966}. Final picks by K2 at bedtime if S2 has landed; otherwise the Tue 04:45 IST alarm (lever #2). The 19de4fed reminder cron (Tue 00:13-04:13 IST) already covers part of that window. | **Floor needs Eesh's OK** (it ends "never pick by public score", which rested on a per-draw sd of 1.65 that our sd 0.21 makes ~20x less likely). Timing is his own action |
| **S3** | Pre-approved, unchanged: the leader by offline EV among healthy draws, submitted at max(Mon 00:00 UTC, S2 landing) with no delay. | No change |
| **X1-T-K** | **Yes.** Keep it (+0.02 net). Do not drop it to fund probes: the best use of its ~12 h returns <= +0.02 (net -0.02..-0.05). Quota guard (WP-E): hold x1t while the S1 path needs an extra commit. | No change to rules; the guard is operational. FYI to Eesh |

## 3. Saturday timeline (reset R assumed Sat 00:00 UTC = 05:30 IST; Eesh's "67 h" puts it at Fri 23:48 UTC)

Typical queue times: commit G-C ~2.1 h wall, rows8 ~1.8 h, x1t ~5.8 h. Main branch = G-R PASS and v74 G-C PASS
(P ~0.5). With the reorder (lever #4) adopted:

| R + | UTC | IST | Event | Quota booked (cum.) |
|---|---|---|---|---|
| 0:00 | Sat 00:00 | Sat 05:30 | Reset. Cron 90bdd847 (re-prompted, WP-B): preflight, `push 1 --only v74 rows8`, then `go` (no free slot) | v74 3.0 + rows8 2.8 = 5.8 |
| ~1:50 | 01:50 | 07:20 | rows8 lands: G-R. `go` pushes v73 | 8.8 |
| ~2:10 | 02:10 | 07:40 | v74 lands: G-C (+ host_health). Row 1: S1 = v7.4, poller armed at the next tick (~02:15-02:40 UTC). `go` pushes x1t | 20.4 |
| ~4:00 | 04:00 | 09:30 | v73 lands: G-C. S1 = v7.3 here if row 1 failed (same time as today's order in the G-R FAIL branch) | 20.4 |
| ~4:30-7:30 | 04:30-07:30 | 10:00-13:00 | NTL runs 1 and 2 in the free slot (its gate: ARC active + NTL <= 1 on 2 ticks, quota >= 3.5 + ARC open + 3.0) | <= 25.8 |
| ~8:00 | 08:00 | 13:30 | x1t lands: X1TK verdict. GO: twin G-C pushed (rule 2, pre-approved). NO-GO / INVALID: the spare commit is free; EOR G-C only if OK'd and the quota bar shows >= 3.5 h | 28.8 if used |
| 9:00 | 09:00 | 14:30 | S1 cutoff (T0 + 9 h) | |
| ~10:10 | 10:10 | 15:40 | twin (or EOR) G-C lands; T SPEED via t_speed_check.py; host_health on both runs before trusting Q | |
| S1 + 20..34 h | Sun ~00:00-12:30 | Sun 05:30-18:00 | S1 lands: G-H; S2 per the precedence in section 1; the poller submits at once (never before Sun 00:00 UTC). Eesh is awake for any "ask" | |
| | Sun evening | Sun ~21:00 | Provisional picks in the UI: {S1 if >= 34.0 else 57592836, 57675966} | |
| | Mon 00:00 or S2 landing | Mon 05:30+ | S3 (lottery); aim before Mon 11:59 UTC | |
| | Mon 17:30 | Mon 23:00 | Bedtime picks: K2 if S2 landed (P 0.86 central, 0.24 at T 24-34 h) | |
| | Mon 23:15 | Tue 04:45 | Alarm: re-pick by K2 if S2 landed after bedtime | |
| | Mon 23:59 | Tue 05:29 | Deadline | |

Other branches:
- **v74 FAIL (not TB), G-R PASS, P ~0.1:** S1 = v7.3 at ~R+4 h, 1.8 h later than today's order. Included in #4's EV.
- **TB_ONLY in v74 (P ~0.1; v73 shares the TB code):** hold x1t at R+2.1 (`go --skip x1t`). When v73 also lands
  TB_ONLY (~R+4), `go` auto-pushes v74notb (or v73notb) first. S1 = noTB at ~R+6 h. x1t has no value here: a noTB
  twin cannot also get its 3 h G-C next to NTL.
- **Slow commit queue (PQ):** the cutoff binds at R+9 h, and the upgrade rule (#3) recovers v7.4 for S2.

**Quota (30 h; 4x L4 bills 2x):**

| Item | Quota h | Cum. |
|---|---|---|
| v74 commit | 3.0 | 3.0 |
| rows8 bench | 2.8 | 5.8 |
| v73 commit | 3.0 | 8.8 |
| x1t (X1-T-K) | 11.6 (11.4-11.9; time box 13.8) | 20.4 |
| NTL, 2 runs (its own gate) | <= 5.4 | 25.8 |
| **Spare** | **4.2** (2.0 if x1t runs to its time box) | 30.0 |

- The spare fits **one** 3 h commit. Priority: (1) the S1-path noTB or a G-C repush; (2) the twin G-C on GO;
  (3) the EOR G-C on NO-GO, only with Eesh's OK. Otherwise it stays idle: Sunday needs no quota (the S2 fallback v7.3
  is already committed, and a retry reuses the scored version).
- The Kaggle quota bar is the truth. Read it before any optional push.
- **NTL interaction:** `Downloads/name-that-llm/subs/sat_push.py` counts x1t's 12.0 h as "ARC still open" while x1t is
  unpushed or running (line 117), and waits for all four wave-1 kernels until Sat 14:00 UTC. If ARC holds x1t for good
  (TB_ONLY branch), NTL then needs >= 18.5 h left and is blocked too. Tell Eesh, so that the NTL side can be released by
  hand. No change is made to the NTL script here.

## 4. Work packages to start now (Fri 10-30), if Eesh approves

All are zero-code or build-time. None edits qwen_phase.py, the existing *_build dirs, the readouts or the tests.

**WP-A. One Friday message to Eesh** (main session; done = his answers in HANDOFF + memory
feedback-arc-conditional-submits). Draft:

> ARC forge 2 is done: no new build is worth shipping; only scheduling and pick rules help (~+0.07). Yes/no on each:
> (1) Pick floor: a new draw counts for the final picks only if public >= 34.0 (else v7 draws 34.86 / 34.72).
> (2) Push v7.4 + the rows8 bench first at the reset, v7.3 next (S1 can go ~2 h earlier).
> (3) S2 upgrade: if S1 had to be v7.3 by the 9 h cutoff and v7.4 passes later, S2 = v7.4. Retry: if S1 shows
>     "Kaggle Error", S2 = the same version again.
> (4) Optional extra S2 variant (end-of-run margins, ~+0.01): default no.
> Also: set an alarm for Tue 04:45 IST to re-check the final picks if S2 is still scoring at your bedtime, and on
> Sunday read the line on the Submissions page about what Kaggle picks if you select nothing.

**WP-B. Wave-1 reorder** (if (2) is yes; ~0.2 h)
- Files: none in the pipeline. Re-create session cron 90bdd847 (Sat 05:37 IST) with the prompt "preflight, then
  `python work_2026-10-27/saturday_go.py push 1 --only v74 rows8`, then `go`". Add to the 30-min cron (aa71d91e): "while
  v74 or rows8 is NOT_PUSHED or REFUSED, run the same `push 1 --only v74 rows8` before `go`". This matters if the reset
  is late, because a plain `go` would push v73 + v74.
- Test: `SATGO_STATE=<scratch>/s.json python work_2026-10-27/saturday_go.py push 1 --only v74 rows8 --dry-run
  --ignore-reset-time --skip-preflight` prints exactly v74, then rows8. The real saturday_state.json must not be created.
- Done: CronList shows both prompts, and the dry run output is pasted into HANDOFF.

**WP-C. S2 upgrade + retry** (if (3) is yes; ~0.3 h)
- Files: the 11-01/11-02 hourly cron prompt (3eaf7caa), plus a dated addendum to SATURDAY_RUNBOOK2.md 4.4 with the
  precedence list of section 1.
- The prompt rule:
  - If decide prints "S2 = second draw of v7.3" while sat_out shows v74 G-C PASS and G-R PASS, arm
    `bash work_2026-10-07/hybrid/submit_poller.sh <v74 version> 30 arc-agi2-hybrid-v74` instead (no DRAW argument).
  - If S1's listing status is a Kaggle Error (not a notebook exception), arm S1's own command with DRAW 2.
  - Otherwise follow decide.
- No driver code change: decide's later S3 logic still sees a v74 or v7.3 submission through SUB_TAG.
- Done: CronList shows the prompt; the runbook addendum names the 3 conditions.

**WP-D. Pick floor** (if (1) is yes; ~0.3 h)
- Files:
  - SATURDAY_RUNBOOK2.md section 7: a dated addendum with the K2 table;
  - the prompt of the picks-reminder cron 19de4fed;
  - optional: `work_2026-10-30_forge/endgame-policy/floor_picks.py --subs-csv F` (research folder, read-only), which
    prints the K2 picks from a submissions listing.
- decide's PICKS line stays G-H 31. Editing it would change the timeline oracle's picks invariant, and that is not
  worth the test churn.
- Test (only if floor_picks.py is written): 4 hand-made CSVs, for 0 / 1 / 2 eligible draws and a draw at exactly 34.0.
- Done: the addendum is in place before S1 lands. A floor fixed after a result is not pre-registered.

**WP-E. X1-T-K quota guard** (no approval needed beyond FYI; ~0.1 h)
- The 30-min cron prompt gets one line: "If a noTB build, a G-C repush, or a TB_ONLY / FAIL / MISSING S1-path verdict
  exists and no S1 row has passed, run `go --skip x1t` instead of `go`, and write a HANDOFF line telling Eesh that NTL's
  gate still reserves x1t's 12 h."
- Done: the CronList prompt shows it.

**WP-F. EOR S2 variant** (only if (4) is yes; ~3-4 eng h; skip if the laptop is hot)
- Files:
  - new build dirs `work_2026-10-30_forge/eor/v74e_build/` and `v73e_build/`: copies of v74_build / v73_build with
    ` --sweep-margin 360 --admit-margin 600` appended to the rerun qwen_extra literal of cell 11, and new slugs
    arc-agi2-hybrid-v74e / -v73e in kernel-metadata.json;
  - `EOR_PREREG.md` in the same folder.
- Tests, CPU:
  - the notebook diff against the base build is exactly the rerun literal, and the metadata diff is exactly the id
    and title;
  - the embedded qwen_phase sha is 2c8e552c and the holder 3e93158a;
  - the commit literal is byte-identical;
  - the extracted rerun string parses with the embedded qwen_phase's own argparse to sweep_margin 360.0 and
    admit_margin 600.0. **This is the only guard against a typo, because no commit run executes the rerun literal**;
  - a FakeServer TB rerun at a compressed clock shows 0 "sweep timed out" and no in-flight loss against a 12/20
    control.
- Saturday handling is manual, outside saturday_go:
  - `kaggle kernels push -p <dir>` (with Eesh's OK);
  - read it with `v8_commit_readout.py --mode off --expect-route-order r1 --inline-commit` (+ `rows8_commit_check.py`
    for v74e);
  - submit S2 with the poller.
  - Two known gaps:
    - read_subs drops tags it does not know (SUB_TAG, saturday_go.py line 131), so decide will not see the EOR draw.
      S3 and the picks are then set by hand.
    - submit_poller.sh labels an unknown slug with the v6 message. Pass a correct message through a one-line case
      entry, which is a pipeline edit for the owner.
- Done: EOR_PREREG.md lists every CPU check as PASS before Sat 00:00 UTC. If any check is not done by then, WP-F is
  dropped.

**WP-G. host_health in the 2a branch** (doc only)
- Add one row to runbook 6: on a 2a-only FAIL, run `python -X utf8 work_2026-10-30_forge/infra-robust/host_health.py
  work_2026-10-27/sat_out/<name>` and send Eesh the FLAGS line.
- IO_SLOW_COPY with normal compile, warm-up and decode is an IO signature, not a code defect.
- Done: the runbook row is in place.

## 5. Dead list additions (one line of evidence each)

| Idea | Why it is dead (for 11-02) |
|---|---|
| Blind NCCL env (P2P_DISABLE / PROTO / NCHANNELS) | Transport never logged; on the flat root bus (00:03-00:06) SHM is likely so P2P_DISABLE is a no-op, and PROTO/ALGO change the healthy path: sign unknown (v7 vllm_server.log l.37-46) |
| Adaptive NCCL probe-and-choose | P(slow-link host) ~0.07 x fixable share ~0.3 x P(ship) 0.05 = ~0.001; costs the one spare commit (infra_ev.py) |
| nccl-p2p-probe (FORGE #8) | Comm <= 19-23% of a step, realistic gain +0.03..+0.16, and a one-host probe does not transfer across hosts that differ up to 10x (vn1_output.txt, 753315) |
| spec-verify-attn-3d (FORGE #7) | Expected kernel ratio 0.64-1.1 vs the 0.60 gate, probe not ready (fused-kv slice, no fp32 reference), ~5.8 quota h: unconditional ~+0.002 |
| Warm compile cache (FORGE #6) | FORGE's "skip if not built by 10-30" passed; builder 0.7 + G-C 3.0 quota h exceed the spare; +0.005 unconditional (qb_eor_wcc_check_output.txt) |
| TP2 x 2 fallback on slow links | 10.7 vs 27 seqs at 39K, 0.88-0.97x even on healthy links (el1_output.txt) |
| Install/copy retry loops; deferred venv install; 4B prefetch; page-cache re-warm | Each <= +0.02 per draw with 0 failures in 12 installs, and none has a build to ride in (infra-robust NOTES 5) |
| Utility-script local copy; bundles re-uploaded as Kaggle Models | Expected exposure ~-0.03/draw; changes NVARC import paths or needs new published Models; risk > exposure |
| Extra end margin (-10 min) | -0.14..-0.23 cost vs ~+0.003 protection (Qwen marginal 0.0138-0.0229 pts/min, tb5) |
| EOR f1.0 (cap factor 1.0) | 11.9 lost sweeps in the TB world, -0.017..-0.051 in v7's; no prefix cache, so swept traces re-prefill (eor_tb_sim_output.txt) |
| admit-10-only | +0.018 per draw, ~+0.003 unconditional; not worth a 3 h G-C |
| vLLM --watermark 0.05 | A server CLI arg: qwen_phase builds the argv itself, so it cannot be a build-time patch |
| RESTART_S 480 build patch; qwen_end +5 min | A death in that window loses its keys either way; qwen_end is on FORGE's Do-not list and the forum degradation argues for buffers |
| Probabilistic MTP drafting (T 0.6, and on the T twins) | vLLM PR #62998: -0.9% at T 0.6; the +10-12% card figure is k=3 on vLLM 0.29; ~+0.01 via S2. Paper-track measurement after 11-02 only |
| pass@2 free-slot fillers | 0/167 ARC-AGI-2 eval outputs for every filler, 0/20 for trace grids (w2_free_slot_fillers_output.txt) |
| Sibling-conditioned admission | qwen_phase change (sha, 8 notebooks), 13/27-pair signal, unsimulated |
| Exact CUDA-graph sizes; KV padding-layer fix | 24 x 3 = 72 is already an exact capture size (padding <= 3.7% of tokens); the KV fix is an engine patch |
| Prompt/format/sampling details (compact grids, joint multi-test, top_k/min_p, effort, MTP k=3) | Accuracy-affecting changes need a >= 12 quota h same-box A/B; MTP k=3 measured no gain on 10-07 |
| S1 = v7.3 at its first PASS, S2 = v7.4 | -0.03 (central) to -0.11 (T 28-38 h) vs waiting (endgame_sim Q1) |
| Tighter S1 cutoff (6 h / 4.5 h) | -0.02 / -0.09; S2's landing barely moves |
| S2 diversify / switch-to-v7.3-on-low / always one v7 anchor pick | -0.03 / -0.015 / -0.12 |
| Top-2 public as the primary pick rule; 34.0 as the S2 health test | -0.013 vs floor + EV; a low S1 is mostly infra, so redraw the config |
| Friday 10-30 resubmission of v7 | Pending until ~Sat 06:00 at 24 h, so it blocks S1; adds ~0 to E[max]; Eesh: "dont resubmit" |
| **Lazy v73 (hold v73 until v74 resolves)** (planner) | Saves 3 quota h with P ~0.5, but removes S2's healthy v7.3 fallback and needs `--skip v73` on every cron `go`; value <= +0.01 |
| **"Waive the EOR G-C to save 3 quota h"** (planner) | Saves nothing: a submittable version needs a full commit run (`kaggle kernels push` runs it; a Quick Save / `--no-run` version cannot be submitted, work_2026-10-07/reports/COLAB_VS_KAGGLE_COMMIT_2026-10-07.md l.5-9) |
| **Dropping X1-T-K to fund probes** | Frees ~12 h, but the best S2 use returns <= +0.02, and only one build can be S2: net -0.02..-0.05 (s2_value_and_x1tk_output.txt) |

## 6. Planner checks (the skeptic list was empty)

| Claim | Check | Result |
|---|---|---|
| host_health.py selftest 8/8 | Re-ran `python -X utf8 work_2026-10-30_forge/infra-robust/host_health.py --selftest` (log parsing only) | **PASS**: compile 153-156 s, warm-up 88-92 s, decode 0.98-1.12x healthy, no flags |
| `push 1 --only v74 rows8` exists, and plain `go` then pushes v73 first | Read saturday_go.py push_cmd (l.499-508: WAVE1 filtered by --only and --skip) and go_cmd | **True.** But a refused reorder push becomes REFUSED, and a later plain `go` then pushes in WAVE1 order (v73, v74). Hence the aa71d91e prompt line in WP-B |
| `go --skip x1t` exists | pushopt `--skip` (l.1001), used by go_cmd's wave-1 push | **True** |
| EOR is invisible to the G-C | v74_build cell 11: the rerun literal is `--route-order r1 --inline-commit --tb-patch ...`; the commit literal carries `--admit-margin 300 --sweep-margin 480` | **True** |
| An EOR G-C can be waived to save quota | COLAB_VS_KAGGLE_COMMIT_2026-10-07.md l.5-9 | **False**: the 3 quota h are mandatory. Corrected in #7 |
| An EOR build needs ~2 eng h | read_subs keeps only SUB_TAG configs (l.131, `if not cfg: continue`); the poller's `*)` case prints the v6 message | **Under-estimated: 3-4 eng h**, or a manual S2/S3/picks path |
| The NTL session leaves ARC one 3 h commit | sat_push.py l.54-57, 110-130: ARC_SPARE_H 3.0, x1t counted at 12.0 h while unpushed or active | **True**. If x1t is held for good, NTL is blocked too (section 3) |
| S2-only levers are worth ~0.5x their per-draw gain | w3_s2_factor_output.txt: 0.52x at d 0.03, 0.57x at d 0.10 (sd 0.21) | **True**. EOR's +0.076 per draw gives +0.04, with a break-even P(broken S2) of ~0.25 |
| Our turnaround | endgame NOTES 1: 57675966 took 16.3-25.1 h | Consistent with the forum's 24 h+; S3 stays a lottery |

Model limits that apply to every EV above:
- The cutoff, order and upgrade values depend on the commit-queue delay assumption. With 2 h commits, as on 10-27,
  they are ~0.
- The pick-timing value depends on the turnaround distribution.
- Kaggle's auto-pick wording is [U] until Eesh reads it.
- The X1-T-K prior (P(GO) 0.27) is generous; GOLD2's 0.10-0.20 halves its value.

## 7. Critic (2026-10-30 ~07:30 UTC, completeness critic of wf_0b36fd68-da1)

Read: this plan, the 4 miners' NOTES and outputs, HANDOFF top entries to the 10-27 forge, FORUM_2026-10-30.md and the
18 raw topics (data only; nothing in them was addressed to me), FORGE_PLAN 2/Dead/6/8, GOLD2_PLAN 0/4/5, SATURDAY_RUNBOOK2,
saturday_go.py (push_cmd, push_one, choose_s1, decide, read_subs, go_cmd), submit_poller.sh, v74_build cell 11 and
`Downloads/name-that-llm/subs/sat_push.py`. New files in `work_2026-10-30_forge/critic/`: `wpb_dryrun_output.txt`,
`ntl_gate_check.py` + `ntl_gate_check_output.txt`. Nothing was pushed, submitted, rented or edited in the pipeline; the
real saturday_state.json was not created (dry run on a scratch state).

### 7.0 Verdict: ACCEPT WITH CHANGES

- The core verdict holds: no build lever is worth an off-rule S2, and the remaining value is policy (~+0.06) plus X1-T-K.
  I found no double counting (7.2) and no change that touches S1's build.
- But the plan names "a dead session at the reset" as the top remaining risk and then gives it no work package
  (C1). Two of its prompt rules cannot execute as written (C2, C3), one contradicts the plan's own TB_ONLY intent
  (C4), and one timeline row is wrong (C6). All fixes cost 0 quota, $0 and < 1 eng h.

### 7.1 Required changes, ranked by what they protect

**C1. Liveness work package (new; protects S1 timing and S2; ~+0.005..+0.02, the size of levers #2-#4; cost 0).**
- Evidence: every Saturday-Monday action runs from session crons on this laptop (90bdd847 at 05:37 IST, aa71d91e,
  3eaf7caa, 19de4fed; HANDOFF 10-28 "they die with the session"), plus NTL's Windows tasks. No file in the repo
  provides for the laptop staying awake, plugged in and online overnight (grep for keep-awake/sleep/lid: nothing). The
  10-28 network outage killed every agent for 2 h 20 min.
- Add to WP-A, in one line each:
  - Friday night: laptop on power, sleep and hibernate off, lid open, network on, until Tue 05:30 IST. The main session
    requests keep-awake (the host's keep-awake tool, if offered) and confirms CronList shows the 4 crons.
  - Sat ~08:30 IST check: the Kaggle kernels page shows arc-agi2-hybrid-v74 and arc-rows8-bench running (or HANDOFF has
    a push line after 00:05 UTC). If not: open a session, `python work_2026-10-27/saturday_go.py status`, then `go`.
  - Sunday, when S1 shows a score: `work_2026-10-07/hybrid/submit_poller.log` has a line < 25 min old. Two
    consecutive "could not list submissions" lines mean auth or network is down; the poller then loops silently for
    30 h while still looking alive, so treat it as dead.
- This is the only change in this section with an S1 consequence, and it is purely protective.

**C2. WP-C's retry rule cannot be executed by a cron (verified).**
- The CLI listing has only `ref,fileName,date,description,status,publicScore,privateScore`, and an error reads
  `SubmissionStatus.ERROR` with no type (real listing `work_2026-10-23/research/c8_verify/raw/my_submissions_cli.csv`,
  the 09-11 ERROR row; read_subs keeps only `status`). "Kaggle Error" vs "Notebook Threw Exception" is visible only in
  the UI [the Python API's error text is U; site-packages was not read].
- Change: keep today's rule (S1 ERROR = ask Eesh) and pre-draft the ask: "UI says Kaggle/scoring error: retry the same
  version with DRAW 2; Notebook Threw Exception or Timeout: v7.3". Lost value <= +0.003..+0.005 (endgame Q2: Eesh is
  awake when S1 lands, Sun 05:30-18:00 IST).

**C3. Upgrade vs T twin: the precedence text and the cron rule disagree, and the text changes approved rule 2.**
- Section 1 says "if 2 (twin) and 3 (upgrade) both qualify, take the higher offline EV". But WP-C's prompt fires only
  when decide prints "second draw of v7.3"; with a qualifying twin decide prints the twin, so the cron always runs
  twin-first. Taking v7.4 over a qualifying twin would also override rule 2, which Eesh approved, without asking.
- Change: precedence item 3 reads "upgrade only when decide prints a plain v7.3 second draw (no qualifying twin)".
  EV difference ~0 (the branch is S1 = v7.3 by cutoff AND GO AND twin pass, P ~0.02).
- Make the WP-C prompt literal: the version is `saturday_state.json` kernels.v74.verdict_version; arm only the v74
  poller (do not also arm decide's printed v7.3 poller; check submit_poller.log for a live poller first).

**C4. WP-E's guard is too broad and contradicts section 3.**
- As worded ("a TB_ONLY / FAIL / MISSING S1-path verdict exists and no S1 row has passed"), it holds x1t after a G-R
  FAIL (P 0.4) or a v74 FAIL while v73 is still pending, where no extra commit is needed. That idles a slot ~2 h and
  delays NTL for nothing.
- It also releases x1t once a noTB row passes, so in the both-TB_ONLY branch `go` would push x1t's ~12 h after all.
  Section 3 wants x1t dropped for good there.
- Change: "Run `go --skip x1t` only while decide asks for an extra S1-path commit (a `push 2 --only v7Xnotb` or
  `--repush` need line), and for the rest of the week once a noTB build was pushed. Otherwise plain `go`."

**C5. WP-B: add a cron, do not re-create 90bdd847.**
- Deleting and re-creating the approved reset cron opens a window with no reset cron at all.
- Instead, add a one-shot cron at Sat 00:02 UTC (05:32 IST): "preflight, then `python work_2026-10-27/saturday_go.py
  push 1 --only v74 rows8`". Leave 90bdd847 (preflight + plain `go` at 00:07) untouched; it then finds no free slot.
  If the reorder push fails, the approved 00:07 `go` pushes today's order. saturday_go's state lock and session
  serialization prevent a double push.
- Limit the aa71d91e line to Sat 00:00-03:00 UTC.
- Verified now: the dry run on a scratch state prints exactly v74, then rows8, and writes no state
  (`critic/wpb_dryrun_output.txt`).

**C6. Section 3's NTL row is wrong; ARC is unaffected, NTL loses a run on GO (FYI to the NTL side).**
- sat_push.py arc_gate counts x1t's FULL 12.0 h as "ARC still open" while x1t is ACTIVE, not only while it is unpushed.
  Between R+4 and R+7.5, left is 17.4 to 10.4 h against a need of 18.5, so NTL is blocked until x1t lands (~R+8) and runs
  ~Sat 08:30-11:30 UTC, not 04:30-07:30.
- GO branch: after the twin G-C and NTL run 1, left 3.9-4.5 < 6.5, so NTL run 2 never starts. ARC keeps 3.9 h, so one
  3 h commit still fits. NO-GO: both NTL runs fit (6.9 vs 6.5), ARC spare 4.2 h. Source: `critic/ntl_gate_check_output.txt`.
- Both-TB_ONLY branch with x1t held: at Sat 14:00 UTC left ~18.2 vs need 18.5 (plan bookings). That is borderline,
  so NTL gets 0 or 1 run, not "blocked".
- The R+4..R+8 slot sits idle in the main branch. Nothing pre-registered fits it, and an early EOR G-C would waste 3 h
  in the GO branch (P 0.27).

**C7. A host-rule-change branch is missing (forum 753723, 753674, 751292; P of some change ~0.1-0.3; value ~0..+0.01;
cost 0).** Pre-register now, before any announcement:
- (a) "Submitted >= 12 h before the deadline counts": S3 goes the moment S2 lands, as today; the picks are then made
  in the extended window by the same K2 rule.
- (b) Selected submissions are re-run or re-scored by the hosts: drop the 34.0 floor and pick by offline EV over
  healthy configs (K1). A degraded draw's public score then no longer predicts the scored run.
- (c) A deadline extension: decide still caps at 3 (MAX_SUBS); S4+ need Eesh.
- Add a read-only forum check (staff posts in 751292 / 753723 / 753674) at Sun ~06:00 and Mon ~06:00 UTC to the hourly
  cron.

**C8. WP-D: one pick list on deadline night, not two.**
- decide's PICKS line stays G-H 31 + EV. With only S1 landed it prints {S1, 57592836} (ties go to the earliest v7
  draw), which differs from K2 in both members and the rule.
- Make `floor_picks.py` required (it is read-only and lives in the research folder), or put the K2 table verbatim into
  the 3eaf7caa and 19de4fed prompts with "ignore decide's PICKS line".
- For #2, prefer the Tue 04:45 IST alarm with the provisional picks left set. K2 at the deadline (0.769) is as good as
  the empty selection (K6 0.768, endgame Q3), and it does not depend on the [U] auto-pick wording. Use the empty
  selection only if Eesh will not set an alarm and the page wording confirms "best public score".

**C9. WP-A: state the answer deadline and the defaults.**
- Eesh's answers are needed by Fri ~17:30 UTC (23:00 IST) for C5. No answer means today's approved rules: today's
  wave order, the upgrade asked on Sunday, and retry = ask.
- The floor can still be OK'd until S1 lands (pre-registration only requires "before any new result").
- Add to item (3): "a T twin that qualifies under rule 2 still wins".

### 7.2 Numbers checked (all from `endgame-policy/endgame_sim_output.txt` and `combo_check_output.txt`)

| Plan claim | Check | Result |
|---|---|---|
| #1 +0.028, #2 +0.017 (+0.004 .. +0.074), #3 +0.019 / +0.012, #4 +0.012 (+0.003 .. +0.021), #8 +0.005, P(S2 after bedtime) 0.14 / 0.76-0.82 | Q1, Q1b, Q3, combo_check | **All reproduce** |
| E[final] today = +0.73 "(+0.62..+0.80 across turnaround worlds)" | Q1 wait9 K1, all four worlds, @17:30 and @23:59 | **Range misquoted: +0.59..+0.75.** Central 0.731/0.746 is right. It excludes X1-T-K (+0.04 at P(GO) 0.27) |
| Policy total "+0.065 central" | sum +0.069 unweighted; #2 applies 0.6 | **~+0.06** |
| Double counting | #3 + #4 = +0.024 is measured in the @23:59 column (deadline picks); floor vs K1 is +0.028 at both wait9 and reorder9 | **None found**: the four levers are additive within 0.002 |
| X1-T-K "+0.02 net" | +0.041 gross at P(GO) 0.27, ~+0.02 at GOLD2's 0.10-0.20, minus ~0.01 insurance | Mixes two priors: **+0.01..+0.03 net** |
| `push 1 --only` / `go --skip x1t` / T0 at first successful push | saturday_go.py l.499-508, 1001, 480 | **True** (dry run in critic/) |
| Rerun literal never executed by a commit (S1 risk?) | v74_build cell 11: the rerun string `--route-order r1 --inline-commit --tb-patch ...` is a verbatim suffix of the commit string | **No S1 risk**: G-C exercises every rerun flag. Only an EOR build adds unexercised rerun tokens |

### 7.3 Modalities the plan did not examine, judged here

- **A correlated commit queue at the global weekly reset.** Every team's quota resets at once on the last weekend, so
  a queue that hits all kernels together is more plausible than the sim's independent PQ 0.2. Under a common queue q,
  the reorder resolves row 1 at R+q+2.1, while today's order waits for G-R until R+2q+3.8 and the 9 h cutoff binds for
  q >= 2.6 h. This puts #3/#4 at the top of their ranges. No new action; #8 stays parked (it changes rule 1 and adds
  +0.011 at PQ 0.4).
- **Submitting S1 at the reset without its G-C** (to gain ~2.5 h on the S1 -> S2 chain). **Dead.** It is outside
  rule 3, and P(a scorer-visible code failure) of 0.05-0.1 times a ~0.4 loss outweighs a timing gain of <= +0.01
  (Q1: S1 timing is worth ~0.003 of P(S2) centrally).
- **WP-F completeness (only if Eesh says yes).** The plan omits the Sunday cron line. Without it, 3eaf7caa arms decide's
  plain second draw the moment S1 lands, and the EOR build never ships. Its "hybrid-v74e" tag also fails SUB_TAG
  (l.131), so decide may print S2 again on Monday; that becomes an unplanned S3 draw of the leader (harmless).
- **Third-party input exposure lasts longer under 24 h+ scoring.** S2's scoring run starts Sunday-Monday on inputs
  checked Saturday. Nothing can be done (every build and v7 share them), so this is information only. Run the
  existing `inputs_check.py` once on Sunday so a vanished source explains an S2 ERROR at once.
- Floor level: the infra miner's degraded v7.4 reads ~34.1, just above 34.0. A 34.5 floor or a config-relative one
  is within 0.002 (Q3 K2b). Keep 34.0.

### 7.4 What to add to the WP-A message (3 lines; replaces nothing)

> Also: please keep the laptop plugged in with sleep off and the lid open from tonight to Tuesday 05:30 IST. On Saturday
> ~08:30 IST, check that v74 and the rows8 bench show as running on Kaggle. On Sunday, once S1 has a score, check that
> the S2 poller log is fresh. If anything looks dead, run `python work_2026-10-27/saturday_go.py status` then `go`.
