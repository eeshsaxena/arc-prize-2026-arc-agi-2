# Endgame policy under 24 h+ turnaround (forge 2, endgame-policy miner, 2026-10-30 ~06-08 UTC)

Research only. Nothing was pushed, submitted, or edited outside this folder. No pipeline file was touched.
Files here:
- `endgame_sim.py` + `endgame_sim_output.txt`: the Sat-Mon Monte Carlo (numpy, 60k draws per cell, ~1.5 min CPU).
- `combo_check.py` + `combo_check_output.txt`: same-seed check of S1 cutoff / wave order x S2 rule.

All EVs are in public-LB points of E[max private of the 2 final picks] (what Kaggle scores), relative to keeping the
two v7 draws (that baseline is +0.198 at SD 0.35, the max-of-2 noise of two v7 draws). Labels: [V] read from a file,
[M] model arithmetic, [U] unverified.

## 0. Bottom line

1. **S1: keep waiting for v7.4. Do NOT switch to v7.3-first.** "fast" (S1 = v7.3 at its first PASS, S2 = v7.4) loses
   -0.03 (turnaround 18-27 h) to -0.11 (28-38 h) against the current wait. The slower the turnaround, the fewer draws
   count, and the more S1's config matters. Waiting moves S1 by ~2 h, which costs at most 0.005-0.03 of P(S2 lands).
2. **The 9 h cutoff's reason is gone.** Critic c1 set it to protect S3 (GOLD2 5.1/5.2). At T >= 20-30 h, S3 cannot
   land before the deadline anyway (P 0.000-0.002; 0.08 only at T 18-27 h). Waiting 12 h instead of 9 h is worth
   +0.018/+0.021 when commits queue (PQ 0.2), 0 when they do not. The no-code way to get most of it is the
   **S2 upgrade rule** (S1 = v7.3 by the cutoff and v7.4 passes later: S2 = v7.4), +0.014/+0.019.
3. **S2 = a second draw of S1's config (or its T twin by rule 2).** Diversifying (v7.4 then v7.3) costs -0.03; switching
   to v7.3 after a low but healthy v7.4 costs -0.015. After an S1 **ERROR**, retry the same config (+0.004 central,
   +0.012 at a 15 % error rate): an infra error is likelier than a config code failure.
4. **Picks: adopt the floor 34.0** (the FORUM_2026-10-30 proposal). +0.028 vs the current G-H 31 picks centrally,
   +0.06 under heavy degradation, 0 without degradation. It sits within 0.002 of a Bayes rule at SD 0.2-0.8.
   A 34.5 floor is equal at small SD and -0.02 at SD 0.8. Keeping a v7 anchor always (hedge) is -0.12: dead.
5. **The biggest pick lever under slow scoring is WHEN the picks are set, not how.** At T 24-34 h, S2 has not landed by Eesh's
   Monday bedtime (17:30 UTC) 82 % of the time. Setting the picks at the deadline (an alarm at Tue ~04:45 IST, or an
   empty selection so that Kaggle's auto-pick applies) is worth +0.07 there, +0.017 centrally, 0 at T 18-27 h.
6. **S3:** ~0 value (lands in time with P 0.00-0.08). It is free (no quota) and harmless, so keep it pre-approved and
   submit it as soon as S2 lands. If the hosts adopt a "submitted >= 12 h before the deadline counts" rule (proposed in
   753723), it must go in before **Mon 11:59 UTC**.
7. **X1-T-K: keep it, behind a quota guard.** +0.037/+0.041 gross at my prior (P(GO) 0.27), about +0.02 at GOLD2's
   P(GO) 0.10-0.20, minus ~0.01 of repush insurance that its 11.6 quota h take away. Hold it (`go --skip x1t`) whenever
   the S1 path needed an extra commit before it (TB_ONLY branch, a G-C repush).
8. **Wave-1 order:** pushing v74 + rows8 first (v73 into the first free slot) is +0.013 on top of the 9 h cutoff and
   +0.008/+0.003 on top of a 12 h cutoff. Doable with zero code (`saturday_go.py push 1 --only v74 rows8` at the reset,
   then plain `go`). Small but free. The 10-28 review kept v73 + v74 first because "S1 landing an hour earlier changes
   nothing". Under 24 h+ scoring that premise is false: S1's landing time is S2's submit time.

Best package (same seed, central): reorder + 12 h cutoff + retry/upgrade = 0.784/0.800, against the current 0.754/0.771,
so **+0.03 (0 to +0.05)**. Add picks at the deadline (+0.017) and the 34.0 floor (+0.028): about **+0.07 central
(+0.01 to +0.15)** over today's rules. All of it costs 0 quota and $0.

## 1. Inputs (what the model is calibrated on)

| Input | Value | Evidence |
|---|---|---|
| Turnaround T | central U(20,30) h + 1.5 h/day of congestion; this week U(18,27); worse U(24,34) + 3 h/day; bad U(28,38) + 3 h/day | Ours: 57675966 submitted 10-26 18:59, still pending at 10-27 11:20 (HANDOFF line 281), scored by 20:06 (gold2/lb-evidence/raw/...2026-10-27T20_06_15.csv): **16.3-25.1 h**. 57568191 (v5): <= 12.5 h (10-23). Forum: 18-26 h (Karan Bhatti, 751292, 10-29), "24+ hours" (753723, 753674), queue expected to worsen near the deadline [V work_2026-10-30_forum/] |
| Deadline rule | a draw counts only if it LANDS by 11-02 23:59 UTC; no checkbox while pending | staff retraction 10-29 (751292); Karan Bhatti: no selection checkbox on a pending submission [V] |
| Eesh's pick time | Mon 17:30 UTC (23:00 IST bedtime) or the deadline | runbook 5 "Monday by his bedtime (~22:30-23:30 IST)" [V SATURDAY_RUNBOOK2.md] |
| Per-draw sd (public and private) | central 0.35; tested 0.2 / 0.8 / 1.65 | our three v7-like draws 34.44 / 34.72 / 34.86 (sd 0.21). Likelihood of that spread: sd 0.2 : 0.35 : 0.8 : 1.65 = 7.9 : 5.6 : 1.5 : 0.36, so the FORGE value 1.65 (stock NVARC reruns by others, HANDOFF line 629) is ~20x less likely [M] |
| Degradation D (shared by public and private of the same run) | P 0.15, D = -U(0.5, 4); tested 0.30 with -U(0.5, 6) and -U(0.5, 10) | forum 753315 / 753659 / 753820 / 753865 (top-50 teams -5 to -30). Our pipeline is less exposed: NVARC is 4 independent GPUs (no inter-GPU link), weights are Kaggle Models; only the TP4 Qwen phase and the two notebook-output bundles are exposed. Our 3 draws in the degraded window (10-23..10-27) were all healthy, and 4 commit hosts (v4-v7) read max decode 575-602 tok/s and server up at +6.8..+7.9 min [V work_2026-10-23/v4b_v*_commit] |
| Errors | infra 7 % per submission; persistent code failure on the scorer v7.4 5 %, v7.3 3 %, noTB 2-4 % | CPMP "Kaggle Error" 3 days (753659); our record 6 COMPLETE since the 09-11 flush bug [V subs listing] |
| Config effects | v7.3 = h(TB + r1), v7.4 = v7.3 + h rows8; TB N(0.43, 0.15), r1 N(0.10, 0.10), rows8 N(0.45, 0.25), h N(1, 0.25); private = public effect + N(0, 0.15) | FORGE_PLAN 2 and qb_engine (+0.43, 0.31-0.59), runbook 7 EV table |
| Gates | P(G-R) 0.6, v7.4 G-C non-TB pass 0.90, v7.3 0.93, both TB builds TB_ONLY 0.10 | FORGE_PLAN 2; the 0.90/0.93 include a slow-host 2a FAIL (runbook 6) |
| Commit queue | a G-C kernel waits an extra U(1,8) h with P 0.2 (tested 0, 0.4); wall 2.1 h (+-0.3), rows8 1.8 h | EXP-T push-to-result 2 h 10 (10-27); 10-07 week 7-17 h queues; staff: commit pool is separate from scoring (747515) |
| Wave order | v73 + v74 at 00:07, rows8 into the first free slot, x1t into the second; crons every 30 min; poller lag <= 20 min | saturday_go.py WAVE1, runbook 0-3 [V] |
| X1-T-K | true token ratio rho in {0.8, 1.0, 1.25, 1.5} w.p. {.15, .5, .25, .10}; P(GO) from the AB-48 power table (0.03 / 0.16 / 0.45 / 0.68); points = 2.8 x (rho x Q - 1), Q ~ U(0.89, 0.96) | X1TK_PREREG.md power table; runbook 4.3 speed rule; my rho prior gives P(GO) 0.27 (GOLD2 5.2.1 says 0.10-0.20) |

Not modelled: the NTL session's slot use (it waits for all four wave-1 kernels and for 2 free-slot ticks, so it cannot
delay the S1 path), and quota as an explicit budget (handled in section 6).

## 2. Q1: the S1 decision

Sim, S2 rule "same", X1-T-K off. Columns: P(S1 = v7.4), P(S2 lands by Mon 17:30 / by 23:59), E[max] with floor-34.0 picks
at Mon 17:30 / at the deadline. Full table: endgame_sim_output.txt Q1.

| Turnaround | Policy | P(v7.4) | S2 by 17:30 / 23:59 | E[max] 17:30 / 23:59 |
|---|---|---|---|---|
| central 20-30 | fast (v7.3 first) | 0.09 | 0.920 / 0.964 | 0.728 / 0.735 |
| | wait 6 h | 0.35 | 0.885 / 0.963 | 0.735 / 0.747 |
| | **wait 9 h (current)** | 0.42 | 0.857 / 0.961 | **0.757 / 0.774** |
| | wait 12 h | 0.48 | 0.843 / 0.957 | 0.776 / 0.795 |
| | reorder + 12 h | 0.49 | 0.859 / 0.957 | 0.783 / 0.799 |
| worse 24-34 +3/d | fast | 0.09 | 0.364 / 0.779 | 0.594 / 0.697 |
| | wait 9 h | 0.42 | 0.178 / 0.606 | 0.640 / 0.714 |
| | reorder + 12 h | 0.49 | 0.244 / 0.646 | 0.676 / 0.747 |
| bad 28-38 +3/d | fast | 0.09 | 0.012 / 0.232 | 0.499 / 0.560 |
| | wait 9 h | 0.42 | 0.000 / 0.094 | 0.606 / 0.624 |

- **Answer (1): waiting for v7.4 stays right in every turnaround world**, by +0.03 (central) to +0.11 (bad). The
  framing "v7.4's +0.45 on one draw vs the risk S2 misses" resolves for waiting because:
  - waiting moves S1 from ~R+2.3 h to ~R+4.3 h (G-R pass branch);
  - that lowers P(S2 lands by the deadline) by 0.003 (central) and ~0.17 only when T is so slow that S2 rarely
    counts anyway, in which case S1's config is the whole game.
- **The cutoff should not be tightened** (6 h: -0.02; 4.5 h: -0.09). Relaxing it to 12 h gains +0.02 when commits
  queue (PQ 0.2), +0.035 at PQ 0.4, and 0 at PQ 0 (Q1b). Past 12 h the extra gain is +0.003: keep a bound.
- **Commit-queue dependence:** with a fast commit queue the cutoff never binds, and every wait policy ties (0.795).
  The value of all cutoff/order changes is insurance against a slow commit queue, which the 10-30 forum makes more
  plausible than on 10-28.

## 3. Q2: what S2 should be

Same seed, wait 9 h, E[max] at 17:30 / 23:59 / K6 (combo_check_output.txt, endgame_sim_output.txt Q2):

| S2 rule | central | P_ERR 0.15 | worse T |
|---|---|---|---|
| same (current: 2nd draw of S1's config; v7.4 unhealthy -> v7.3) | 0.754 / 0.771 / 0.769 | 0.707 / 0.725 / 0.723 | 0.631 / 0.709 / 0.701 |
| retry (S1 ERROR or < 31: same config again) | 0.758 / 0.775 / 0.773 | 0.717 / 0.737 / 0.735 | 0.632 / 0.711 / 0.704 |
| upgrade (retry + S1 v7.3 by cutoff, v7.4 passed later: S2 = v7.4) | 0.768 / 0.790 / 0.788 | 0.726 / 0.749 / 0.748 | 0.632 / 0.716 / 0.709 |
| switch_low (v7.4 healthy but below v7's mean: S2 = v7.3) | -0.015 vs same | | |
| diversify (always the other config) | -0.03 vs same | | |

- **Second draw of the same config wins** over diversifying: the config effect is shared and positive, and the max-of-2
  bonus of two v7.4 draws (~0.2 at SD 0.35) beats hedging into a +0.45-weaker config.
- **A low-but-healthy S1 is more likely infra than config** (P(deg) 0.15 vs a small chance that rows8 or TB is truly
  negative after passing its gates), so keep G-H 31 (not the 34.0 floor) as the S2 health test.
- **T twin (rule 2) stays:** with GO, its own G-C and T SPEED, the twin replaces the second base draw for about +0.25 E[max]
  per twin actually used (false GOs included; P(twin = S2) 0.166). That is +0.04 overall at P(GO) 0.27.
- **After an S1 ERROR:** "Kaggle Error" (no notebook exception) means retry the same config; "Notebook Threw Exception"
  or a timeout means fall back to v7.3. With S1 landing Sun ~05:30-16:30 IST, Eesh is awake, so pre-approval is worth
  only +0.003 (central) to +0.005 (worse T). Asking him is fine; a fast answer matters more than the rule.
- **Upgrade** captures most of the 12 h cutoff's value (they cover the same branch: v7.4 passes after T0 + 9 h). Same
  seed: wait 9 h + upgrade 0.768/0.790; wait 12 h + same 0.772/0.792; wait 12 h + upgrade 0.777/0.798.

## 4. Q3: the final-pick rule

Pick rules (wait 9 h, S2 same), E[max] at Mon 17:30 (deadline in endgame_sim_output.txt Q3):

| World | K1 G-H 31 + EV (current decide) | **K2 floor 34.0 + EV** | K2b 34.5 | K3 top-2 public | K4 Bayes | K5 always one v7 | K6 adaptive |
|---|---|---|---|---|---|---|---|
| central | 0.724 | **0.752** | 0.751 | 0.739 | 0.752 | 0.633 | 0.768 |
| no degradation | 0.809 | 0.809 | 0.806 | 0.792 | 0.809 | 0.683 | 0.824 |
| deg 0.30, -0.5..-6 | 0.618 | 0.677 | 0.679 | 0.669 | 0.678 | 0.570 | 0.694 |
| SD 0.8 | 0.921 | 0.958 | 0.935 | 0.908 | 0.960 | 0.771 | 0.971 |
| SD 1.65 | 1.349 | 1.338 | 1.312 | 1.290 | 1.368 | 1.054 | 1.350 |
| SD 0.8 + deg 0.30 | 0.790 | 0.877 | 0.859 | 0.838 | 0.876 | 0.695 | 0.891 |
| worse T 24-34 | 0.611 | 0.631 | 0.630 | 0.623 | 0.630 | 0.567 | **0.700** |

- **Floor 34.0 is the robust choice:**
  - It ties the Bayes posterior rule at SD 0.2-0.8.
  - It beats G-H 31 by +0.03 central and +0.06..+0.09 under heavy degradation.
  - It loses only 0.01 to G-H 31 in the SD 1.65 world, which our own draws make ~20x less likely.
- **Implied Bayes break-even** for ONE new draw against a v7 anchor (planner prior SD 0.35, P(deg) 0.15): v7.4 34.53,
  v7.3 34.38, noTB 34.39-34.51, v7.4 twin 34.66. At SD 0.8: 33.9-34.3. So 34.0 is the round number that holds across SD.
  Between 34.0 and 34.5 the max with the other pick dominates, so the choice of floor there is worth < 0.002.
- **"Never by public score"** (FORGE 5) rested on a per-draw sd of 1.65. With sd ~0.2-0.4, public score is informative.
  Pure top-2 public (K3) is still worse than the floor + EV (-0.013): it drops a slightly unlucky second v7.4 draw for
  v7's lucky 34.86. It is the right **fallback** when S2 lands too late for a manual pick (K6).
- **K6 (adaptive timing):** pick by K2 at bedtime if S2 has landed. If S2 is still scoring, leave the selection
  EMPTY so that Kaggle's auto-pick (best 2 public) applies at the deadline. +0.016 central, **+0.069 at T 24-34**, 0 at
  T 18-27. An alarm at Tue ~04:45 IST (Mon 23:15 UTC) to apply K2 by hand is as good or slightly better (K2 at the
  deadline: 0.769 central, 0.708 worse).
  - [U] The auto-pick wording must be read on the competition's Submissions page. The usual Kaggle text says that if 2
    submissions are not selected they are chosen by best public score. It is not clear whether selecting exactly 1
    auto-fills the 2nd. If the page says otherwise, use the alarm only.
- **Provisional picks:** the runbook says "as soon as two healthy best-config draws exist (likely Sunday evening IST)".
  At 24 h+ that is Monday, after S2 lands. On Sunday evening set {S1 if >= 34.0 else 57592836, 57675966}, so that a
  sensible pair is in place. Clear it on Monday night only under K6.

## 5. Q4: S3

- P(S3 lands by 23:59): 0.08 at T 18-27 h, 0.000-0.002 at every slower T (Q1 table). Value ~0.
- It costs nothing: scoring does not bill quota, and a pending S3 cannot hurt the picks.
- **Rule:** keep it pre-approved, but submit at max(Mon 00:00 UTC, S2 landing) with no waiting (already decide's rule).
  The only real upside is a host rule change. 753723 proposes "submitted >= 12 h before the deadline counts", so S3
  should go in before Mon 11:59 UTC whenever S2 has landed by then (central: about half the time).
- Config: the leader (best healthy config by EV), as now. If a rule change makes S3 count, the 34.0 floor also governs
  whether it may replace a pick.

## 6. Q5: quota and X1-T-K

Sim (same seeds, X1-T-K on vs off; E[max] at 17:30 / 23:59 / K6):

| World | delta from X1-T-K |
|---|---|
| central | +0.037 / +0.041 / +0.041 (P(twin = S2) 0.166) |
| T 18-27 | +0.041 / +0.042 / +0.041 |
| worse T 24-34 | +0.008 / +0.027 / +0.028 |
| SD 0.8 | +0.030 / +0.033 / +0.033 |
| deg 0.30 | +0.029 / +0.032 / +0.032 |

- These assume P(GO) 0.27. At GOLD2's P(GO) 0.10-0.20, scale by ~0.4-0.75: **+0.02 (+0.01..+0.03)**.
- **Quota cost:**
  - Wave 1 = v73 3.0 + v74 3.0 + rows8 2.8 + x1t 11.6 = 20.4 h. NTL up to 5.4 h. That leaves 4.2 h: one 3 h commit (a
    repush, a noTB build or the twin's G-C), not two.
  - Without x1t, ARC keeps ~15.8 h: room for every failure branch plus up to ~3 G-C runs of S2 candidates found by the
    other forge-2 miners.
  - Insurance value of the 11.6 h: about 0.01. P(the S1 path needs >= 2 extra commits) ~0.02 (TB_ONLY then a failed
    noTB G-C ~0.01; two infra G-C failures ~0.01), at a loss of ~0.5 each.
  - Opportunity cost against a forge-2 S2 candidate: a candidate worth +0.1 over S1's config, with a 3 h G-C, is worth
    about the same as X1-T-K in E[max] (S2 can carry only one change).
- **Verdict:** keep X1-T-K (net ~+0.01..+0.03; built, tested and pre-registered), with a quota guard:
  - Hold it (`python work_2026-10-27/saturday_go.py go --skip x1t`) if, when its slot frees, the S1 path has used or
    needs an extra commit: TB_ONLY (noTB pushed), a G-C FAIL or MISSING needing a repush, or no row passed.
  - In the TB_ONLY branch the twin of a noTB build cannot even get its 3 h G-C next to NTL, so x1t is worth ~0 there.
  - Drop it entirely if a forge-2 S2 candidate with EV >= +0.1 needs the quota and Eesh OKs that candidate.

## 7. Dead (checked; each is negative in the sim)

| Idea | Result |
|---|---|
| S1 = v7.3 at its first PASS ("fast"), S2 = v7.4 | -0.03 (T 18-27) to -0.11 (T 28-38) vs waiting |
| Tighter S1 cutoff (6 h / 4.5 h) to protect S2 | -0.02 / -0.09; S2's landing barely moves |
| S2 diversify (v7.4 then v7.3) | -0.03 |
| S2 = v7.3 after a healthy-but-low v7.4 | -0.015 |
| Always keep a v7 draw as one pick (hedge) | -0.12 |
| Top-2 public as the primary pick rule | -0.013 vs floor + EV (fine only as the late-S2 fallback) |
| A Friday 10-30 resubmission of v7 (no quota needed) | It would be pending until ~Sat 06:00 at 24 h, blocking S1; a third v7 draw adds ~0 to E[max]; Eesh said "dont resubmit". Dead |
| Tighten the S2 health test from G-H 31 to 34.0 | Low S1 is mostly infra; redrawing the same config is right (the "switch_low" result) |

## 8. Recommended rules and what each needs from Eesh

| # | Rule | EV central (range) | Needs from Eesh | Engineering |
|---|---|---|---|---|
| R1 | Keep S1 = v7.4 if G-R + own G-C, else v7.3, else noTB (no change) | 0 (protects +0.03..+0.11 vs fast) | nothing | none |
| R2 | Picks: floor 34.0 + offline EV; 1 eligible new draw -> it + 57675966; 0 -> 57675966 + 57592836 | +0.03 (0..+0.09) | OK the floor (pending since 10-30 04:40) | decide prints G-H 31 picks; apply the floor by hand on Mon or patch HEALTHY-for-picks only (tests) |
| R3 | Pick timing: alarm Tue 04:45 IST to re-pick after S2 lands; if S2 is pending at bedtime and the page wording confirms auto-pick, leave the selection empty | +0.017 (0..+0.08) | set the alarm; read the Submissions-page auto-pick wording on Sunday | none |
| R4 | S2 after S1 ERROR: retry the same config ("Kaggle Error"); exception or timeout: v7.3 | +0.004 (0..+0.012) | OK in advance or answer fast on Sunday | none (decide already says ask Eesh) |
| R5 | S2 upgrade: S1 = v7.3 by the cutoff and v7.4 passes later -> S2 = v7.4 (first draw) | +0.015 (0..+0.035) | OK (outside rule 3) | none if the session asks him on Sunday; decide prints v7.3 d2 otherwise |
| R6 | S1 cutoff 9 -> 12 h (S1_CUTOFF_H) | +0.008 on top of R5 (0..+0.02); alone +0.02 | OK (changes approved rule 1) | one constant + test_saturday_go (73) + timeline (16 branches, ~10 min CPU); skip if the laptop is too hot, since R5 captures ~70 % |
| R7 | Wave-1 order v74 + rows8 first: `saturday_go.py push 1 --only v74 rows8` at the reset, then plain `go` | +0.008 on top of R5+R6 (+0.003..+0.02); +0.013 alone | OK (pre-registered order) | change the first cron's prompt or run the command by hand at Sat 00:05 UTC; costs ~2 h of S1 time in the TB_ONLY branch (P 0.1, included) |
| R8 | S3 pre-approved, submitted at max(Mon 00:00, S2 landing), before Mon 11:59 UTC when possible | ~0 (0..+0.01) | already approved | none |
| R9 | X1-T-K kept with the quota guard (`go --skip x1t` in the TB_ONLY / repush branches) | +0.02 net (-0.005..+0.04) | FYI; OK to drop it if a forge-2 S2 candidate needs the quota | none (the go flag exists) |

## 9. Limits

- The commit-queue model (PQ) drives all cutoff and order results. With fast commits (the 10-27 experience, 2 h 10),
  R6 and R7 are worth ~0 and R5 never fires.
- Turnaround is uniform with a linear drift. A heavy right tail (a 40 h+ scoring) makes S2 itself unreachable.
  Every policy then collapses to "S1's config is all that counts", which again favours waiting for v7.4.
- The degradation model has D identical for public and private apart from 10 % noise. If degradation hits tasks
  unevenly (an engine death mid-run with task order correlated to the split), public under-reads it and the floor is
  less protective. The route order is not tied to the public/private split [U], so this is unlikely.
- The X1-T-K prior (P(GO) 0.27) is mine and generous; GOLD2's 0.10-0.20 halves the X1-T-K numbers.
- Kaggle's auto-pick behaviour is [U] until the Submissions page wording is read.
