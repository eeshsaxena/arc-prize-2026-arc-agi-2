# HANDOFF: ARC Prize 2026 (ARC-AGI-2)

> Newest information is at the TOP. Older sections further down are superseded wherever they conflict.

> **11-04: COMPETITION CLOSED; repo PUBLIC at https://github.com/eeshsaxena/arc-prize-2026-arc-agi-2 (Eesh: "add to github publi").**
> - **Final public:** S2 57868990 (v7.3p) = 34.03, S1 57830641 = 33.19, best 57675966 = 34.86. Public rank at the close 154 / 3,627 (top 1 Tufa Labs 88.06). The private result was not out on 11-04.
> - **Picks:** the K2 rule (S2 >= 34.0) would have swapped S2 in for 57592836. Which two Eesh actually selected is not visible from the CLI. If he selected none, Kaggle auto-picks the best two public entries (57675966 + 57592836).
> - **Repo:** `.gitignore` is an allowlist (md / py / sh / cmd / ipynb / kernel-metadata.json). It excludes data, weights, wheels, outputs, `sat_out/`, scraped web / forum text, pulled third-party notebooks and cloned repos (NVARC, TRM, duck_harness/repos). The pre-push audit found no keys or tokens, including in the embedded kit blobs. The uni-box ssh targets in this file are redacted to `<user>@<uni-box-*-ip>`; the real address is in memory. After any edit: `git add -A && git commit && git push`.
> - **Crons:** endgame tick 7bc07559 deleted. The final-hours cron 8b06fd75 delete was declined by Eesh, so it is left as is (it only matches 11-03).

> **11-01 10:41 UTC (16:11 IST): S1 LANDED 33.19 public; S2 SUBMITTED = v7.3p version 1 (ref 57868990, PENDING since 10:40:53 UTC).**
> - **S1 (57830641, v7.3 v1): COMPLETE, public 33.19, after ~27.4 h.** Healthy (G-H >= 31.0) but 1.5-1.7 below the v7 draws (34.86 / 34.72). It is below the 34.0 pick floor, so it is not a final pick.
> - **S2:** the poller submitted at 10:40:52 UTC, 20 min after S1 landed, and exited. Submissions used from 10-31: 2 of 3.
> - **S2 timing:** at S1's ~27 h, S2 lands ~Mon 14:00 UTC, before the deadline (Mon 23:59 UTC). It only becomes a pick if its public score is >= 34.0 (K2 rule).
> - **PICKS-K2 now:** 57675966 (v7 draw 2, 34.86) + 57592836 (v7, 34.72). Eesh selects them by hand on Kaggle before Tue 05:29 IST. The final-picks alarm c82b6652 fires Tue 04:43 IST.
>   - The plain PICKS line (57830641 + 57592836, offline EV only) is NOT what to select.
> - **S3:** with Kaggle's pending limit, S3 can only go after S2 lands (~Mon 14:00 UTC) and would land after the deadline, so it cannot be picked. Harmless if the driver submits it, but worthless.

> **11-01 10:20 UTC: session restarted again (the poller died ~10:00); S2 POLLER RE-ARMED** (task b32lms5o2, `submit_poller.sh 1 21 arc-agi2-hybrid-v73p`, until ~Mon 07:20 UTC). S1 still PENDING at 27.1 h. Crons 7bc07559 / 8b06fd75 / c82b6652 survived. Timing: S2 lands by the deadline only if (S1's landing time + S2's scoring time) <= Mon 23:59 UTC. At ~30 h of scoring, S1 must land by ~Sun 18:00 UTC.

> **11-01 06:58 UTC: S2 POLLER RE-ARMED** (task bzf7er1he; log "poller start: arc-agi2-hybrid-v73p version 1, max 26 h", then "a submission is pending, wait"). S1 still PENDING at 23.7 h. Eesh no longer needs to start it by hand; if he also starts one, the duplicate only hits the 1/day refusal.

> **11-01 04:40 UTC (10:10 IST): session restarted; the S2 poller had died with it (last log line 04:19:47 UTC).**
> - S1 (57830641, v7.3 v1) is still PENDING at 04:39 UTC, 21.4 h after submission.
> - Re-arming `bash work_2026-10-07/hybrid/submit_poller.sh 1 26 arc-agi2-hybrid-v73p` (MAXH 26 h: until ~Mon 06:40 UTC). NOT armed yet: the permission check gave "no verdict" 5 times in a row (Bash and PowerShell). Fallback: the hourly endgame tick 7bc07559 prints and arms the S2 command within ~1 h of S1 landing. The next tick should also retry this re-arm (check `ps` / the log first). By 06:00 UTC the permission check had timed out on this exact command 8 times (it accepts `go`), so the cron path may hit the same wall. Eesh was asked (push 04:59) to run the poller himself in Git Bash; a new "poller start" line in the log means it is armed.
> - **Forum (06:00 UTC check, scratchpad improve1031/forum/new_since_1031_0930.txt):** no staff post since María 10-30 18:16. Participants (rank 2 and 9) ask for queue priority; no answer.
> - Crons survived the restart: 7bc07559 (endgame, hourly at :13 IST), 8b06fd75 (final hours), c82b6652 (picks alarm, Tue 04:43 IST). The expired Saturday tick 6fbd158b was deleted.

> **10-31 13:55 UTC (19:25 IST): X1TK NO-GO -> S2 IS FINAL = v7.3p version 1. Its poller is ARMED (task behog8dny).**
> - **X1-T-K verdict NO-GO:** T 1.0 14/48 vs T 0.6 16/48 on 48 paired keys, rho 0.88, lb80 0.74. v7 keeps T 0.6; no T build is pushed.
> - **Every candidate is settled:** rows8 FAIL (v7.4 out), X1TK NO-GO (T out). ev_choice = v7.3p (EV +0.53, G-C PASS), and nothing can change it. **No more Kaggle GPU runs are needed.**
> - **Poller armed early by hand:** `bash work_2026-10-07/hybrid/submit_poller.sh 1 40 arc-agi2-hybrid-v73p`, the same command decide will print once S1 lands (MAXH 40 instead of 30, so it lasts until ~Mon 06:00 UTC).
>   - It submits only when nothing is PENDING (Kaggle's pending limit) and no submission is dated today (UTC). So S2 goes in within 20 min of S1 landing, not at the next hourly cron tick.
>   - Log: work_2026-10-07/hybrid/submit_poller.log. First line 13:55:55: "a submission is pending, wait".
>   - The crons must NOT arm a second poller while this log line is younger than 25 min. A duplicate would only hit the 1/day refusal, never a 4th submission.
> - **If the session dies** (it kills the poller): re-run the same command once, after checking the log and `kaggle competitions submissions`.
> - **Preflight 13:25 UTC FAILED once:** inputs_check read the NVARC model sorokin/qwen3_4b_grids15_sft139 as not public. A direct GetModel at 13:50 read public, canUse True, v1, 7,267,271,302 B, and the 13:53 preflight PASSed: a transient API error.
> - **S3:** with Kaggle's pending limit and 24 h+ scoring, S3 would be submitted only after S2 lands (~Mon) and would land after the deadline. Effectively S2 is the last shot.

> **10-31 ~12:00 UTC: uni box reachable via Tailscale (`ssh <user>@<uni-box-tailscale-ip>`, verified).**
> - **GPU:** its single V100 16 GB is at 100% with 14.5 GB used by an NTL job (train_l24.py stage 1, Llama-3.1-8B, 21 h in). Left untouched.
> - **No ARC job for it:**
>   - After the rows8 FAIL, ARC's remaining Kaggle spend is only x1t's tail + at most v73tp (~4.4 of 12.5 quota h), so quota is no longer the bottleneck.
>   - The remaining gates need 4x L4 + the 27B FP8 model (no FP8 / bf16 on a V100).
>   - Every submittable build needs its own Kaggle commit run.

> **10-31 11:56 UTC (17:26 IST): rows8 v3 (no merged arms) ran fully; G-R FAIL on R2-3 (search equivalence). v7.4 / v7.4p are OUT for good.**
> - **Data:** 8/8 tasks with both arms complete (the RAM fix worked).
> - **Speed:** R2-1 DFS ratio 0.751 (PASS, <= 0.82). R2-2 c8/c4 1.035 (PASS). R2-4 / R2-5 PASS (peak 17.1 GB).
> - **R2-3 FAIL:** top-2 identical on 9/11 outputs (81.8% < 90%). On 4a21e3da_0, 4x4's best candidate 7155fe47 (-22.22) never appears in 2x8's list: a real search change, not a near-tie. Booking: drop rows8 (by the ratio alone it would be +0.25).
> - **Pre-registered gate kept, not relaxed after seeing the result.** policy_pushes now never pushes v74p / v74tp.
> - **S2 path:** v7.3p (EV +0.53) unless X1TK GO (~13:06 UTC) + v7.3p T1.0's own G-C + T SPEED PASS make v73tp better. On GO, go pushes v73tp at once (its twin v73p has PASSed).
> - **Quota:** only x1t (~2.4 h) and v73tp (~2 h) are left to spend.

> **10-31 ~11:50 UTC (17:20 IST): GPU QUOTA IS TIGHT (Eesh: "only 12h 40m available"). Driver made quota-aware; uni box unreachable.**
> - **Live quota:** `kaggle quota` 11:47 UTC read 12.49 h left (refresh 11-07, after the deadline). 4x L4 bills 2x (forum: "4xL4 costs twice the compute of the gpu quota").
>   - The big consumer was x1t: ~6 h of runtime = ~12 h of quota.
>   - A path-fixed commit run is short: the v73 / v73p logs span 0.85 h, so ~2 quota h each.
> - **Submissions need no quota:** staff (forum) say "gpu use when submitting is not subject to user quota". S2/S3 of already-committed versions (v73p v1, later v74p...) work at 0 quota.
> - **Pending limit is Kaggle's own:** staff topic 747515: "If your team's previous submission is still scoring, you will need to wait until it finishes to submit again." So S2 must wait for S1 to land; this is not just our rule.
> - **Uni box:** ssh <user>@<uni-box-lan-ip> timed out. It is reachable only from the campus network (no VPN). It also could not stand in for these runs: a V100 has no FP8 / bf16 for the 27B model, the G-R / X1TK benches measure 4x L4, and every submittable build needs its own Kaggle commit run.
> - **Driver changes (backup: scratchpad improve1031/saturday_go.before_quota.py):**
>   - `policy_pushes`: a ROWS8 build only after G-R **PASS** (was: unless FAIL). A T build only on X1TK GO **and after its T 0.6 twin's own G-C PASS** (v74tp waits for v74p, v73tp for v73p, which has passed).
>   - New `quota_left()` (read-only `kaggle quota`) + `active_quota_h()`. push_cmd refuses a hybrid commit push when the quota left minus 2 x the active kernels' remaining hours is < QUOTA_FLOOR_H = 3.0.
>   - Live check 11:47: 12.49 left, 3.39 committed to rows8 + x1t, so ~9.1 h free = v74p + v73tp + v74tp (~6 h) with margin.
>   - Tests: test_policy_1031 (P1 / P3 updated, P3b-P3e new) and test_saturday_go ALL PASS. Timeline 16/16 scenarios PASS; I12 tripped only because the live 11:56 go ran during it.
> - **Expected sequence:**
>   - rows8 v3 lands ~12:05; on G-R PASS the next tick pushes v74p.
>   - x1t lands ~13:06; on GO it pushes v73tp at once, and v74tp after v74p's G-C PASS.
>   - S2 = ev_choice once S1 lands.

> **10-31 10:30 UTC (16:00 IST): rows8 v2 FAILED on data (0 tasks), root cause found, v3 pushed with the merged-LoRA arms off.**
> - **What happened:** v2 ran 7.8 min. All 4 workers wrote `start` + `pin`, then died with no error record and no `done`. v1 was the same for ranks 0-2; only rank 3 ran, which is why v1 had just 2 tasks.
> - **Cause: host RAM.** Each worker pins a 6.9 GB CPU copy for the merged-LoRA side experiment (step 1b, MERGED gate; G-R never reads it). With 4 workers training on top of that, the container limit (177 GB) is hit and the workers are killed (SIGKILL, so nothing is logged).
>   - v2 evidence: rank 2's pin left cg_avail 104 GB, and rank 3's start saw only 30 GB.
>   - By rank 3's pin it was back to 173 GB, so ranks 0-2 were dead by then.
> - **Fix:** `build_kernel.py --no-merged`, the builder's own step 1 mode.
>   - arc_solver / arc_decoder / arc_loader / bench_rows8.py are byte-identical to the reviewed kit. Only plan.json loses the M steps and `--merged 1` becomes `--merged 0`. The G-R thresholds are unchanged.
>   - New rows8_bench.py sha de7f7c7c. saturday_go.py accepts it as BENCH_SHA_NOMERGED next to the reviewed 1476e1d0; test_saturday_go + test_policy_1031 still ALL PASS.
>   - Backups in the scratchpad: improve1031/kaggle_bench.merged_backup/ and saturday_go.before_nomerged.py.
> - **rows8 version 3 pushed 10:29 UTC**, 88 min guard, result ~12:05 UTC. x1t is still running (~13:06 UTC). At 10:54 v3 was still RUNNING (v2 had died at 8 min).
> - **Quota (kaggle quota 10:55 UTC):** GPU used 14.39 h, 15.61 h remaining (refresh 11-07). The quota burned faster than wall-clock x sessions since 07:20 (~1.4x). Rough plan after x1t + rows8: v74p + v73tp + v74tp at ~3.5 h each fits, with ~1 h to spare.
> - **If G-R PASSes:** go pushes v74p (the policy) at the next free slot; v7.4p's own G-C is then needed before it can be S2.
> - **If G-R FAILs:** v74p is never pushed, and S2 = v7.3p (or a T build on X1TK GO).

> **10-31 09:40 UTC (15:10 IST): v7.3p G-C PASS, rows8 rerun pushed, forum quiet, crons restored.**
> - **v7.3p version 1: PASS (FAIL none).** Its host had the new layout ("competition data: /kaggle/input/competitions/..."); the old-layout branch is covered only by the resolver simulation. 120 tasks / 172 outputs, routing equal to v7's. It is now ev_choice's S2 pick (+0.53) unless v7.4p or a T build qualifies.
> - **rows8 version 2 pushed 09:38 UTC** (`push 1 --repush rows8`), result ~11:20 UTC (<= Sun 04:20). x1t is still running (~13:06 UTC). Both slots are busy.
> - **Next:** on G-R PASS, go pushes v74p at the next free slot (policy_pushes shows [v74p] now that rows8 reads PENDING). On X1TK GO, go pushes v73tp (and v74tp unless G-R FAILs).
> - **Arming caveat:** ev_choice counts only PUSHED / running candidates as "can still change". A NOT_PUSHED v74p does not hold S2 back. This only matters if S1 lands before v74p is pushed, which is unlikely (S1 ~Sun 07:00+ UTC).
> - **Forum (read 09:35 UTC, scratchpad improve1031/forum/new_since_1031_0300.txt):** nothing new from staff since María's 10-30 18:16 post (no deadline or process changes). The one new topic is 754507, a non-staff guess that the private set is harder than the semi-private one. CPMP's 09:00 UTC comment on 753723 (msg 3547697) is in the topic list but not visible logged out (probably deleted).
> - **Crons (fixed 09:45 UTC):**
>   - **6fbd158b:** the Saturday tick, `17,47 15-23 31 10 *` IST, with the 10-31 policy text. It replaces aa71d91e, which was deleted at ~08:00 UTC; CronCreate failed four times before this. There were no ticks between ~08:00 and 09:38 UTC.
>   - **7bc07559:** the endgame tick, `13 * 1,2 11 *`, with the policy text. It replaces e35e7675 and drops the "ask Eesh on S1 ERROR" rule.
>   - **Unchanged:** 8b06fd75 (final hours) and c82b6652 (picks alarm).

> **10-31 ~07:30 UTC: Eesh said "do whatever helps me win the competition" -> the 10-31 POLICY is in saturday_go.py (EV_POLICY, default on; SATGO_EV_POLICY=0 restores the 10-28 rules).**
> - **S2 / S3 rule:** the path-fixed build (v73p / v73tp / v74p / v74tp) with the best offline EV whose own G-C PASSed.
>   - ROWS8 builds also need G-R PASS. T builds need X1TK GO + T SPEED PASS against their T 0.6 path-fixed twin.
>   - This holds whatever S1 scored or if it ERRORs. Plain builds are only the fallback (then the 10-28 rules apply).
>   - Still 1 per UTC day, 1 pending, 3 in total.
> - **Automatic pushes:** `policy_pushes` asks go to push v74p (unless G-R FAILed), and the T path-fixed builds only on X1TK GO.
> - **ROWS8 RERUN (manual, once):** v1's G-R FAIL was a data shortfall (2 tasks < 6; ratio 0.818 passed). Run `push 1 --repush rows8` when a slot is free; go then pushes v74p.
> - **Builds:** make_pathfix_builds.py now also builds v74p_build (6e00722f) and v74tp_build (5eb611c2), RESULT ALL PASS. Records are in pathfix_builds.json; poller labels added.
> - **Tests:**
>   - New v8_tests/test_policy_1031.py 18/18 PASS.
>   - test_saturday_go and pull ALL PASS with the 10-28 rules pinned (SATGO_EV_POLICY=0).
>   - Timeline 16/16 scenarios PASS. Its I12 check tripped only because a live `decide` ran on the real state at the same time.
> - **Quota (kaggle quota, 07:20 UTC):** GPU used 5.11 h, remaining 24.89 h. The driver's ~3 h per hybrid estimate is conservative.
> - **Cron prompts:** both carry the policy text (6fbd158b Saturday, 7bc07559 endgame; see the 09:40 entry). A submit command that decide prints under EV_POLICY is in scope.

> **10-31 07:13 UTC: S1 SUBMITTED = v7.3 version 1 (ref 57830641, PENDING),** exactly per the approved rules.
> - **Gates:**
>   - G-R FAIL on data: 2 tasks had both arms complete (< 6 needed). The ratio 0.818 was under the 0.82 gate. Booking: drop rows8, so v7.4 is out.
>   - v7.3's G-C PASS (FAIL none).
>   - Eesh was notified by push.
> - **Session/network dropped again** ~03:35-07:00 UTC; the recurring crons survived.
> - **Two driver fixes, tests ALL PASS (go + pull):**
>   - PYTHONUTF8=1 for subprocesses. The Kaggle CLI writes the kernel log with cp1252 and dies on unsloth's sloth emoji, leaving a 0-byte log. That made v73 and rows8 read DOWNLOAD_FAILED / v8 FAIL from partial copies.
>   - remote_version() (see the 03:00 entry).
> - **NEW RISK: Kaggle hosts now have two /kaggle/input layouts.**
>   - v73's host: new layout (/kaggle/input/competitions/<slug>, /kaggle/input/notebooks/...).
>   - v74's and rows8's hosts: old layout (/kaggle/input/arc-prize-2026-arc-agi-2).
>   - v74 died in cell 8 (FileNotFoundError). rows8 survived only through its glob fallback. A CPU probe (eeshsaxena/arc-mount-probe) saw the new layout.
>   - Every build hard-codes the new path, so S1's scoring rerun can ERROR if it lands on an old-layout host.
> - **Path fix built:** `make_pathfix_builds.py` makes v73p_build (sha bc9409c2) and v73tp_build (ae9dd80a) from v73 / v73t. RESULT ALL PASS. The patch:
>   - a resolver in cell 1 points /tmp/arc_comp at whichever directory exists;
>   - 8 literals in cells 5, 6, 8 and 11 now read /tmp/arc_comp;
>   - `--tasks` is added to both qwen_extra strings;
>   - cell 9 (qwen_phase) is byte-identical, and the metadata matches apart from id/title.
> - **Registration:** v73p / v73tp are in the driver as wave 2 (PATHFIX map, EV as v73 / v73t, SUB_TAG, LABEL, records in pathfix_builds.json) and in submit_poller.sh. decide NEVER picks them by itself.
> - **v73p commit run:** pushed by hand 07:19 UTC (version 1, RUNNING); the driver adopted it via remote_version. `go` pulls it and reads G-C as for v73.
> - **ASKED EESH (pending):** may v7.3p (after its own G-C PASS) replace v7.3 for S2/S3, and be S2 if S1 ERRORs? May v7.3p T1.0 replace v7.3 T1.0 on X1TK GO? Until he says yes, the approved rules stand: S2 = v7.3 draw 2.

> **10-31 03:00 UTC (08:30 IST): WAVE 1 STARTED ~3 H LATE. v74 + rows8 are QUEUED on Kaggle.**
> - **Why late:** the network/session was down from ~10-30 19:36 UTC (ENOTFOUND) until Eesh's "Try again" at ~02:58 UTC. The 05:32 / 05:37 IST one-shot crons never ran. The recurring crons survived; the Saturday ticks continue.
> - **What ran:** preflight PASS at 02:59. `push 1 --only v74 rows8` gave push_error twice for v74 (RemoteDisconnected, a lost reply), then rows8 pushed (version 1, T0 03:01:03Z). The next push saw v74 already on Kaggle (QUEUED) and adopted it with version "?".
> - **Manual fix:** ApiGetKernel reads v74 current_version_number 1 (id 141870459), so it was not double-pushed. In saturday_state.json, v74 was set to version 1 and given a `pushed` record dated 03:00:12. The backup is in the scratchpad (improve1031/saturday_state.before_v74fix.json).
> - **Driver fix:** saturday_go.py `remote_version(slug)` now reads the API's current version when it adopts a kernel it never saw pushed. It is off under the fake CLI or a dry run. test_saturday_go ALL PASS, pull ALL PASS, timeline 16/16 scenarios PASS. The timeline's I12 check (the real state changed) tripped only because I ran a live `status` at 03:12 while it ran; the event log shows no test writes. A live call returns v74 = 1, and None for a slug that does not exist.
> - **NTL_SAT_PUSH is DISABLED** (Eesh 10-31 00:40 IST, memory feedback-ntl-no-saturday-submit), so ARC has both GPU slots all weekend. The NTL gate risk is moot.
> - **Forum (read 03:07 UTC):** staff (María Cruz, 753723, 10-30 18:16 UTC) say "no changes to the deadline or the submission process in these final 3 days". Pending submissions cannot be selected as final picks. The queue is 12 h+ and scoring 24 h+.
>   - The plan is unchanged: S1 today, S2 on Sunday after S1 lands, S3 a lottery.
>   - S2 lands in time only if S1 is submitted + 2 x turnaround <= Mon 23:59 UTC. With S1 at ~Sat 06:00-12:00 UTC, turnaround must be <= 30-33 h.
> - **Pre-reset audit (10-30 19:00-19:40 UTC):**
>   - Python 3.14 (plain `python`) gives the same results as 3.12 on every suite and on the timeline; inputs_check and the builds checks pass.
>   - The Kaggle quota refreshAt read 2026-10-31T00:00:00. submission-limits read 1 allowed, none pending.

> **10-30 19:10 UTC: 1-SUBMISSION-PER-DAY CHECK (Eesh: "arc only has 1 submission per day"). Already enforced, no change.**
> - submit_poller.sh waits while any submission is PENDING or one is dated today (UTC). The live CSV header puts `date` in column 3, which matches the poller's awk.
> - saturday_go decide: MAX_SUBS 3, `today` is UTC, and it prints a command only when the slot is free.
> - Live listing: nothing pending; the last submission was 10-26 (v7 draw 2, 34.86).
> - Calendar: S1 uses Sat's UTC slot, S2 Sun's (after S1 lands), S3 Mon's. With 24 h+ turnaround, S3 probably lands after the deadline.
> - Friday's free slot is not usable: the builds have no committed version until the quota resets, and a v7 draw 3 would be a resubmit that would also block S1 while it is pending.

> **10-30 ~05:00 UTC: PRE-MORTEM FINAL REVIEW = READY** (task wxj1zjfqw; reviews the 10-28 TP4 / TIMELINE / FIXTURES work plus the edits of the earlier review attempt that died).
> - **Checks (CPU only, nothing pushed or submitted, the real saturday_state.json was never created):**
>   - qwen_phase.py sha 2c8e552c; `make_saturday_builds.py --check-only` RESULT ALL PASS; `x1t_kaggle/build_kernel.py --check` CHECK OK.
>   - Full `run_all_v8.py` (Py 3.12): **30/32**. The only failures are the known stale (f) build and (h) v7.1 fp8 notebooks. test_saturday_go 73/73, pull edges 10/10, timeline 16/16 branches, real-TB fixtures, rehearsal kit, inline commit, X1-T-K mock, t_speed selftest, v6 209/209, port and harness all pass.
>   - Real read-only `saturday_go.py preflight` (scratch state) at 04:01 UTC: **PASS**. inputs_check ALL PASS, builds ALL PASS, auth OK, all ten push dirs ready. `status --all`: arc-rows8-bench NO_SESSION, the other nine slugs not created.
>   - Read-only `kaggle competitions submissions --csv`: the header is `ref,fileName,...` with the outdated-CLI warning on its own line, so read_subs parses it.
>   - The 4 session crons (90bdd847, aa71d91e, 3eaf7caa, 19de4fed) are alive in this session (CronList).
> - **Earlier attempt's edits, verified and kept:**
>   - `CHAIN` order is v7.4, v7.3, v7.4-noTB, v7.3-noTB, the approved wording. So v7.4 TB_ONLY + v7.3 PASS gives S1 = v7.3 at once. Runbook 4.1, BUILDS 3.3, the tests and the timeline oracle all agree.
>   - The no-S1 message now says what failed. On a TB6 ENGINE_DEATH in both TB builds it says "ask Eesh; the noTB build is the likely fix". TB6 stays FAIL, as pre-registered, and no noTB is auto-pushed.
>   - read_subs tolerates a CLI notice line before the CSV header.
> - **This pass:**
>   - Doc fixes only: BUILDS 3.3 S2/S3 bullet (an unhealthy S1 means ask Eesh, per runbook 4.4); runbook 0 test count 73; runbook 6 gets a row for a 2a-only FAIL.
>   - No code changes were needed.
> - **New risk from the 10-30 forum read: slow hosts.** 2a (server up <= 600 s; v7 read 400 s) is a pre-registered G-C FAIL.
>   - If a slow-IO host pushes both TB builds past 600 s with everything else PASS, decide says ask Eesh. Eesh may accept a 2a-only FAIL by hand; the crons never do.
> - **24 h+ turnaround, simulated ad hoc** with the timeline harness (scratchpad timeline_24h.py), all invariants PASS:
>   - Landing 24 / 26 / 30 h gives S2 at Sun 04:43 / 06:43 / 10:43, which lands Mon 04:43-16:43, before the deadline.
>   - S3 is submitted Monday but lands Tuesday, so it probably does not count. That is harmless, since the picks use only landed healthy draws.
> - **Still open:**
>   - NTL_SAT_PUSH can take ARC's 2nd slot once wave 1 is pushed. A refused ARC push is retried by the next `go`. The timeline simulation does not model NTL.
>   - Auto-wave2 pushes (noTB / twin, 3 quota h each) rely on the crons' plain `go`; `go --no-auto-wave2` holds them.
>   - The proposed pick floor of 34.0 is pending Eesh. decide's picks still use G-H 31.0.

> **10-30 ~09:30 UTC: FORGE-2 ITEMS 1-3 APPLIED (Eesh: "continue"); item 4 (the S2 upgrade, a submission-rule change) is HELD until an explicit yes.**
> - saturday_go.py decide prints a new PICKS-K2 line (PICK_FLOOR 34.0 + offline EV, else the v7 draws). The plain PICKS line is unchanged. Tests: test_saturday_go ALL PASS, timeline 16/16, pull 10/10.
> - **Crons now:**
>
>   | ID | When | What |
>   |---|---|---|
>   | 32b3b9bf | Sat 05:32 IST | preflight + `push 1 --only v74 rows8` (reorder) |
>   | 90bdd847 | Sat 05:37 IST | preflight + go |
>   | aa71d91e | Sat, every 30 min | go |
>   | e35e7675 | 11-01/02 IST, hourly | go; relays PICKS-K2; asks on S1 ERROR; forum staff check Sun/Mon 06:00 UTC |
>   | 8b06fd75 | 11-03 00:13-04:13 IST | picks reminders |
>   | c82b6652 | Tue 11-03 04:43 IST | FINAL PICKS ALARM |
>
> - All crons are session-only. If the session restarts, re-create them from this table, or run `saturday_go.py status` then `go` by hand.

> **10-30 ~08:00 UTC: FORGE 2 DONE** (work_2026-10-30_forge/FORGE2_PLAN.md; critic: ACCEPT WITH CHANGES)
> - **Build side: nothing material.** No infra, engine or micro lever is worth more than +0.02 to the final; S2 stays a draw of S1's certified build.
>   - v7.4 is already IO-hardened: weights copied to /tmp ~5 min in, the vLLM bundle installed in the background, every deadline anchored at cell 1.
>   - The only remaining exposure is a slow inter-GPU host (~-1.5 pts, P ~0.07). There is no safe blind NCCL fix.
> - **Expected final under today's rules ~35.4** (v7.4 draw ~35.6, v7.3 ~35.2). Top-100 is out of reach (P < 0.1).
> - **Policy package ~+0.06 central, 0 quota, $0. Each item needs Eesh's yes; the answer is due by Fri 17:30 UTC = 23:00 IST.**
>   1. Pick floor 34.0 + offline EV. Provisional picks Sunday = {S1 if >= 34.0 else 57592836, 57675966}.
>   2. Final picks at the deadline if S2 lands late (Tue 04:45 IST alarm). Eesh's action.
>   3. Wave-1 reorder: an extra one-shot cron at Sat 00:02 UTC runs `saturday_go.py push 1 --only v74 rows8`. Leave 90bdd847 untouched.
>   4. S2 upgrade: if S1 = v7.3 by the cutoff and v7.4 passes later, S2 = v7.4. Only when decide prints a plain v7.3 second draw; a qualifying T twin still wins.
> - **Kept:** the 9 h cutoff, retry-on-ERROR = ask Eesh (the CLI cannot tell a Kaggle Error from a notebook exception), and X1-T-K with a guard.
>   - Guard: `go --skip x1t` only while decide asks for an extra S1-path commit, and for the rest of the week once a noTB build was pushed.
> - **Liveness is the top risk.** The laptop must stay plugged in, with sleep off and the lid open, until Tue 05:30 IST. The keep-awake tool releases after ~5 idle min, so it does not cover the night.
>   - Sat ~08:30 IST: check that v74 and rows8 are running on Kaggle.
>   - Sun: the submit_poller.log line must be < 25 min old.
>   - If anything looks dead: `saturday_go.py status`, then `go`.
> - Critic C7: pre-registered host-rule-change branches. (a) "submitted >= 12 h before the deadline counts": same plan. (b) Re-scoring of picks: drop the floor and pick by EV. (c) An extension: decide still caps at 3 subs.

> **10-30 ~04:40 UTC: FORUM READ** (work_2026-10-30_forum/FORUM_2026-10-30.md)
> - **Deadline:** a submission still scoring at 11-02 23:59 UTC probably does NOT count (staff retracted the opposite on 10-29, topic 751292).
> - **Turnaround is now 24 h+.** S1 and S2 should land in time; S3 (Mon 00:00) is a lottery ticket.
> - **Infra degradation hits top teams** (slow dataset IO, some slow 4x L4 hosts). Our weights are already Kaggle Models (staff's advice).
> - **No public notebook to fork:** the best public is 33.89.
> - **Proposed pick-health floor:** public >= 34.0, else fall back to v7 draws 57675966 (34.86) / 57592836 (34.72). Pending Eesh.
> - Pre-mortem final review re-running (task wxj1zjfqw).

> **10-29 ~09:30 UTC (note from the Name That LLM session): Saturday's GPU quota is SHARED, ARC FIRST (Eesh's choice).**
> - Windows task NTL_SAT_PUSH (`Downloads/name-that-llm/subs/sat_push.py`, every 15 min from Sat 00:05 UTC) pushes at most
>   2 NTL commit runs (~2.7 quota h each), one at a time, and only when all of these hold:
>   - ARC wave 1 (v73, v74, rows8, x1t) all have a version in `work_2026-10-27/saturday_state.json` (else it waits until
>     Sat 14:00 UTC, the fallback for "ARC driver not running");
>   - ARC active sessions (live status of all 10 ARC slugs) + NTL active <= 1;
>   - that free slot is seen on two NTL ticks >= 14 min apart (ARC's `go` gets the first chance at a freed slot);
>   - `kaggle quota` GPU remaining >= 3.5 h + ARC's unfinished wave-1 quota h + 3 h.
> - `saturday_go.py` ASSUMED_LIMIT=2 counts only ARC kernels, so while an NTL run is active a 2nd ARC push may be refused
>   for concurrency; the next `go` retries it. The NTL gate turns off after 11-02 23:59 UTC.

> **12:50 UTC 10-28: EESH APPROVED S1-S3 CONDITIONALLY ("yes to all three rules, keep improving").**
> - The approved rules:
>   1. S1 cutoff 9 h after the first push.
>   2. S1 never waits for a T twin.
>   3. S1 = v7.4 if G-R and its own G-C pass, else v7.3, else noTB; S2/S3 = further draws of the best healthy config.
> - Submit exactly what saturday_go decide prints under these rules, then notify him. Ask if decide says "ask Eesh" or anything falls outside the rules.
> - Memory: feedback-arc-conditional-submits.
> - Public LB 12:43 UTC: rank 115/3,467 at 34.86. Silver line ~33.06 (rank 169), top-100 36.25, gold (rank 16) 69.72.
> - **Session crons, re-created with that submission scope:**
>   - 90bdd847: Sat 05:37 IST, preflight + go.
>   - aa71d91e: Sat every 30 min.
>   - 3eaf7caa: 11-01/11-02 IST hourly.
>   - 19de4fed: 11-03 00:13-04:13 IST (final picks reminder).

> **10:30 UTC 10-28: v7.3 REAL-ENGINE REHEARSAL = PASS** (wf_d9130a9d-353)
> - **Box:** 58073737, PRO 6000 S, US. 46.5 instance-min, about $1.49. Two hosts refused ssh ("bad ownership of authorized_keys"; an onstart chown fixed it), and two success-false records were never billed. Credit is now $2.48, 0 instances.
> - **Streamed token_ids:** YES, 48/48 budgeted streams, with n_ids == completion_tokens.
> - **TB:** PROBE_TB OK. Forced 16 / exact 16 / fallbacks 0 (R1 11, R2 5); phrase ~0.7 s after p0.
> - **Watchdog:** the EngineCore SIGKILL was detected in ~1 s. Exactly one plain-v7 restart, up in 311 s; both in-flight keys were requeued and completed; the submission is valid (120 tasks / 172 outputs).
> - **R1 vs R3 tok/s (1.19x) is CONFOUNDED; do not book it.** The robust point: TB removes the 1.5-3.4 s re-prefill per commit.
> - **Two latent qwen_phase.py defects, NOT fixed on purpose** (neither can fire in Saturday's G-C or the submission; fixing would change sha 2c8e552c and force rebuilding all 8 notebooks):
>   1. Line 669: A1 (--abort-at) can cut a TB trace inside the forced phrase when cap is in [abort_at-18, abort_at]. G-C caps are ~17.7K vs abort_at 6144, and the rerun has no --abort-at. Fix for a future version: `if 0 < self.a.abort_at < cap:` (or compare against p0), plus tb_trim before the abort commit.
>   2. Line 73: RESTART_S 360 is less than a cold plain-v7 start on Kaggle 4xL4 (~400 s; the TB and plain servers have different compile-cache hashes). Impact: a death in the last ~410 s before admit_until loses its in-flight keys, the same as no restart. Fix: 480.
>   - Saturday G-C readout: if 3b fails with a1_abort records that have t_p0 set and t_phrase null, it is defect 1, not a TB failure.
> - Outputs: gold_rental/v73_rehearsal_out/. Kit run_v73.sh fixed (run lengths; `local` under set -u) and MANIFEST updated.

> **10:15 UTC 10-28: PRE-RESET WORK REVIEWED, BOTH READY (wf_846626d1-1c4).**
> - **Full run_all_v8 (Py 3.12): 27/30 pass.** The 3 failures: (f) and (h) are the known stale v8/v8a/v71 notebooks; (l) was a T1 watchdog timing flake, now fixed in the test only (production WD_TICK unchanged).
> - **Fixes:**
>   - X1-T-K push/ had gone stale and was rebuilt. New hashes: x1tk.py f85afa2d, MANIFEST 1cd3bdc9, X1TK_PREREG.md 51b37ae4, x1tk_readout.py 7cd777cb; runner 974793af and metadata 2b2040db unchanged.
>   - Any edit to X1TK_PREREG.md or x1tk_readout.py needs `python work_2026-10-27/x1t_kaggle/build_kernel.py` re-run, or saturday_go refuses the push.
>   - saturday_go handles a failed or partial download (DOWNLOAD_FAILED / PARTIAL, re-pulled), a push line without a version number, LATE for NO_SESSION, and NO_SESSION for arc-rows8-bench (a never-run kernel takes no slot).
> - **Speed rule pre-registered** (X1TK_PREREG dated section, runbook 4.3, decide): a T build replaces its twin only if X1TK GO, its own G-C PASS, and rho x Q >= 1.10. Q = commit tok/s ratio vs the twin (falls back to MTP acceptance). Tool: v8_tests/t_speed_check.py (selftest on v7's real commit PASS).
> - Real read-only preflight 09:28 UTC: PASS, all ten push dirs ready.
> - **Wave-1 order KEPT** as v73, v74, rows8, x1t; the reviewer noted GOLD2 5.4's rows8 + v74 first. The submission limit resets at 00:00 UTC each day, so S2 and S3 go Sun/Mon 00:00 UTC either way; S1 landing an hour earlier on Saturday changes nothing, and v73 running from the start is insurance.
> - **Session crons** (die with the session):
>   - 5e4c2143: one-shot Sat 10-31 05:37 IST (00:07 UTC), preflight + go.
>   - a3e02ee2: go every 30 min on Sat 10-31 IST.
>   - a984fec7: hourly on 11-01 and 11-02 IST.
>   - If the session has restarted, run `python work_2026-10-27/saturday_go.py go` by hand at the reset.

> **09:15 UTC 10-28: NETWORK OUTAGE ~06:40-09:00 UTC killed every agent.**
> - **Rehearsal attempt 1 lost $2.02 with no data.**
>   - Box 58059129 (PRO 6000 WS, KR, $1.48/h) was created at 06:32 and the guard was armed. The agent died before launching the job.
>   - The on-box self-destroy guard WORKED: the box was destroyed at creation + 80 min.
>   - Credit is now $3.97, 0 instances.
>   - The guard reads CONTAINER_ID / CONTAINER_API_KEY from /proc/1/environ (they are not in the ssh shell env).
> - **Rehearsal attempt 2 RUNNING** (task wdxw67rvc), cap $2.3, no money for a third try. Mandatory lessons: launch guard + job in ONE ssh command, and pull partial results every ~5 min.
> - **Reviews of the pre-reset work: attempt 3 RUNNING** (task w9igdl4py).
>   - Attempt 2 started the speed rule: v8_tests/t_speed_check.py, ev_t()/t_speed() in saturday_go.py, and an info line in x1tk_readout.py.
>   - Still owed: the dated prereg/runbook sections, tests, and the full suite.
> - A laptop-side "destroy any instance older than 95 min" watcher was DENIED by the permission classifier (it could hit other workloads). Do not work around it; rely on the on-box guard.

> **~07:00 UTC 10-28: Eesh did `vastai tfa login`; Vast works again. Credit $5.99, 0 instances.**
> - The v7.3 real-engine rehearsal was resumed (wf_d9130a9d-353, task wujkupj9z): PRO 6000, cap 80 min / ~$2, on-box self-destroy timer, results to gold_rental/v73_rehearsal_out/.
> - X1-T stays on KAGGLE at the reset (x1t_kaggle/). The credit cannot cover both the rehearsal and a same-box Vast A/B (~$3.8 + margin).
> - If a rehearsal box is ever left over: `vastai show instances --raw`, then `echo y | vastai destroy instance <id>`.

> **06:40 UTC 10-28: wf_846626d1-1c4 BUILD PHASE DONE (the session died during the reviews; resumed as run w5ufnuy42, reviews re-running with retry notes).**
> - **X1-T-K READY to push:** work_2026-10-27/x1t_kaggle/ (X1TK_PREREG.md, push/ dir, id eeshsaxena/arc-x1t-temp).
>   - Same-box A/B on v7's own server: 48 G2c keys at T 1.0 and at T 0.6, interleaved, 18 in flight (24 thrashes the KV cache).
>   - Time: ~5.7 h wall = ~11.4-11.9 quota h; time box 6.9 h.
>   - GO = H_T >= 14 AND H_T >= H_C - 1 AND rho >= 1.25 AND lb80 >= 1.00. Power is only 0.45 against a true +25%.
>   - Saturday: `build_kernel.py --check` (must say CHECK OK), push, pull, then `x1tk_readout.py <out>`.
> - **QWEN_TEMP READY:** a build-time patch of the embedded qwen_phase. qwen_phase.py on disk is still 2c8e552c, and the existing 4 builds are byte-identical (93 checks).
>   - T 1.0 twins, embedded qwen_phase 925d9909:
>
>     | Build | Notebook sha | Slug |
>     |---|---|---|
>     | v73t_build | cfc5dd60 | arc-agi2-hybrid-v73t |
>     | v74t_build | a53c2ca7 | -v74t |
>     | v73notb_t_build | 8e4e4f9a | -v73notbt |
>     | v74notb_t_build | 9679baa5 | -v74notbt |
>
>   - test_qwen_temp.py 25/25.
> - **saturday_go.py READY:** `python work_2026-10-27/saturday_go.py go` re-entrant; state in saturday_state.json; never submits; prints the submit_poller command.
>   - Assumes 2 concurrent GPU sessions (forum 743927 + the 10-27 pairs).
>   - Refuses pushes before Fri 23:00 UTC.
>   - Wave 1 = v7.3 + v7.4 commits, rows8 bench, X1-T-K = ~20.7 of 30 quota h.
>   - Runbook: SATURDAY_RUNBOOK2.md. Two new rules need Eesh's OK: an S1 cutoff 9 h after the first push, and the S1 hold for a T twin printed as a note only.
>   - 59/59 tests.
> - **Fresh-lever hunt: NOTHING beats the plan.**
>   - Parse/extraction: no lost grids.
>   - A3/attempt slots: correct as built.
>   - Routing R1X: ~0.
>   - Compact grids: ungateable.
>   - Qwen-as-verifier: ~0 or negative (the oracle ceiling is ~1.8 pts at a cost of ~36% of Qwen tokens).
> - **T 1.0 lowers MTP acceptance** (2.540 at T 0.6 predicted to drop to 2.26-2.42, i.e. 4-11% fewer tok/s).
>   - New pre-registered rule being added by the review: a T build ships only if X1TK GO, its own G-C passes, and speed-adjusted rho (rho x commit tok/s ratio vs its twin) >= 1.10.
> - Draw spread of v7-like configs: 34.44 / 34.72 / 34.86 (sd 0.21).
> - arc-rows8-bench already exists remotely with NO session (the 10-27 quota-refused push created it). saturday_go is being fixed for that.

> **05:00 UTC 10-28: RESET = ~Sat 10-31 00:00 UTC (Eesh at 04:48 UTC: "gpu quota will return 67hrs"). Keep improving until then.**
> - Loop analysis of the 48 G2c traces (T 0.6): only 1 of 31 capped traces ends in a repetition loop (269e22fb_0). Natural finishes are 12/16 correct, capped/forced 3/32. A loop-abort lever is DEAD.
> - Workflow wf_846626d1-1c4 RUNNING (CPU only):
>   - X1-T moves to Kaggle (x1t_kaggle/, kernel eeshsaxena/arc-x1t-temp; same-box T 1.0 vs T 0.6 on the 48 G2c keys), using the ~20 spare quota h after the reset. Vast stays optional (2FA).
>   - QWEN_TEMP as a BUILD-TIME patch in build_hybrid.py; qwen_phase.py on disk keeps sha 2c8e552c. Four T 1.0 twins: v73t/v74t/v73notb_t/v74notb_t_build.
>   - saturday_go.py (preflight / push waves / status / pull + auto-readout / decide; never submits) + SATURDAY_RUNBOOK2.md.
>   - A fresh-eyes lever hunt (fresh_levers/), then 2 reviews + a skeptic.

> **00:20 UTC 10-28: VAST BLOCKED ON 2FA.** Every vastai call returns 401, "requires you to have logged in using Two Factor Authentication". Eesh must run `vastai tfa login` himself; never handle his codes.
> - No instance exists. The rehearsal workflow wf_d9130a9d-353 was stopped before renting; its prepare step is cached. After the login, resume it with `Workflow({scriptPath: <its script>, resumeFromRunId: "wf_d9130a9d-353"})`.
> - Saturday prep (wf_e123c26c-952) is DONE and all three reviews READY:
>   - work_2026-10-27/SATURDAY_BUILDS.md + make_saturday_builds.py (`--check-only` before a push).
>   - Builds: v73_build 1b27e0a2, v74_build 50db52a2, v73notb_build b84bb254, v74notb_build 45768f38. Own slugs eeshsaxena/arc-agi2-hybrid-v73/-v74/-v73notb/-v74notb.
>   - Embedded qwen_phase 2c8e552c, holder 3e93158a. v73_build is byte-identical to what the rehearsal kit tests.
>   - submit_poller.sh now takes SLUG and DRAW. It used to be hard-coded to v4b, which would have submitted an OLD hybrid.
>   - v8_tests/rows8_commit_check.py covers the ROWS8 part of G-C.
>   - INPUTS_CHECK.md + inputs_check.py: all 6 inputs are public and at v7's versions. Kernel sources are NOT version-pinned, so re-run inputs_check.py before every push.
> - v8_commit_readout.py: NVARC 1a now PASSes at >= 3.0 (a luckier draw no longer FAILs G-C). Readout tests pass; v7's commit still PASSes.
> - X1-T kit READY (gold_rental/kit_x1t/, X1T_PREREG.md, self-destroy guard, power sim). At n=48, power is about 0.45 against a true +25%.
>   - Design A (T 1.0 only vs the 15/48 baseline): ~$2.40, needs >= $3.2 credit.
>   - Design AB (+ same-box T 0.6 control): ~$3.77, needs >= $4.9. AB is preferred; with A, a false GO rises to 0.30 if the host differs.
>   - Run X1-T after the rehearsal. On GO it needs a QWEN_TEMP build flag plus a rebuild of all 4.

> **v7.3 REAL-ENGINE REHEARSAL KIT READY (04-05 UTC 10-28, laptop CPU prep; NO rental launched yet):** before the Saturday
> G-C commit test, the integrated v7.3 code (inline-commit path + engine-death watchdog) gets one real-engine rehearsal on
> a single rented GPU (TP1), because the inline-commit path depends on STREAMED per-chunk token_ids from vLLM 0.27.1
> /v1/completions, which G-TB1 (non-streaming) never exercised.
> - Kit: `work_2026-10-27/gold_rental/kit_v73/` (MANIFEST.sha256 over 17 files; `make_kit_v73.py` stages + builds the
>   commit-extra strings and verifies the v7.3 notebook's qwen_phase cell == the kit's). qwen_phase.py sha256
>   `2c8e552c3c8febd6511feeab56196a437d0b2fdc308e407ef8a59c3e7ac1ead5`; patched holder `3e93158af60ff646...`.
> - `start_v73.sh` chains: (1) a BOX-SIDE self-destroy guard `self_guard.py` using the instance-scoped CONTAINER_ID /
>   CONTAINER_API_KEY Vast injects (harmless GET first, then DELETE at creation+80 min or when `JOB_DONE` appears; the
>   account key / Kaggle token / SSH keys are NEVER on the box, key never printed) -> (2) `kit/setup.sh` (vLLM 0.27.1 venv
>   + Qwen3.8-27B-FP8) -> (3) `run_v73.sh`: R1 v73 (~18 min), R2 fault (kills EngineCore ~after the first forced record to
>   exercise the watchdog), R3 v7 reference (~12 min). If CONTAINER_* are absent, fall back to the laptop guard
>   (tb_instance_id + tb_deadline + vast_guard_tb.sh). Box-time target: setup ~10 + runs ~55 = ~65 min (cap ~75 min / ~$2).
> - TB is the only server change beyond TP1: `rehearse_qp.py` swaps --tensor-parallel-size 4->1 in qwen_phase's own argv;
>   every other v7.3 flag is the notebook's.
> - `v8_commit_readout.py` now AUTO-checks TB for an --inline-commit G-C run (TB0-TB7: ON at start, PROBE_TB OK, final
>   forced==exact/fallbacks 0/guard on, no mid-run TB-off, every forced record tb_exact, streamed token_ids present, no
>   ENGINE_DEATH, server --reasoning-config = TB_PHRASE). Saturday: add `--inline-commit --expect-route-order r1` to the
>   G-C call. `rehearsal_readout.py` applies the same TB checks to the three runs + R2 death/restart/requeue + R1-vs-R3
>   tokens/s and forced-commit wall time.
> - ALL tests green (CPU): `v8_tests/test_v73_readout_off.py` (+ new TB cases), `test_v73_rehearsal.py` (kit staging, a CPU
>   dry run of all three runs vs the mock vLLM TB server, self_guard). Added as items (m) in run_all_v8.py.

> **GOLD-SWING RESULT (23:30 UTC 10-27; wf_d8a56aa5-043, plan in work_2026-10-27/gold2/GOLD2_PLAN.md incl. critic section 5): NO GOLD PATH by 11-01 (P < 0.5%), and no model or engine swap reaches the top-100 line.**
> - Flash-Next as a drop-in is worth about -0.5 (-2..+1.5). Merlin + 27B runs at 0.93-1.15x. The 55-75 band is a 12 h multi-attempt agent harness on either model; our ports of that failed their gates.
> - X1 (a Flash-Next G2c test) is DROPPED, per the critic.
> - **Adopted from the critic:**
>   - (5.1) S1 = v7.4 (v7.3 + ROWS8) if G-R AND v7.4's own G-C pass; else v7.3.
>   - (5.2.1) A NEW untested lever: temperature. v7 hard-codes T 0.6, but both Qwen3.8 cards and generation_config say T 1.0 for thinking. X1-T reruns the 48 G2c outputs at T 1.0 on a rental after the rehearsal box is gone (~$2-2.6). GO if H >= 14/48 AND rho >= 1.25 AND lb80 >= 1.00. On GO it becomes a one-field change.
>   - (5.2.4) Prebuild 4 notebooks (v7.3, v7.4 and both noTB variants) for a TB-off G-C branch.
>   - (5.2.8) Check that the third-party inputs are still public.
>   - (5.2.3) Liveness: ask Eesh for conditional OKs for S1/S2/S3 and the exact reset countdown. Set provisional final picks early; Kaggle may auto-pick by public score.
>   - (5.2.7) The top-100 line rises 0.13-0.39/day, to an expected ~37-38.6 by 11-02.
> - **Prep workflow wf_e123c26c-952 RUNNING** (CPU): SATURDAY_BUILDS.md + v73/v74/v73notb/v74notb_build dirs with own kernel slugs, kit_x1t/ + X1T_PREREG.md, INPUTS_CHECK.md.
>
> **22:15 UTC 10-27:**
> - **57675966 (v7 draw 2) = 34.86** (draw 1 was 34.72): new best, rank ~#113. Top-100 line 36.25; gold 69.44.
> - **TB integration DONE, both reviews READY** (wf_4fa411f0-f20):
>   - qwen_phase.py `--inline-commit --tb-patch <holder>`: sha-checked holder install, PROBE_TB, token-id classification, per-request fallback, 3-record guard, and an inline-mode-only engine-death watchdog (one plain restart + requeue).
>   - build_hybrid.py `INLINE_COMMIT=1` (holder embedded as a cell). Test: v8_tests/test_v73_inline.py.
>   - The failure reviewer fixed a real early-phrase misclassification bug. Suite 22/24; the 2 failures are stale notebooks (v8/v8a/v71 builds).
>   - Main open risk: streamed per-chunk token_ids on real vLLM 0.27.1 (G-TB1 was non-streaming). If missing, PROBE_TB FAILs and TB is silently off.
> - **v7.3 real-engine REHEARSAL running** (wf_d9130a9d-353): a guarded Vast PRO 6000 with an on-box self-destroy timer via CONTAINER_API_KEY. Runs: R1 v7.3, R2 engine kill (watchdog), R3 v7 reference. Output to gold_rental/v73_rehearsal_out/. It also automates the G-C TB check in v8_commit_readout.py.
>
> **GOLD-SWING RESEARCH RUNNING (wf_d8a56aa5-043, launched ~19:45 UTC 10-27, at Eesh's request "try more research for gold till saturday"):**
> - Six miners: model-facts, assets, engine, lb-evidence, integration, wildcard. Then 2 skeptics, a planner and a critic.
> - Output: work_2026-10-27/gold2/GOLD2_PLAN.md (notes under gold2/<label>/).
> - Focus: (a) Qwen3.8-Flash-Next on 4x L4 via the PUBLIC EXL3 3.05 bpw weights + exllamav3/tabbyAPI runtime (kibuna, #20 at 67.22), or via Merlin W4A16; (b) the #10 path, 27B FP8 on the Merlin vLLM fork with DFlash2/DSpark drafters, i.e. a much faster 27B engine. Both may overturn the 10-27 "Flash-Next NO-GO" verdict, which assumed vLLM >= 0.30 and ~124 GB weights.
> - The v7.3 path (Saturday runbook below) continues regardless.
>
> **ALL RENTALS DESTROYED (19:20 UTC 10-27):** 57996533 and the old 57859829 are gone, and the ARC-vast-guard scheduled task is deleted. No instance is billing. A fresh PRO 6000 box sets up in about 2 min with kit/setup.sh (light `pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime` image; avoid the devel image, whose pull took over 1 h).
>
> **SATURDAY 10-31 RESET RUNBOOK (quota resets Sat; Eesh confirmed):**
> 1. Right at the reset, push two kernels in parallel:
>    - (a) the rows8 Kaggle bench: `cd work_2026-10-27/forge/nvarc-stage/kaggle_bench && kaggle kernels push -p .` (about 2.1-2.8 quota h);
>    - (b) the v7.3 commit test = v7 + ROUTE_ORDER=r1 + INLINE_COMMIT=1 (NO ROWS8 yet). Build with `cd work_2026-10-07/hybrid && T_SWITCH_MIN=420 MAX_BATCHED=0 ROUTE_ORDER=r1 INLINE_COMMIT=1 python build_hybrid.py`, copy to work_2026-10-27/v73_build/ and to hybrid_nb_b/, then `kaggle kernels push -p hybrid_nb_b`.
> 2. Judge (b) with `python work_2026-10-27/v8_tests/v8_commit_readout.py <out> --mode off --expect-route-order r1`, plus the TB check (phrase at the budget in every forced record; "a Traceback alone WARNs", see the G-TB1 gotcha).
> 3. If G-C passes, ask Eesh, then submit S1 = v7.3.
> 4. If rows8 passes G-R (rows8_readout.py), build v7.4 = v7.3 + ROWS8=1, commit-test it, then S2 on Eesh's OK. Otherwise S2 = a second draw of v7.3 (max-of-2 picks).
> 5. Final picks 11-02: 2 healthy draws of the best config (FORGE_PLAN section 5).
>
> **G-TB1 RESULT (19:04 UTC 10-27) = PASS on runtime errors (the raw scorer said FAIL on false positives). Box 57996533 DESTROYED; credit $6.16.**
> - Results: work_2026-10-27/gold_rental/tb1_out/ (raw) and tb1_out_rescored/ (tb1_verdict_rescored.txt).
> - Arms (48 G2c prompts, budget 4,096 + answer 2,048, C24, MTP k=2, async ON, 1x RTX PRO 6000):
>   - A (v7 two-stage): 433 s, gen 609 tok/s, parsed 25.
>   - **B (TB phrase): phrase exactly at the budget 48/48**, 314 s (-27%), gen 837 tok/s, parsed 28, pure-decode B/A = 1.033.
>   - **D (B with a 180-block KV pool): 48/48 exact through 13 preemptions**, parsed 28.
>   - C ('</think>' only): 48/48 exact, but parsed only 22. Keep the 20-token phrase.
> - Raw verdict FAIL came only from gate 3, "engine error lines 1" in every arm, including stock arm A:
>   - a WARNING-level `[import_utils.py:408] Traceback` from vLLM's optional deep_gemm import probe at startup;
>   - plus, in D, a logging "reentrant call" traceback after the bench force-killed the engine at shutdown, after all outputs were done.
> - Rescore counts ERROR / EngineDeadError and non-WARNING tracebacks before the first `[shutdown]` line: 0 in every arm, giving PASS.
> - holder: stock at start, patched install OK, restored OK. MTP acceptance A 2.62 / B 2.58.
> - Remaining TB gates: none required before G-C (the forge critic made G-TB2 optional). TB ships in v7.3 if the integration review is READY and the Kaggle commit test (G-C) passes after the Saturday reset.

> **18:20 UTC 10-27 status (after a session restart at ~16:2x that killed every guard loop and workflow):**
> - **Eesh confirmed: the quota resets SATURDAY 10-31, so there is no submission before then. ARC has PRIORITY over NTL for the shared Vast credit** (memory feedback-arc-vast-priority).
> - Lost: box 57977124 ran idle for about 2 h unwatched (about $3); then it was destroyed. Credit about $7.9.
> - **G-TB1 RUNNING** on box 57996533 (RTX PRO 6000 WS, NL, $1.53/h; ssh -p 41768 root@<vast-host>).
>   - `/workspace/kit_tb/start_tb1.sh` chains setup.sh into run_tb1.sh. Logs: /workspace/logs/{start_tb1,setup,run_tb1}.log; results in /workspace/bench_tb1/ (tb1_verdict.txt).
>   - The guard is the vast_guard_tb.sh session loop (tb_instance_id = 57996533, deadline 20:43 UTC).
>   - After it finishes: copy /workspace/bench_tb1 to work_2026-10-27/gold_rental/tb1_out/, then destroy the box (`echo y | vastai destroy instance 57996533`).
> - TB integration workflow resumed (wf_4fa411f0-f20, the implement step retried with notes in scratchpad/retry/tb_int.md).
> - The old box 57859829 is still stopped (storage billed; its host GPU is busy). Destroy it once G-TB1 has passed, unless it is needed.

> **KAGGLE GPU QUOTA EXHAUSTED (14:27 UTC 10-27): "Maximum weekly GPU quota of 30.00 hours reached".**
> - No new kernel version (= no commit test, no new submission) is possible until the weekly reset. The reset time is UNCONFIRMED: memory says Saturday 10-31 00:00 UTC, one web source says Sunday. Eesh was asked to read it in the Kaggle UI.
> - Existing scored versions could be resubmitted, but Eesh said "dont resubmit try to improve".
> - New plan: validate v7.3's parts OFF Kaggle before the reset (rentals), then the v7.3 commit test (G-C) right at the reset, then submit with Eesh's OK. The forge's "no new component after 10-31 00:00" freeze cannot hold now; G-C runs at the reset.
> - rows8 Kaggle bench (`forge/nvarc-stage/kaggle_bench/`, reviewed READY) is NOT pushed. Retry after the reset with `kaggle kernels push -p .` in that dir, if the L4 rental bench below does not settle it.
> - **rows8 L4 rental bench = NO DATA (15:20 UTC); L4 instance 57975046 DESTROYED.**
>   - The bench agent died on a network error. Before that, the import check failed: unsloth_zoo pulled in an unpinned torchao 0.18.0, which needs torch >= 2.9. Diagnostics are in forge/nvarc-stage/l4_bench/box_diag_57975046/.
>   - The checker showed that a slower, single-process host biases both rows8 gates toward PASS, so a rental result is weak evidence. NOT re-run.
>   - rows8 goes to the Kaggle bench at the quota reset (kaggle_bench/, 4-GPU default intact; bench_rows8.py gained `--gpus/--only` flags whose defaults leave the 4-GPU plan unchanged). test_rows8 37/37 and test_rows8_merged 40/40 pass.
>   - Guard bug fixed: an ssh failure in the busy check used to count as idle and could stop a busy box. Both vast_guard_*.sh now treat it as unknown and prefer the direct ssh port.
> - **G-TB0 PASS, TB kit READY (wf_95845073-74a).**
>   - G-TB1 runs on a NEW rental, instance 57977124 (RTX PRO 6000 WS, Virginia, $1.63/h), because the old 57859829 host's GPU is taken ("resources unavailable").
>   - Its guard is the vast_guard_tb.sh session loop (gold_rental/tb_instance_id, 2.5 h deadline).
>   - Kit: gold_rental/kit_tb/ (copy list in MANIFEST.sha256). Run `nohup bash /workspace/kit_tb/run_tb1.sh > /workspace/logs/run_tb1.log 2>&1 &` after setup.sh.
> - **TB integration (wf_4fa411f0-f20) running:** `--inline-commit` + the engine-death watchdog in qwen_phase.py, the INLINE_COMMIT build flag, test_v73_inline.py, and a 2-lens review.
> - Another session's Vast instance 57972032 (RTX 4090, "ntl-train-v6", probably Name That LLM) shares the credit. It is not ours; leave it alone.
> - **rows8 L4 rental bench (wf_d4ce4af1-50d, from ~14:45 UTC, superseded above):**
>   - Vast 1x L4 (offer 45699407, $0.67/h, 6 h cap), with the bench adapted to 1 GPU and 8 tasks sequential. Results go to forge/nvarc-stage/l4_bench/.
>   - The guard is vast_guard_l4.sh, run every 10 min by a background loop in the main session. It reads gold_rental/l4_instance_id and l4_deadline. A persistent scheduled task for it was DENIED as persistence, so the guard dies with the session: if the session dies, check `vastai show instances` and destroy any L4 instance by hand.
> - rows8 track result: ROWS8 + ROUTE_ORDER in build_hybrid.py (default build byte-identical); v8_tests/test_rows8.py 37/37; review READY.

> **BRANCH T IN PROGRESS (11:20 UTC), per work_2026-10-27/forge/FORGE_PLAN.md (read sections 0, 3, 5):**
> - v7.3 = v7 + route r1 + ROWS8 (if gate G-R) + INLINE_COMMIT (if G-TB0/1/2) + logging; v7 margins; NO prefix caching, FP8 configs or EOR.
> - Three workflows are running:
>   - rows8 track (wf_7e7b13f0-d2d): build_hybrid ROWS8 + ROUTE_ORDER flags, v8_tests/test_rows8.py, the Kaggle bench `eeshsaxena/arc-rows8-bench` (pushed by the workflow after review), readout forge/nvarc-stage/kaggle_bench/rows8_readout.py.
>   - TB track (wf_95845073-74a): G-TB0 CPU patch test, rental kit gold_rental/kit_tb/ (G-TB1; the main session runs it), Kaggle kit forge/outside-in/kaggle_tb/ (G-TB2, not pushed), forge/outside-in/tb_integration.md.
>   - riders track (wf_618620e3-0fd): qwen_phase `--route-order v7|r1` + TTFT/cached-token/uptime logging, v8_tests/test_route_order.py.
> - Lever specs and verdicts: forge/levers/*.json. Forge survivors: rows8 (+0.45 central) and TB (+0.5 if it works). Everything else is refuted (FORGE_PLAN section 2, "Dead").
> - Submission rule unchanged: S1 only after 20:00 UTC, only with Eesh's OK, and only after 57675966 lands.
> - **Riders track DONE, READY (13:05 UTC):**
>   - qwen_phase.py has `--route-order v7|r1` (v7 is byte-identical; a 400-case fuzz vs the v7 snapshot passes), a TTFT/uptime timing file `<records>_timing.jsonl`, and a guarded garbage note.
>   - The v7.3 commit readout is `python work_2026-10-27/v8_tests/v8_commit_readout.py <dir> --mode off --expect-route-order r1`. Its harness-off G-C mode PASSes v7's own commit. NVARC pass-A 2.5 = WARN (the v4-v6 commits read 2.5).
>   - run_all_v8: 21/23; the 2 failures are stale notebooks that clear on the v7.3 rebuild.
>   - Under r1 the commit's 24-output smoke queue differs from v7's, so its commit eval is not comparable to v7's.
> - **Forge critic (wf_f31e13c3-f30 done, 11:45 UTC), acted on:**
>   - (1) A mid-run engine death has no recovery. TB integration MUST add a watchdog (proc.poll + /health) that restarts with INLINE_COMMIT off and requeues self.inflight, plus a fault-injection test.
>   - (2) EXP-T supports booking TB at about +15.9% tokens (~+0.45 pts), so G-TB2 (Kaggle, 2.6 quota h) is OPTIONAL. Keep G-TB1 (rental) and G-C for correctness.
>   - (3) Merged-LoRA NVARC decode was added as an extra arm to the rows8 bench (the rows8 workflow's script was edited with a new `rows8:merged-arm` stage; it resumes from the cached implement step).
>   - (4)+(5b) RESOLVED (wf_a3685d0c-431, 12:40 UTC; analyst + 2 skeptics each, neither refuted): NO CHANGE.
>     - Keep budget 61,440 under TB: 69,632 = -0.05..-0.18 pts, max-fit worse, 65,536 ~0. The rental continuation measurement is not worth buying (VOI <= 0.03 pts).
>     - Keep C=24 with every request admitted at once: C=22 -1.8% tokens, C=20 -5.1%, uniform stagger negative, best 2-step stagger ~0.
>     - el2's +5% numbers came from a wrong admission rule. vLLM 0.27.1 admits a request only when its whole sequence fits (scheduler_reserve_full_isl), and the EXP-T log confirms it.
>     - New calibrated engine forge/tbx/qb-admission/qb_engine.py replays EXP-T at 156.2 vs 155.0 min. It prices **TB at +15.5% tokens = +0.43 pts (0.31-0.59)** vs v7. Outputs in forge/tbx/.
>   - Gate fix to apply in tb1_score.py: exclude the 6 log rows before any prompt spike > 3,000 tok/s from the "pure-decode" rows, since hidden prefill biases arm A down.
>   - Critic text: the `critic` field of the forge result (the task output file of wgejqgr8o); scripts in forge/critic/.

> **EXP-P RESULT (10:57 UTC) = BENCH WIN, BUT v7.2 NOT SHIPPED (forge's pre-registered rule):**
> - Bench (cap 12,288 / answer 2,048, C24): OFF 266.8 / ON 327.9 / OFF_2 261.8 gen tok/s; outputs/h 74.4 / 115.1 / 67.2; stage-2 cached 0.778; 0 errors, 0 preemptions.
> - `forge/planner/expp_readout.py` measures a pure-decode step penalty from no-async + align of p = 0.049-0.061, which hits ALL decode at the real caps. The re-prefill share at real caps is only ~15-18%.
> - Central real-cap projection +4.0% tokens = ~+0.11 points. VERDICT "TB TRIGGER" (cached fraction 0.778 < 0.90) means v7.2 is NOT shipped; pursue the inline thinking-budget (TB) commit instead (no re-prefill, no async penalty; the MTP k=2 phrase-corruption fix is in forge/verify/tb_skeptic).
> - Output: exp_p_kaggle/out/ (readout in out/expp_readout_output.txt).

> **EXP-2b FINAL (05:36 UTC) = STOP:** 16/48, rho 0.96 (code 5/25 vs 3/25 rho 1.64; direct 11/23 vs 12/23 rho 0.74); 0 overflows (the compaction fix works mechanically) but no extra solves. MODE A IS CLOSED (both pre-registered runs failed). v8-A stays built, unpushed.
>
> **EXP-F v2 RESULT (09:53 UTC) = NO GAIN:** steady decode at C24, 32K pad, 16K decode, all 24 running and 0 waiting. Untuned 391.3 / tuned 391.1 / untuned again 387.7 tok/s. The tuned configs are confirmed loaded (20/20). Decode at long context is KV- and all-reduce-bound on L4. **v7.1 DROPPED**: if EXP-P passes, build v7.2 as `PREFIX_CACHE=1` WITHOUT FP8CFG. Output in exp_f_kaggle/out2/.
>
> **FORGE WORKFLOW RUNNING (launched ~09:50 UTC, run wf_f31e13c3-f30):** 6 lever-family miners (engine-layout incl. 2x TP2 vs TP4, commit-quality, routing-order, time-budget, nvarc-stage, outside-in) -> 2 adversarial skeptics per lever -> planner + completeness critic. Output plan: work_2026-10-27/forge/FORGE_PLAN.md; analyses under work_2026-10-27/forge/<lens>/.
>
> **EXP-P PUSHED (~09:45 UTC) + v7.2 PRE-BUILT (not pushed):**
> - Lever: the v7 commit log shows generation drops 515 -> 121 tok/s while prefilling at ~1,335 tok/s, so a prefilled token costs ~0.3 of a generated one on 4x L4.
> - ~2/3 of outputs force-commit by re-sending prompt + ~61K trace (~69K tokens), estimated at ~19% of Qwen engine time.
> - Prefix caching (mamba align) should reuse the trace's KV.
> - EXP-P = Kaggle kernel `eeshsaxena/arc-expp-prefixcache` (builder work_2026-10-27/exp_p_kaggle/):
>   - bench_pc.py runs v7's exact stage-1 -> FORCE_COMMIT loop at C24, cap 12,288, answer 2,048, 600 s warm-up, 1,500 s window, from Prometheus counters;
>   - arms OFF / ON / OFF on the v7.1 engine;
>   - ship v7.2 only if ON beats both OFF arms on gen tok/s AND outputs/h by >= 5%, with stage-2 cached fraction high and no errors or garbage.
> - v7.2 = qwen_phase `--prefix-cache` (v8-A's flags + plain-restart fallback).
>   - Build: `FP8CFG=../../work_2026-10-27/exp_f_kaggle/tuned PREFIX_CACHE=1 T_SWITCH_MIN=420 MAX_BATCHED=0 python build_hybrid.py`.
>   - Copy in `work_2026-10-27/v72_build/` (sha 70c7fa97). v71_build is now sha 0b0c5117 (rebuilt for the new arg).
>   - Tests test_v71_fp8 + test_v8_build ALL PASS.
>
> **v7.1 PRE-BUILT, NOT PUSHED (~09:15 UTC):** v7.1 = version 7 + the 5 L4-tuned block-FP8 GEMM configs from EXP-F.
> - Build: `cd work_2026-10-07/hybrid && T_SWITCH_MIN=420 MAX_BATCHED=0 FP8CFG=../../work_2026-10-27/exp_f_kaggle/tuned python build_hybrid.py`. Built copy in `work_2026-10-27/v71_build/` (notebook sha 6300b8c2 + the v4b kernel-metadata).
> - It adds a config cell that writes the 5 JSONs, and `--fp8-configs /kaggle/working/fp8_l4_configs` in both qwen_extra strings.
> - `qwen_phase.install_fp8_configs` copies them into the venv's vLLM before the server starts; it is fail-safe.
> - Test: `v8_tests/test_v71_fp8.py` (ALL PASS).
> - EXP-F v1's bench was INVALID: the window was mostly prefill (gen 24 tok/s, 0 finished). The configs are confirmed loaded (20 'Using configuration'). Prefill shows no gain (1443 / 1423 / 1558 tok/s).
> - **EXP-F v2** (pushed ~09:00 UTC; warmup 720 s, 16K decode) measures decode.
> - Ship v7.1 only if A3 >= +4% over both untuned arms. Then: commit-test, then ask Eesh before submitting.
>
> **EXP-T RESULT (08:25 UTC) = NO-GO:** ThinkingCap-Qwen3.8-27B-FP8 14/48 at 2.92M DET vs 27B 15/48 at 3.07M (rho 0.98, lb80 0.80; code 5/25 vs 3/25, direct 9/23 vs 12/23); mean stage-1 only 0.95x (31/48 still hit the 61K cap: the card's -37% tokens does not appear on ARC at xhigh). Server/MTP fine on 0.27.1 (KV 1.22M, acceptance ~3.0). Output in work_2026-10-27/exp_t_kaggle/out/. Keep the 27B.
>
> **MEAS-1 RESULT (07:20 UTC): no change to v7.** A1 abort rule KEEP OFF: holdout 56 traces, 23 shadow aborts with 4 false (gate <= 2), 20.3% saved, pooled net at lambda 3 = -1.51 (in-sample G2c had looked +0.72). Cap: 61,440 = 17/56 at 5.87 solves/1M vs 45,056 = 13/56 at 5.55 (32,768 = 11/56 at 6.03) -> keep 61,440. Rental 57859829 STOPPED 07:25 UTC (credit $12.96; disk kept; restart = `vastai start instance 57859829`).
>
> **EXP-F PUSHED 07:10 UTC:** Kaggle kernel `eeshsaxena/arc-expf-fp8tune` (L4-tuned Triton block-FP8 configs via vLLM's own tuner, our 5 TP4 shapes; arms A untuned / A3 tuned / A untuned again; bench_multi C24 at 32K pad). Builder work_2026-10-27/exp_f_kaggle/build_kernel.py. If A3 >= +4% over both A arms: embed the 5 JSONs from the kernel output (/kaggle/working/fp8_l4_configs) into the notebook's venv configs dir before the server starts.
>
> **MEAS-1 RUNNING on the rental (server up 05:41 UTC):** `/workspace/meas1/run_meas1.sh` -> /workspace/logs/run_meas1.log; 56 holdout traces (G2 keys w/o traces, v5 routing order) at cap 61,440 / answer 6,144, then a replay at 32,768 + 45,056. Local scorer `work_2026-10-27/meas1/meas1_score.py` (frozen A1 rule = v7's own watch at c0 32,768, M 1; gates: holdout false aborts <= 2, saved >= 15%, pooled net at lambda 3/1M > 0; dry run on the G2c traces reproduces the 10-23 in-sample numbers: 20 aborts, 1 false, 22% saved). Fetch holdout_traces.jsonl + holdout_replay.jsonl to meas1/ and run `python meas1_score.py --holdout holdout_traces.jsonl --replay holdout_replay.jsonl --g2c ../gold_rental/kit/g2c_traces.jsonl`. If ADOPT: v7 + `--abort-at 32768` in rerun mode (the flag already exists in v7's qwen_phase).
>
> **EXP-T PUSHED (2026-10-27 ~06:15 UTC):** Kaggle kernel `eeshsaxena/arc-expt-thinkingcap` v1. It is a commit run,
> no submission. It tests ThinkingCap-Qwen3.8-27B-FP8 (Kaggle Model `nischaydnk/thinkingcap-qwen38-27b-fp8/PyTorch/fp8/1`,
> same arch and size; the card claims -37% reasoning tokens) as a drop-in for our 27B.
> - Protocol: G2c, the same 48 outputs, version-7 server flags on 4x L4.
> - Pre-registration: `work_2026-10-27/exp_t_kaggle/EXPT_PREREG.md` (GO if H >= 14/48 AND rho >= 1.25).
> - Builder: `build_kernel.py`. Scorer: `exp_t_score.py` (it reproduces the baseline's 15/48 at 3,067,027 DET
>   from the baseline's own traces).
> - Fetch the output with `kaggle kernels output eeshsaxena/arc-expt-thinkingcap -p work_2026-10-27/exp_t_kaggle/out`.
> - Licence: PolyForm Small Business (not OSI). That is Eesh's call before any submission.
>
> Forum sweep 10-27 (`work_2026-10-27/forum2/FORUM_UPDATE_2026-10-27b.md`): no public path to 55+.
> - Flash-Next is NO-GO: 125B MoE, ~124 GB W4A16, needs vLLM >= 0.30 (ours is 0.27.1), est. 0.7-1.1x on 4x L4.
> - LB 10-27 04:49: gold 69.44; we are #112.
> - Model loads take 12-30 min this week.
>
> **EXP-2 FINAL (04:49 UTC) = STOP per prereg:** H_deploy 17/48 vs direct 15/48, cache-aware rho 1.11 (code bucket 5/25 vs 3/25 rho 1.66; direct bucket 12/23 vs 12/23 rho 0.95); precision 0.89; 0 garbage; prefix hit 81%; 21/43 tasks hit the 81.9K window. Scored copy on the box: /workspace/bench2/final/. EXP-2b (compaction fix, same gates) STARTED 04:49:33 UTC.
>
> **EXP-2 / EXP-2b + v8-A PRE-BUILT (2026-10-27 ~04:30 UTC):**
>
> **EXP-2 status:** Mode A was running; 24 of 43 tasks were done at 04:20 UTC.
> - Interim (biased early) readout: solves look strong. The cache-aware scorer is `gold_rental/kit/exp2_cacheaware.py`
>   (DET = gen + 0.17 x uncached prompt).
> - **Big-grid tasks die on the 81.9K window.** The transcript is ~80% preserved reasoning. After the first refusal,
>   every remaining turn and the final submit fail too.
> - The final-submit prompt also opened its user turn inside an unanswered assistant turn (malformed prompt).
>
> **The fix:** harness sha256 **c712fe8b** (`--a-compact` / solve_agent tk+ctx_limit), self-test + e2e tested:
> - drop old reasoning when prompt + 19968 > ctx;
> - a 400 ends the loop;
> - fixed and compacted final prompt.
>
> Synced to `work_2026-10-24/gold/duck_harness/port/arc_code_harness.py` (old port saved as `*_7fdade94.py.bak`;
> EXP-2 copy `gold_rental/arc_code_harness_EXP2_08d3a080.py`).
>
> **EXP-2b is pre-registered** (`gold_rental/EXP2B_PREREG.md`, same gates) and **queued on the box**:
> `/workspace/kit2/run_exp2b.sh` -> `/workspace/logs/run_exp2b.log`, results `/workspace/bench2b/` (`exp2b_verdict.txt`).
> - It waits for EXP2_DONE, restarts the server, then replays EXP-2's completions via `--resume` up to each task's
>   first divergence (no re-roll bias).
>
> **v8-A** = `qwen_phase.py --harness A`:
> - one Mode A session per code task;
> - prefix-caching server flags; if that server fails to start -> plain restart + v7 path;
> - REPL sandbox check.
>
> `build_hybrid.py HARNESS=A A_MIN_CELLS=600` builds it.
> - Built copy: `work_2026-10-27/v8a_build/` (sha f8adfe07, T_SWITCH_MIN=420 MAX_BATCHED=0).
> - New test `v8_tests/test_v8a_e2e.py` (16/16 PASS), added to run_all_v8.py.
> - **NOT pushed.** Ship only if EXP-2b passes its gates. Choose A_MIN_CELLS from EXP-2b's direct-bucket rho
>   (0 = all routed tasks).

> **v8 PRE-BUILT, NOT PUSHED (2026-10-27 ~02:30 UTC):** v8 = version 7 + Mode R harness phase behind `--harness R`
> (default off = version 7 byte for byte). Sources edited in place: `work_2026-10-07/hybrid/qwen_phase.py` (v8 section
> + flags `--harness/--code-caps/--code-budget/--code-answer-cap/--code-min-cells/--min-code-tasks`) and
> `build_hybrid.py` (env `HARNESS=R` inserts `%%writefile arc_code_harness.py` = the EXP-1 port, sha256 7fdade94...).
> Built: `hybrid_nb/` and `work_2026-10-27/v8_build/` (notebook + v4b kernel-metadata). **hybrid_nb_b/ is still
> version 7** (nothing pushable changed). Tests: `python work_2026-10-27/v8_tests/run_all_v8.py` (v8 tests a-f + every
> old suite; the stale v6 build checks were retargeted to version 7). To ship after EXP-1 says GO: copy
> v8_build/arc-agi2-hybrid-v4.ipynb into hybrid_nb_b/, push = commit test, then judge with
> `python work_2026-10-27/v8_tests/v8_commit_readout.py <commit_dir>`. Ask Eesh before any push / submission.

> **EXP-1 = KILL (10-26 22:00 UTC):** Mode R 12/48 vs direct 15/48, rho 0.52 (results work_2026-10-27/gold_rental/
> exp1_results/). **EXP-2 (Mode A REPL + prefix caching) launched 10-27 03:05 UTC** on the same box; pre-registered gates
> in work_2026-10-27/gold_rental/EXP2_PREREG.md (continue only if H_deploy >= 18/48 AND cache-aware rho >= 1.25).
> Box script /workspace/kit/run_exp2.sh -> /workspace/logs/run_exp2.log, results /workspace/bench2/. Credit ~$19.8.

> **RENTAL LIVE (2026-10-26 19:45 UTC):** Eesh topped up ($26.31) + 2FA; "24 h strict research, NO submissions, want
> gold, $25". Vast **instance 57859829** = 1x RTX PRO 6000 Blackwell 96 GB, $1.58/h, `ssh -p 29740 root@ssh4.vast.ai`.
> **Budget guard = Windows scheduled task "ARC-vast-guard"** (every 10 min; `work_2026-10-27/gold_rental/vast_guard.sh`;
> stops the box on credit < $3, after 2026-10-27 20:00 UTC, or 30 min idle; log vast_guard.log). DELETE the task when done.
> EXP-1 chain running on the box: `/workspace/kit/run_exp1.sh` -> /workspace/logs/run_exp1.log, results /workspace/bench/
> (frozen harness = Kaggle pilot snapshot sha 7fdade94; local copy work_2026-10-27/gold_rental/kit/). Kaggle pilot kernel
> eeshsaxena/arc-exp1-pilot also running. Quant research -> work_2026-10-27/quant/QUANT_PLAN.md (agent running).

> **LATEST (2026-10-26 19:05 UTC):** v7 57592836 = **34.72 BEST** (#111/3,378; top-100 36.11, silver ~33.06 at
> rank 159, gold 69.17). Eesh OK'd one submission -> **57675966 = version 7 draw 2, submitted 18:59 UTC** (pending).
> No submissions were made 10-25/10-26 before that. Eesh will rent tomorrow (credit $1.31 now; instance 54604662 gone).
> Running: forum/notebook sweep agent -> work_2026-10-27/forum/FORUM_UPDATE_2026-10-27.md; v8 pre-build agent (Mode R
> harness behind --harness R; build copy in work_2026-10-27/v8_build/; hybrid_nb_b kept = version 7). v7 snapshot:
> work_2026-10-27/v7_snapshot/.

> **NEW SESSION? START HERE (2026-10-24 14:45 UTC):** read `work_2026-10-24/gold/HANDOFF_GOLD.md` first. It is the
> self-contained gold-track handoff: rules, standing, rental + 2FA steps, EXP-1 runbook, gates, next steps, and the
> Kaggle mechanics. Best LB 34.44 (v5, #105); v7 57592836 pending. Ask Eesh before EVERY submission.

## PORT STATE (2026-10-24 ~16:00 UTC)
- Vast 2FA re-done; credit $1.31 (top-up not landed yet). Instance 54604662 NO LONGER EXISTS -> fresh box for EXP-1.
- Offline suite GREEN again (test_port 24 OK, test_exp1_verify 70 OK/1 skip, --selftest OK). The 4 failures were the
  new stop_on_infra rule (non-4xx GenError stops the chain, stop_reason "server", resumable): selftest + V03 updated
  to it, and qwen_phase_adapter.make_gen now parses "HTTP <status>" so a 4xx costs one iteration instead of the chain.
- wf_27ff8ad3's re-fix stage had been left half-done; the missing pieces are now IMPLEMENTED + tested (~16:30 UTC):
  (1) HttpGen health-wait: after a round's retries fail on 5xx/429/drop it polls /health (`--server-wait` 1800 s,
  `--health-interval` 15 s) and re-sends, up to `--wait-rounds` 3; down server -> ServerDown; (2) failed attempts of
  a retried success are charged (GenResult.wasted_*, logged on the ok record, served back by the --resume cache;
  failed streams also charge their prefill); (3) task records now carry stop_reason / incomplete / wasted_tokens, and
  exp1_score refuses (or with --allow-partial excludes) tasks whose `H.record_incomplete()` is set: task error,
  server / gen / prompt stop, deadline, or a lost iteration; (4) `--resume` skips tasks whose last non-pilot record
  is complete under the same config (`H.finished_tasks`; pilots always re-run). RUN_EXP1.md troubleshooting updated.
  Suite: test_exp1_verify 81 OK/1 skip (new V11ServerWait, V12ResumeAndIncomplete, V06 test_08), test_port 24 OK.

## GOLD TRACK (2026-10-24 ~14:00 UTC)
- Eesh: "lets try to reach gold" -> research done: `work_2026-10-24/gold/GOLD_TRACK_PLAN_2026-10-24.md` (+ critic).
  P(gold) ~1-3%; realistic: ~50% KILL (34-37), ~35% hybrid+code harness 37-43, ~5-15% 45-60. v5 stays final pick B.
- Approach: Mode R = stateless code harness (write transform(), run on train pairs, cell-diff feedback, retry,
  vote) on the UNCHANGED v5 server. Port: `gold/duck_harness/port/arc_code_harness.py`. vLLM 0.27.1 DOES support
  prefix caching for the hybrid model (opt-in flag never passed) but MTP+align has a garbage race (#53912).
- EXP-1 (rental, ~5 h, ~$6-7; critic: 1x H100 80GB halves wall time): Mode R on the 48 G2c outputs vs 15/48 baseline;
  pre-registered gates KILL / MARGINAL / HYBRID-GO (rho >= 1.25) / GOLD-ALIVE (>= 27/48 within 3.2M tokens).
- Waiting on Eesh: Vast top-up (>= $20; full track ~$20-25) + 2FA re-login. Meanwhile port pre-flight fixes
  (critic D1-D5, D7) running as workflow wf_27ff8ad3-0e4 (CPU only).
- v7 57592836 pending (submitted 10-24 11:33 UTC).

## LATEST (2026-10-24 06:00 UTC)
- **v5 (57568191, hybrid-v4b version 5) SCORED 34.44 = NEW BEST, public rank #105/3,252** (was #436 at 31.53).
  Lines now: top-100 34.86 (+0.42), silver ~32.64 (rank 159), bronze ~31.81 (rank 321).
- **version 7 SUBMITTED 57592836 at 2026-10-24 11:33 UTC on Eesh's OK** (pending; result ~02-06 UTC 10-25).
  Robust poller ready (not armed): `work_2026-10-07/hybrid/submit_poller.sh 7` (submits once when nothing pending
  and today's slot unused; run it as a Windows scheduled task so session restarts can't kill it).
- Final picks so far: v5 34.44 + hybrid v3 31.53. More v5-family draws improve the private expectation.

## CURRENT STATE (2026-10-23 ~21:15 local / ~15:45 UTC) -- ARC RESUMED
- LB: hybrid 56925036 (v4b version 3) = **31.53 BEST**, rank ~#436/3,195 (bronze line 31.94, silver 32.78,
  top-100 34.17). v3 NVARC = 28.06. Final 2026-11-02 23:59 UTC; merge deadline 10-26.
- **USER DECISION 10-23:** NO resubmissions; only push/commit-test new versions; ask before ANY submission.
- Round-1 research plan: `work_2026-10-23/ENDGAME_PLAN_2026-10-23.md` (critic pass appended when done).
  KEY BUG: v4 (version 4) forced commits overflow max-len 65536 (template +52 tok, FORCE_COMMIT 21) ->
  vLLM 400 -> silent empty answer; offline check confirms 167/167 eval2 outputs. NEVER submit version 4.
- **v5 = version 5 PUSHED ~15:45 UTC** (commit test running): stage-2 clamp + HTTP errors surfaced + templated
  length cap + max-len 81920 (true 61440 cap; 161/167 get full cap, worst room 6256 >= 6144) + T_SWITCH 420 +
  route_votes 3 + sweep margin 720 s + commit-mode `PROBE_STAGE2` check. Offline check:
  `work_2026-10-23/v5_offline_check.py` (all pass). Pass criteria in ENDGAME_PLAN section 4.
- **v5 (version 5) commit PASSED 16:26 UTC:** server 7.3 min, KV 1,231,485 tok (15.03x @81920), PROBE_STAGE2 OK
  (64,740-token stage-2 prompt accepted, 444-token answer), 24/24 parsed, 0 errors, 342 tok/s, commit eval 3 -> 4
  (caps 14.3K from the 12-min sweep margin). **SUBMITTED 57568191 at 2026-10-23 17:30 UTC on Eesh's OK** (pending; result ~08-11 UTC 10-24).
  NOTE before any auto-submit: submit_hybrid.sh's dedupe grep "v4h hybrid" matches the 10-08 sub -> rewrite as a
  poller (submit only if nothing dated today and nothing pending).
- **v6 = version 6 PUSHED (commit test only)** after workflow wf_b9df3c52-749 (implement + 209 offline tests +
  3 adversarial reviews + fixes): A1 abort-if-no-progress (flags; OFF in rerun, --abort-at 6144 in commit as a
  mechanics check), A3 3-vote merge rule, storage insurance (copy Qwen dir to /tmp/qwen with 8 parallel streams once
  NVARC is loaded; size-verified; fallback), --max-num-batched-tokens 8192 A/B, commit --sweep-margin 480.
  BLOCKER caught in review: TRAIL_JUNK regex exponential backtracking (10 s/line) -> possessive patterns.
  Judge commits with `work_2026-10-23/v6_commit_readout.py`.
  Snapshot of submitted v5 sources: `work_2026-10-23/v5_snapshot/`. Notebook sha256 3bcfe7e4633da5db.
- **v6 (version 6) commit PASSED 20:28 UTC** (readout `work_2026-10-23/v6_commit_readout.py v4b_v6_commit --baseline
  v4b_v5_commit --max-batched-expected 8192`): storage copy 28.77 GiB in 63 s (492 MB/s), weights load 2.76 s from /tmp;
  A1 mechanics 16 aborts OK, no zombies; commit eval 3 -> 3; 8192 A/B REJECTED (prefill 1795 < 2.7K; KV -2.5%).
- **version 7 = v6 with MAX_BATCHED=0** (only diff: the 8192 flag removed) PUSHED ~20:35 UTC as commit test.
  **version 7 commit PASSED 21:20 UTC** (0 fail, 1 benign warn: NVARC debug 3.0 vs 2.5; eval 4 -> 5; KV 1,231,485;
  storage copy 77 s / load 2.87 s; 15 aborts OK; probe OK) = NEXT SUBMISSION CANDIDATE `-v 7`
  (ask Eesh; only after v5 57568191 has scored, one pending at a time).
- Round-2 research workflow wf_80498e18-b4f -> `work_2026-10-23/ENDGAME_ADDENDUM_R2_2026-10-23.md`.
- Vast rental: 2FA session expired (Eesh must redo `vastai tfa login` to use it); credit unknown (~$9-11).

## (older) CURRENT STATE (2026-10-08, ~00:10 UTC)

### LATEST (00:10 UTC 10-08)
- **HYBRID SUBMITTED:** 56925036 at 2026-10-08 00:03:09 UTC = `eeshsaxena/arc-agi2-hybrid-v4b` version 3
  (scheduled task fired; backup timer saw it and skipped; task now unregistered). Result ~12-14 h later.
- v3 (56908332, 10-07 10:34) still PENDING at 00:06 UTC 10-08.
- Next slot 10-09 00:00 UTC: candidate = v4b version 4 (think cap 61440), commit-test it after the hybrid LB
  score confirms the base works. Ask Eesh before submitting v4 (his OK covered the tested hybrid).

### LATEST (20:45 UTC 10-07)
- Full research log: `work_2026-10-07/reports/QWEN_HYBRID_RESEARCH_2026-10-07.md`.
- **G2c done** (rental stopped, credit ~$11.3): 60K cap 15/48 = 31%; truncation replays on the same traces:
  24K 12.5%, 32K 19%, 40K 19%, 48K 25%, 55K 26%, 60K 31%; solves per 1M tokens flat (4.8-5.7); longer contexts
  cost ~10% throughput. Data: `work_2026-10-07/qwen38/g2c_results/`, analysis `qwen38/g2c_analyze.py`.
- **Prepared, NOT committed:** `hybrid/qwen_phase.py` default `--think-cap 61440` (max-model-len stays 65536).
  The local hybrid_nb* dirs still hold v3 (45K). Next step after the first hybrid LB score: rebuild + commit
  as v4b version 4, test, then submit in a following slot.

### LATEST (19:00 UTC 10-07)
- **Submission switched to hybrid-v4b VERSION 3** (`hybrid/submit_version.txt` = 3): same as v2 plus the new
  Qwen routing order (NVARC low-vote candidates first, fewest votes first, then no-candidate outputs; shortest
  prompt first within each tier). Its commit PASSED (no errors, 24/24 parsed, 324 tok/s, commit eval 3 -> 5).
  Why: G2 per-tier rates: no candidate 18% (7/39) vs low-vote candidate 32% (19/59; 1 vote 47%), holding in
  both prompt-size halves; eval2 sim at 60 Qwen slots 11.7 -> 20.4 expected solves (~+2 LB pts on hidden).
- G2 final 26/98 = 26.5%. Natural finishes 64% correct (mean 33K tok); forced commits at 45K 12% (9/72)
  but 79% of tokens. MTP k=3 = no gain over k=2 (543/514/396 vs 553/491/399 tok/s by phase); keep k=2.
- T_switch model (eval2, Kaggle rate 0.5 outputs/min): flat 47.6-49.6/172 for 300-420 min; 330 kept.
- **Running:** G2c on the rental (`qwen_box/g2c.py`, `run_g2c.sh`): 48 NVARC-failed outputs at a 60K cap
  with saved traces, then truncation replays at 24/32/40/48/54K -> solves-per-token curve to set the cap.
  Watcher `watch_g2c.sh` (new scratchpad) stops the box at G2C_ALL_DONE / 4 h / credit < $9.

### LATEST (15:20 UTC 10-07): HYBRID PASSED, SUBMISSION QUEUED FOR 10-08 00:03 UTC
- `eeshsaxena/arc-agi2-hybrid-v4b` **v2** commit PASSED: py3.12 venv OK, vLLM server up in 9.1 min (cold),
  qwen_phase 24/24 parsed+merged, Kaggle 341 tok/s (15.6 tok/s/seq), commit eval **NVARC 3 -> hybrid 5**.
- Submission (authorized by Eesh) is queued TWICE, duplicate-safe via `work_2026-10-07/hybrid/submit_hybrid.sh`
  (skips before 10-08 UTC and if a "v4h hybrid" submission exists; log `hybrid/submit_hybrid.log`):
  1. Windows scheduled task `ARC-hybrid-submit-2026-10-08` at 05:33 IST = 00:03 UTC (StartWhenAvailable,
     WakeToRun); verified it runs (LastTaskResult 0). Delete it after 10-08:
     `Unregister-ScheduledTask -TaskName ARC-hybrid-submit-2026-10-08 -Confirm:$false`.
  2. In-session background timer at 00:06 UTC (dies if the Claude session restarts).
- Result expected ~12 h after submit (~12:00-13:00 UTC 10-08). v3 (56908332) result due ~22:30 UTC 10-07.
- Rental 54604662 STOPPED (credit ~$14.36); not needed for the hybrid any more.

### LATEST (10:40 UTC 10-07)
- **v3 SUBMITTED** 10:34 UTC: submission 56908332 (kernel eeshsaxena/arc-agi2-nvarc-v3 v1), PENDING.
  Commit log was clean: debug 2.5/4 (= v2), pass B ran on 3 targets and exited, 7 flushes, no
  errors. Result expected ~22:30 UTC. Next slot: 10-08 00:00 UTC.
- **G1 PASSED (rental, vLLM 0.27.1, Qwen3.8-27B-FP8, TP4, FP8 KV, TRITON_ATTN):**
  | config | short ctx | ~32K ctx |
  |---|---|---|
  | MTP k=2, C=24 | 613.6 tok/s (accept .77) | **400.1** (accept .80, KV .83) |
  | no spec, C=24 | 419.1 | 270.2 |
  | MTP k=2, C=32 | | 342.7 (KV .93 -> preemption, WORSE) |
  MTP = 1.48x at long context. Best = MTP2, C=24. Sustained in G2: 389 tok/s over 59 min.
- **G2 running** (started 09:17 UTC, 134 NVARC-failed eval2 outputs; 5 keys dropped because the
  NVARC dumps came from an older eval2 copy): at 28 done, **9 correct (p = 0.32)**; forced
  commits at the 45K cap solve 5/21, natural finishes 3/6. Admission ends ~11:47, done ~12:30.
- **Offline wheelhouse READY** (zero cost): private kernel `eeshsaxena/qwen38-vllm0271-wheels-cp311`
  v3 (CPU + internet, NVARC's pinned image, py3.11): 201 wheels, 3.88 GB, `manifest.json` with
  sha256. Offline venv install took 179 s and imports vllm 0.27.1 / torch 2.13.0+cu130 / CUDA 13.0 /
  transformers 5.19.0 (= the rental stack). Attach it as a kernel source; install with
  `pip install --no-index --find-links <dir>` into a virtualenv under /tmp. The "sitecustomize: No
  module named 'log'" line is a harmless Kaggle quirk. Source: `work_2026-10-07/wheelhouse/`.
- **Routing (desk, V100 dumps, `work_2026-10-07/qwen38/route_feats_eval2.json`):** NVARC top-grid
  votes predict failure. Routing top_votes < 4 sends 133/172 eval2 outputs to Qwen and covers 124/139
  failed/blank, putting only 9 solved at risk (3 a2-only). Since Qwen fills attempt_2 and NVARC
  keeps attempt_1, the loss is at most those 3.
- **Forced commit is the key trick:** at 30 G2 outputs, 9 correct WITH forced commit, 4 without
  (13%, matching the forum's 8-14 for naive pure-Qwen). Natural finishes under a 32K cap: 1/30, so
  keep the cap ~45K.
- **Rough hybrid model:** T_switch 300-360 min (NVARC cheap-first), Qwen ~5.5 h at 0.54 outputs/min
  -> projected ~40-43% public (vs 30.14). Unverified: Kaggle L4 tok/s, hidden-set p.
- **HYBRID v4h BUILT + PUSHED (11:20 UTC):** private kernel `eeshsaxena/arc-agi2-hybrid-v4` v1 = the v3
  notebook (passed on Kaggle) + 5 changes, built by `work_2026-10-07/hybrid/build_hybrid.py`
  (env T_SWITCH_MIN, default 330):
  - cell 1: background offline install of the vLLM venv to /tmp/qenv (marker /tmp/qenv_ok);
  - cells 6-7: NVARC pass A until nvarc_end_time; pass B off (HYBRID_NO_PASSB=1);
  - cell 9: %%writefile `hybrid/qwen_phase.py`; cell 10: rerun -> Qwen until 12 h - 20 min;
    commit -> 40-min smoke on 24 outputs that prints Kaggle tok/s and "commit eval: NVARC only X -> hybrid Y".
  - Sources: + kernel `eeshsaxena/qwen38-vllm0271-wheels-cp311`, + model
    `mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1` (80/80 files match our tested copy).
  - Its commit run = the G3b Kaggle check (tok/s, offline install, driver). If it passes, submit it in
    the 10-08 slot (needs Eesh's OK? v3 authorization covered v3 only: ASK before submitting v4h).
- **Kaggle gotchas found 10-07 (hybrid):**
  - v1 commit ran but skipped Qwen: installing `virtualenv` into the system python made pip try to
    upgrade filelock inside the READ-ONLY unsloth utility dir (`/kaggle/usr/lib/notebooks/sorokin/...`,
    Errno 30). FIX (in build_hybrid.py): `pip install --target /tmp/vtool --ignore-installed virtualenv`,
    `PYTHONPATH=/tmp/vtool python -m virtualenv /tmp/qenv`, everything under `env -u PYTHONPATH`.
  - After that, `eeshsaxena/arc-agi2-hybrid-v4` failed to START on every push (RUNNING -> ERROR in
    30 s, empty log, no failureMessage). Not quota (a bare L4x4 script started fine). Bisect with
    `eeshsaxena/l4-start-test` was inconsistent on source order; the identical notebook under a NEW slug
    `eeshsaxena/arc-agi2-hybrid-v4b` started fine -> that kernel slug was stuck. If a kernel keeps
    dying at start with an empty log, push it under a fresh slug.
  - Sources now ordered wheelhouse-first / Qwen-mirror-first (harmless either way).
  - CPU sessions cannot attach the unsloth utility kernel (start fails), so CPU dry-runs of the hybrid
    environment are impossible; use a short GPU commit.
- **G2 FINAL (12:25 UTC):** ~26/98 = 27% of NVARC-failed eval2 outputs solved by Qwen (admission window
  ended at 98 of 134). Gate (>= 16%) PASSED. Raw: box `/workspace/bench/g2.jsonl` (instance stopped).
- **ROOT CAUSE of the Kaggle vLLM failure (13:00 UTC):** `TypeError: type 'array.array' is not subscriptable`
  -> vLLM 0.27.1 needs Python >= 3.12 at runtime; the NVARC image is 3.11 (rental was 3.12). Kaggle env is
  otherwise fine: driver 580.178.04 / CUDA 13.0, torch cu130 sees 4 L4s, /dev/shm 86 GB, 46 CPUs, 188 GB RAM.
  FIX: new bundle kernel `eeshsaxena/qwen38-vllm0271-py312` (`work_2026-10-07/wheelhouse312/`):
  `python312.tar.gz` (uv's python-build-standalone 3.12.15) + `wheels312/` (cp312); offline venv install
  166 s, imports OK. build_hybrid.py cell 1 now untars it to /tmp/py312 and builds /tmp/qenv from it.
  The cp311 wheelhouse kernel is obsolete.
- **Kaggle Qwen debug PASSED (13:36 UTC, `eeshsaxena/qwen-kaggle-debug` v2):** py312 venv install 229 s;
  vLLM server up with the BASE config (no LD_PRELOAD/NCCL tweaks) in 485 s cold (115 s warm); qwen_phase
  ran 24/24 outputs, all parsed and merged; **Kaggle throughput 339 tok/s overall, 15.5 tok/s per sequence
  at C=24 (~372 at full load)** vs rental 389-400. Eval solves 1/24 at the short smoke cap (14.5K), as expected.
- **Full hybrid test = `eeshsaxena/arc-agi2-hybrid-v4b` v2** (py312 bundle), pushed 13:38 UTC. If it passes
  (Qwen phase ran, merge OK, no regression), SUBMIT v2 at 10-08 00:00 UTC (user authorized):
  `kaggle competitions submit arc-prize-2026-arc-agi-2 -k eeshsaxena/arc-agi2-hybrid-v4b -v 2 -f submission.json -m "v4h hybrid: NVARC 330 min + Qwen3.8-27B"`
- **Orphan-watcher gotcha:** a "failed (exit 4)" background watcher from before a session restart can keep
  running as an orphan; one stopped the box at CHAIN_DONE before the rehearsal began. After a restart, list
  and kill stray loops: `ps -ef | grep -E "watch_|mon_"`.
- **v4b result:** commit COMPLETE; venv install OK, model found, routing OK, GPUs free, but the vLLM engine
  failed to initialise on Kaggle (root cause not in the last 40 log lines). Debug kernel
  `eeshsaxena/qwen-kaggle-debug` (`work_2026-10-07/qdebug/`) tries server configs base / LD_PRELOAD real
  libcuda / NCCL_P2P_DISABLE / +NCCL_SHM_DISABLE / no-MTP and prints root-cause lines, then runs 24 outputs.
- **Hybrid test commit = `eeshsaxena/arc-agi2-hybrid-v4b` v1** (started 12:09 UTC).
- **Rehearsal (G3a) queued on the box** after G2: `hybrid/rehearsal/after_g2.sh` runs qwen_phase.py for
  45 min on eval2 with the V100 NVARC dumps, then `score_merge.py` prints NVARC-only vs NVARC+Qwen.
  Local watcher `scratchpad/watch_reh.sh` stops the box on REHEARSAL_DONE (cap 13:45 UTC).
- Session-restart gotcha: background watchers die with the Claude session. After any restart,
  immediately re-run `scratchpad/watch_chain.sh` (auto-stop) or the box bills unattended.

### Standing and hard dates
- Public LB **30.14**, rank **#868 / 2539** (v2 submission 56179362; v1 56164204 errored).
- Deadlines: entry/team-merger **Oct 26**, FINAL **Nov 2 23:59 UTC**, Paper writeup Nov 9.
- **1 submission per day**; pick 2 finals by hand (never by public luck).
- Top: Tufa Labs 83.61, rabbithole 80.56, Yi-Chia Chen 77.22, nvbanana (CPMP) 76.67; #8 = 48.33.
- Score granularity: 1 task = 0.833, steps of 0.139 (1/6 task). 99 teams tied at 30.14 sit
  ahead of us on tie-break, so even 30.28 passes all of them. >31 = rank ~430, >33 = ~48.

### What we learned today (reports in `work_2026-10-07/reports/`)
- **FORUM_UPDATE**: 85 topics read, 54 findings verified.
  - Stock NVARC single-draw mean **28.98, sd 1.65**. Our 30.14 is about the 80th percentile.
  - The "33.89" notebook (koushikrudra/failed-in-aimo) is stock code on a lucky draw; its author
    reruns get 28-29. No same-family public notebook has a real mean gain.
  - We ALREADY decode **16 views** (augment(n=2) = 8 dihedral x 2 colour perms), so the eval-aug
    A/B is shelved. The claim that the hidden test is training-sized is FALSE (it came from the
    placeholder file).
  - CPMP: Qwen 3.8 "reshuffled everything". Pure-Qwen submissions score only 8-14. A hybrid is
    the only plausible route past ~35.
- **RESEARCHFORGE_ASSESSMENT**: do NOT use its experiment engine.
  - Its `candidate > baseline` rule certifies noise 20-33% of the time.
  - Venv mode runs AI code that can read `~/.kaggle` and `~/.ssh`; Docker mode has no GPU.
  - Research (arXiv) mode is fine with precautions. Build our own paired evaluator instead
    (McNemar + bootstrap lower bound).
- **COLAB_VS_KAGGLE_COMMIT**: Colab CANNOT skip the Kaggle commit. Kaggle scores only a committed
  version whose output contains submission.json, rerun on that version's accelerator. The 7-17 h
  wait is Kaggle's L4x4 queue.
- **GPU_RENTAL_REPORT**: verified live prices. Vast 4xL4 $1.07/hr (unverified hosts only); RunPod
  Secure 4xL4 $1.96/hr (can run Kaggle's own Docker image, best for 12 h rehearsals); Jarvislabs
  INR billing.
- Earlier falsified: continued-SFT on hard synthetic data made eval2 NLL worse; selection is
  near-maxed (33 vs oracle 37 / 172 on our dumps).

### User decisions (2026-10-07)
- **NO resubmission of v2.**
- **AUTHORIZED:** push v3 as private kernel `eeshsaxena/arc-agi2-nvarc-v3` and SUBMIT it as soon
  as its Kaggle commit passes cleanly (no need to re-ask).
- Goal: "near-top finish". Rented a GPU today; spend tied to gates.

### Strategy: NVARC + Qwen3.8-27B hybrid (staged, money-gated)
| Phase | Dates | HW | Gate |
|---|---|---|---|
| 0 Floor | daily | Kaggle | v3 submissions (~20%/draw to beat 30.14) |
| 1 Speed test | Oct 7-8 | 4xL4 | **>= ~350 tok/s** aggregate at long outputs, else STOP (~$4 spent) |
| 2 Build + accuracy | Oct 8-12 | fast 96GB card (RTX PRO 6000 ~$1.41/hr) | projected **+3 LB points**, else STOP (~$55) |
| 3 Hybrid notebook | Oct 12-18 | 4xL4 + Kaggle | full rehearsal < ~11 h AND beats NVARC-only |
| 4 Tune + submit | Oct 18-Nov 1 | as needed (V100 free after RSNA ends Oct 22) | stop when gains flatten |
| 5 Finals | Nov 1-2 | none | 2 best-EV runs that finished in time |

Budget: realistic ~$100-150, hard cap ~$200.

**Qwen 3.8 facts** (feasibility workflow wf_c4547faa-b4e; files in `work_2026-10-07/qwen38/`):
- Model `Qwen/Qwen3.8-27B-FP8`, revision `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`, 30.87 GB,
  Apache-2.0. Hybrid architecture (48 DeltaNet + 16 full-attention layers) with a built-in MTP
  layer. KV is about 32 KB/token in FP8 (2.15 GB per 64K trace).
- arcprize.org: xhigh 42.36% semi-private (~60-66K output tokens per attempt). Effort is passed
  via `chat_template_kwargs: {"enable_thinking": true, "reasoning_effort": "xhigh"}`.
- Measured on Kaggle 4xL4: russcore notebook (vLLM 0.19, FP8, TP4, no spec, C=24) gave
  **~255 tok/s** and scored 10.14 pure-Qwen. Estimate with MTP + FP8 KV: ~380 / 520 / 650 tok/s
  at 64K / 32K / 16K caps.
- **L4 recipe:**
  - `--kv-cache-dtype fp8`, `--attention-backend TRITON_ATTN`, PLUS env
    `VLLM_FORCE_ATTN_BACKEND=TRITON_ATTN`, so the MTP drafter also avoids FlashInfer (FlashInfer
    FP8 needs SM90; on L4 it crashes with an illegal memory access).
  - `--speculative-config {"method":"mtp","num_speculative_tokens":6}`; drop to 2 if it crashes
    or the output is garbled.
  - `--gpu-memory-utilization 0.94`, `--max-model-len 65536`, `--reasoning-parser qwen3`,
    `VLLM_USE_FLASHINFER_SAMPLER=0`.
  - Alternative speculator: `RedHatAI/Qwen3.8-27B-speculator.dspark` (method `dspark`, k=7).
- vLLM **0.27.1** pinned (on PyPI 2026-08-11, and a Kaggle offline wheelhouse exists).
- Hybrid design (split_ev.py): SEQUENTIAL. Shrunk NVARC first (cheap-first, phase deadline),
  then Qwen TP4 on low-confidence queries. NVARC keeps attempt_1; Qwen fills attempt_2, verified
  on the train pairs. EV ~37-44 public if throughput holds.

### Rented box (Vast.ai), $1.12/hr while RUNNING (credit $19.07 at 08:12 UTC 10-07)
- **Instance 54604662**, Israel 4x L4, image `pytorch/pytorch:2.10.0-cuda12.8-cudnn9-devel`,
  200 GB. SSH: `ssh -p 25564 root@ssh5.vast.ai` (works).
- vastai CLI: `C:\Users\eeshs\AppData\Local\Programs\Python\Python312\Scripts\vastai.exe`, always
  with `PYTHONIOENCODING=utf-8`. Key in `~/.config/vastai/vast_api_key`. 2FA session (email): run
  `vastai tfa send-email`, the USER runs `vastai tfa login ... -c CODE`. Never echo the API key.
- Stop: `vastai stop instance 54604662` (disk ~$0.05/hr stays). Destroy needs `-y`.
- Box layout: venv `/workspace/venv` (uv, py3.12, vLLM 0.27.1, torch 2.13 cu130); model
  `/workspace/models/Qwen3.8-27B-FP8` (29 GB, rev 017b9c7); kit `/workspace/kit/`; logs
  `/workspace/logs/`; results `/workspace/bench/results.jsonl` (phase 1) and `g2.jsonl` (G2).
- Kit (local copy `work_2026-10-07/qwen_box/`):
  - `serve.sh`: TP4, FP8 KV, TRITON_ATTN, `--language-model-only` and MTP `attention_backend`
    both feature-detected (both present in 0.27.1).
  - `run_phase1.sh`: G1 speed test (MTP2 vs nospec; short and ~32K-context decode; best at C=32).
    Fixed race: server liveness is tracked by serve.sh's PID, not `pgrep "vllm serve"`.
  - `after_phase1.sh` (chained, running): on PHASE1_DONE, applies G1 (best ctx32k >= 180 tok/s),
    serves the fastest config and runs `g2.py` (admission window 150 min) -> CHAIN_DONE/NOGO.
  - `g2.py`: single-attempt Qwen accuracy on the 139 NVARC-failed eval2 outputs
    (`g2_targets.json`), arcprize-style prompt, /v1/completions with client-side chat template,
    think cap 45056 with forced commit (`</think>` + 6144-token answer), resume-safe JSONL.
- Local watcher (`scratchpad/watch_chain.sh`) STOPS the instance on CHAIN_DONE/NOGO, chain death,
  13:30 UTC, or credit < $11.
- **Phase 1 results so far:** MTP2, C=24, short context: **613.6 tok/s**, MTP acceptance 0.774
  (2.4x russcore's 255). Long-context and nospec rows pending.

### Desk result: early-stop loss for NVARC (cheap-first order, eval2 dumps, work proxy)
- Of the 33 eval2 outputs NVARC solves: 30 fall in the first 50% of the work, 31 by 60%,
  32 by 70%. Solves concentrate in cheap tasks, so cutting NVARC at ~60-70% of its run loses
  ~1-2 of 33 (3-6% of solves, ~1-1.8 LB points) and frees ~200-250 min of 4xL4 for Qwen.

### v3 notebook: PUSHED 2026-10-07 ~08:20 UTC as `eeshsaxena/arc-agi2-nvarc-v3` version 1
- Content: ours (incremental flush) + cheap-first queue + 600 s flush + pass-A hard stop + guarded
  loader/atomic writes + bounded pass B (attempt_1 never changes). Details: `CHANGES.md`.
- Post-review margin change: pass B gate 45 min, start cutoff 23 min, soft end 22, hard stop 21
  -> pass B is gone >= 31 min before the 12 h limit. All 8 CPU test groups pass.
- Snapshot: `work_2026-10-07/v3_snapshot/` (cells/, build.py, tests/). Push dir:
  `work_2026-10-07/v3_push/`.
- The commit run is queued (est. 45-60 min of L4x4 plus a 7-17 h queue). A local poller
  watches `kaggle kernels status`. When COMPLETE, check the log (cell 8 ran, pass-B lines,
  submission.json present), then submit (authorized):
  `kaggle competitions submit arc-prize-2026-arc-agi-2 -k eeshsaxena/arc-agi2-nvarc-v3 -v 1 -f submission.json -m "v3: cheap-first + bounded pass B + robustness"`

### Other machines
- Uni V100 box (`<user>@<uni-box-lan-ip>`) is busy with the user's RSNA `fleet_train.py` jobs
  until RSNA ends Oct 22. Do NOT kill them.
- It has no FP8 and 16 GB, so it cannot run Qwen3.8-27B. Use it for NVARC-side work after Oct 22.
- Its V100 runs hot (80 C idle) and has a flaky PSU (weekly reboots).

---

# HISTORY (older entries, superseded where they conflict with CURRENT STATE)

## (was) HANDOFF: ARC Prize 2026 (updated 2026-09-02, session b)

## Current state: TRM neural arm runs on the local RTX 4050 (6GB)
The 4050 is now a working **dev card for the TRM arm** — TTFT config tuning and
candidate-dump generation happen here, saving Kaggle GPU quota (user's Kaggle
quota is low). TTFT itself still runs at judge time on Kaggle; local runs are R&D.

### Environment (rebuilt this session)
- `py -3.12` global has **torch 2.5.1+cu121, CUDA True on RTX 4050** (CUDA v13.2).
- Persistent venv: `.venv312` (created `--system-site-packages` to inherit that
  CUDA torch). TRM deps installed: hydra-core 1.3.2, omegaconf, einops, argdantic,
  coolname, tqdm, adam_atan2_pytorch, kaggle. **numba NOT needed** for eval path.
- Install gotcha: `pip install` with many pkgs + `--system-site-packages` stalls
  in resolver backtracking (looks hung, 0 output under -q). Fix: install in small
  targeted groups. Big downloads also starve pip bandwidth — sequence them.

### Assets on disk
- Pretrained checkpoint: `data-nvarc/trm-031/step_220708` (2.16 GB, torch archive).
  Downloaded via Kaggle REST API + curl (creds at `~/.kaggle/kaggle.json`).
- Eval2 data: `data-trm/arc2eval-aug-8` (seq_len 900, vocab 12, 120 puzzles).
  Building `data-trm/arc2eval-aug-32` (richer, for the real TTFT run).
- Combined input layout: `reference/TRM/kaggle/combined/` (eval2, train2, concept).

### Runners (Windows-patched, in reference/TRM/)
- `run_eval_arc.py` — TTFT + ARC evaluator, writes submission.json/votes.json.
- `run_trm.py` — pretrain-no-eval variant.
- Patches (all marked): hydra compose API (no argparse), in-process DataLoader
  (num_workers=0), single-process dist guard, votes.json writer, and NEW this
  session: **strip `_orig_mod.` prefix** in `load_checkpoint` (checkpoint saved
  from a compiled model; our DISABLE_COMPILE=1 model has unprefixed keys).

### Working TTFT command (baseline validated at epochs=1, batch 8, ~2.8GB/6GB, 97% GPU)
```
cd reference/TRM
DISABLE_COMPILE=1 ../../.venv312/Scripts/python.exe run_eval_arc.py \
  arch=trm data_paths="[../../data-trm/arc2eval-aug-8]" \
  arch.L_layers=2 arch.H_cycles=4 arch.L_cycles=4 arch.halt_max_steps=10 \
  +load_checkpoint=../../data-nvarc/trm-031/step_220708 \
  +checkpoint_path=../../scratch-trm/eval_baseline \
  epochs=1 eval_interval=1 min_eval_interval=0 \
  global_batch_size=8 ema=True lr_warmup_steps=200 lr=0.0001
```
Batch 8 uses only ~2.8GB -> can raise to 16 for the real run. eval_interval must
divide epochs. Outputs land in `<checkpoint_path>/evaluator_ARC_step_<N>/`.

## CONSTRAINT (user, 2026-09-03): do NOT use the laptop GPU/CPU for any
## workload until the user explicitly says so. The RTX 4050 is OFF-LIMITS.
## All compute runs on the university box (V100/CPU) via SSH only. The local
## 4050 TRM run was killed per this instruction. Do not restart it unprompted.

## UNIVERSITY BOX (<user>@<uni-box-lan-ip>) — FULLY ARMED for V100 run
HP ProLiant DL380 Gen10, Ubuntu 24.04, 40 cores, 125GB RAM, 8TB free,
**Tesla V100 16GB**. Set up under `~/arc-prize-2026/`:
- `.venv` = torch 2.5.1+cu121 (V100 visible) + all TRM deps incl. numba.
- `TRM/` = patched code (scp'd from laptop, has _orig_mod strip + votes.json).
- `data-nvarc/trm-031/step_220708` (2.16GB ckpt), `data-trm/arc2eval-aug-128`
  (15,424 ids — richer than the 4050's aug-32). Box has its own ~/.kaggle creds.
- Launch config VERIFIED to compose (evaluators=[arc@ARC], paths OK).
- V100's 12GB is held by a **SlowFast video-training job** (`egoindustrial`,
  PID 252994, ~37h run, cwd ~/egoindustrial) — NOT the RSNA job (that small
  process already exited). User said **leave it running** (2026-09-03), so the
  V100 stays busy until SlowFast finishes; only 3.9GB free. Do NOT kill it.
- Qwen arm **import test PASSED** on box (transformers 5.16.1/peft 0.20): solver
  imports, tokenizer loads (13-token grid vocab, "012\n345"->[0,1,2,10,3,4,5]),
  loader classes OK. Only GPU-runtime pass remains (needs V100 free).
- **ARMED (disconnect-proof):** tmux session **`arctrm`** on the box runs
  `~/arc-prize-2026/arm_trm.sh`, which polls every 120s and AUTO-LAUNCHES the TRM
  run the moment the V100 has >=14000 MiB free (won't preempt RSNA). Survives LAN
  disconnect + Claude session end (lives in tmux on the box). Per user request
  2026-09-03: "even if I am disconnected to LAN it still works."
  - Check status:  `ssh <user>@<uni-box-lan-ip> 'cat ~/arc-prize-2026/arm.log;
    tail ~/arc-prize-2026/ttft_v100.log'`  and  `tmux ls`.
  - Cancel:  `ssh ... 'tmux kill-session -t arctrm'`.
- **Exact launch (run from ~/arc-prize-2026/TRM when V100 idle):**
```
DISABLE_COMPILE=1 ../.venv/bin/python -u run_eval_arc.py \
  arch=trm data_paths="[../data-trm/arc2eval-aug-128]" \
  arch.L_layers=2 arch.H_cycles=4 arch.L_cycles=4 arch.halt_max_steps=10 \
  +load_checkpoint=../data-nvarc/trm-031/step_220708 \
  +checkpoint_path=../scratch-trm/ttft_v100 \
  epochs=2000 eval_interval=500 min_eval_interval=0 \
  global_batch_size=32 ema=True lr_warmup_steps=200 lr=0.0001
```
  V100 @ batch 32, 2000 epochs ≈ 2-2.5h (vs 4050's ~8h) -> targets paper's ~7.5%.
  Can push batch 48 (~13GB) once confirmed. Outputs -> scratch-trm/ttft_v100/.

## QWEN ARM — WORKING END-TO-END (2026-09-04). Full 120-run grinding.
## EARLY SCORE (6 puzzles/35 dumps): tools/score_dumps.py -> 1/5 tests solved (20%).
## Real ARC-AGI-2 puzzles being solved. Last mile validated: qwen dumps ->
## arc.candidates.load_qwen_dump -> arc.ensemble.select_two -> vs eval2 solutions.
## Scorer lives at tools/score_dumps.py (also on box under ~/arc-prize-2026/).
## Re-run on the box as more puzzles finish for a firmer number; ~16-20h for 120.
FINAL WORKING CONFIG (qwen_arm.py + qwen_launch.sh): **bf16** (NOT 4-bit — Volta
sm_70 has no fast int4, QLoRA was ~10x slower), LoRA r=64 augs=16, adamw_8bit,
grad-ckpt, **--max-seq-length 3072** (4096 OOMs), **--max-steps 32** (TTFT loss
hits ~0.002 by step 16; full augment(n=16)=128 rows @ ~15s/step is too slow),
batch-1 scoring. Per-puzzle ~5-13 min -> 120 puzzles ~26h, resumable.
THE FULL BUG CHAIN (all real, all fixed) that stood between "runs" and "works":
 1. Memory: bf16 OOMs on SHARED 16GB -> QLoRA; but QLoRA slow on Volta -> back to
    bf16 once GPU exclusive (seq 3072 to fit).
 2. Tokenizer: 'user'/'assistant' (ids 11/12) untokenizable -> add_tokens maps to
    existing ids; without it TTFT no-op (loss 0) + garbage generation.
 3. Decode ragged batch: inference_turbo_dfs did torch.tensor(list-of-diff-length
    prompts) -> ValueError, aborted ALL decoding (the real "0 dumps" cause).
    Fix: decode ONE prompt at a time.
 4. TTFT memory (~6GB grads/opt) not freed before decode -> clear p.grad + empty_cache.
 5. calc_scores batch-4 forward on ~2800-tok seqs = 1.78GB spike OOM -> batch-1.
Model generates valid grids (greedy debug confirmed). max_new_tokens=931, 16 eval
subkeys/test. Dumps -> arc/candidates.py load_qwen_dump -> ensemble.
Per user 2026-09-03 ("queue yourself to the GPU whenever free, even if laptop off"):
box-resident tmux session `qwenarm` runs `~/arc-prize-2026/qwen_launch.sh` — a loop
that (1) waits for RSNA gone + V100 >=14GB free, (2) runs qwen_arm.py on the full
card (seq 3072, --grad-ckpt, --limit 20, PYTORCH_CUDA_ALLOC_CONF=expandable_segments),
(3) re-queues/resumes if killed (skips puzzles with a `_state/<key>` marker),
(4) stops at `<out>_state/_ALL_DONE`. Survives laptop-off / disconnect / session-end
(only a deliberate kill by training/root stops it; re-running the script resumes).
GPU-runtime findings: bf16 model ~6.9GB load; bf16 OOMs on the SHARED V100
(other jobs rsna+egoindustrial hold ~3GB) even at seq 2048 (qwen alone ~12.7GB
-> 15.7GB total -> OOM). **FIX: 4-bit QLoRA** (bitsandbytes 0.50.2, nf4 +
double-quant, bf16 compute) — WORKS on Volta sm_70, base load = **4.0GB** (vs
6.9), so qwen ~10GB peak fits alongside the other ~3GB. build_model uses
BitsAndBytesConfig + prepare_model_for_kbit_training(use_gradient_checkpointing);
TrainingArguments gradient_checkpointing=False (prepare already did it).
Launcher: seq 2048, free-threshold lowered 14000->12000 (other jobs persistently
hold ~3GB so 14GB-free never happens). TrainingArguments `warmup_ratio` removed
in transformers 5.x -> warmup_steps (+ code filters unknown args). **Still not fully proven end-to-end (RSNA has hogged the
GPU every window so far); first real puzzle on a free GPU is the true test.**
**CRITICAL TOKENIZER BUG (found 2026-09-04, fixed):** the fine-tuned model's
16-token vocab has `user`=11 / `assistant`=12, but the fast AutoTokenizer CANNOT
emit them from text (`tok.encode("user")` -> `[]`). So every formatted prompt
`<|im_start|>user\n...` tokenized as `[14,10,...]` — the role tokens the model
was TRAINED on were missing. Result: model generated garbage (0 valid candidates
across all 20 puzzles) AND the completion-only collator (keys on 11/12) masked
ALL labels -> `loss=0.000`, TTFT a total no-op. The first "overnight completion"
(20 done, 0 dumps) was hollow because of this. FIX in build_model:
`tokenizer.add_tokens([AddedToken("user",normalized=False,special=False),
AddedToken("assistant",normalized=False,special=False)])` — maps to EXISTING ids
11/12 (vocab stays 16, NO embedding resize). Verified: role tokens appear,
113/3857 labels unmasked (was 0). Other memory fixes that stacked up first:
QLoRA nf4 (bnb 0.50.2 works on Volta, 4GB vs 6.9), LoRA r=256->64,
paged_adamw_8bit (OOM was in optimizer step), seq 2048->4096 (short seq made
cut_to_len strip ALL demos -> IndexError in fmt_train), per-puzzle try/except
(a bad puzzle is skipped+marked-done, never fatal). Per-puzzle ~8-12 min.
Last-mile fix (2026-09-03): resume markers moved to SIBLING `<out>_state/` (were
polluting `--out`, which `arc/candidates.py::load_qwen_dump` bz2-opens per entry);
candidates.py now skips `_`-prefixed/non-file entries + tolerates partial writes.
Check: `ssh <user>@<uni-box-lan-ip> 'cat ~/arc-prize-2026/qwen_arm.log; tail ~/arc-prize-2026/qwen_run.log'`.
GOTCHA: never `pkill -f qwen_launch.sh` from an ssh cmd containing that string — it
self-matches and kills the ssh (exit 255). Use `tmux kill-session -t qwenarm`.

## QWEN ARM (the real point-driver, ~22-30%) — build notes
NVARC's Qwen kernel uses unsloth+flash-attn, which DON'T support the V100
(Volta sm_70). Rebuilt for Volta as `qwen/qwen_arm.py` on the box (263 lines,
compiles): plain transformers `AutoModelForCausalLM(attn_implementation="sdpa",
bf16)` + `peft.LoraConfig(r=256,...,use_rslora)` + `transformers.Trainer` +
the completion-only collator; single-GPU loop (no 4-worker queue).
`turbo_dfs`/`inference_turbo_dfs`/`calc_scores` copied verbatim (pure HF).
Extracted originals: `reference/kernels/qwen/extracted/`. Loader/decoder
(`qwen/arc_loader.py`, `arc_decoder.py`) are unsloth-free, transferred as-is.
- Fine-tuned model = Kaggle `sorokin/qwen3_4b_grids15_sft139/.../1` (~6.76GB,
  2 safetensors) downloading to `~/arc-prize-2026/models/`. Custom ~16-token
  grid-native vocab (digits/newline/special) baked into its tokenizer.
- Deps: transformers/peft/accelerate/datasets (targeted install; bitsandbytes
  dropped unless 4-bit needed, sentencepiece not needed). Resolver stalls if
  bundled with bitsandbytes -> install core group alone.
- **NOT GPU-tested.** First V100 run is SUPERVISED: calibrate for 16GB
  (--max-seq-length, --grad-ckpt). bf16 weights ~6.76GB leave ~9GB headroom.
- Run (single GPU, when V100 free & AFTER TRM):
```
cd ~/arc-prize-2026/qwen
../.venv/bin/python qwen_arm.py --model ../models --test <arc_test.json> \
  --out ../scratch-qwen/out --grad-ckpt --limit 2   # smoke first, then full
```
  Writes bz2-pickle candidate dumps per subkey (NVARC format) -> feeds
  arc/candidates.py + arc/ensemble.py. Do NOT auto-queue untested behind TRM.

## RUNNING NOW (background task bsclo0nbf, launched ~end of session b)
Real overnight TTFT on the 4050:
```
cd reference/TRM
DISABLE_COMPILE=1 ../../.venv312/Scripts/python.exe -u run_eval_arc.py \
  arch=trm data_paths="[../../data-trm/arc2eval-aug-32]" \
  arch.L_layers=2 arch.H_cycles=4 arch.L_cycles=4 arch.halt_max_steps=10 \
  +load_checkpoint=../../data-nvarc/trm-031/step_220708 \
  +checkpoint_path=../../scratch-trm/ttft_aug32 \
  epochs=1000 eval_interval=500 min_eval_interval=0 \
  global_batch_size=16 ema=True lr_warmup_steps=200 lr=0.0001
```
- 22,375 total steps, ~1.0-1.2 s/it on the 4050 => ~7-8h. GPU 100%, 4.45/6.1 GB.
- Writes submission.json + votes.json at epoch 500 (~4h) and 1000 to
  `scratch-trm/ttft_aug32/evaluator_ARC_step_<N>/`. Log: `scratch-trm/ttft_aug32.log`
  (read with `tr '\r' '\n'` — tqdm uses CR). Use python `-u` (unbuffered).
- **numba IS required** for the ARC evaluator (evaluators/arc.py) or it silently
  reports "Running 0 evaluator(s)" and writes no submission. Now installed.
- **Windows gotcha:** `nohup bash -c '...python...' &` dies with 0 output. Use the
  harness background (run_in_background) instead; it's reliable + auto-notifies.
- Baseline (epochs=1, aug-8, batch 8): token-acc 0.627, exact 0.0 (=~no-TTFT,
  expected). Confirmed checkpoint loads + inference runs (10 halt steps/batch).

## Next actions (in order)
1. When bsclo0nbf finishes (~8h) OR at the epoch-500 eval: read exact_accuracy
   + ARC/pass@1 from `scratch-trm/ttft_aug32.log`; inspect submission.json/votes.json.
2. Feed real TRM candidate dumps into `arc/ensemble.py` selection tuning
   (replaces the synthetic self-test in tools/bench_selection.py).
3. If exact_accuracy looks worth it, consider a longer run (2000 epochs ~15h)
   or aug-64. If throughput allows, batch 24 (still <6GB).

## Symbolic arm (separate, CPU): capped at 0/167 eval — ceiling reached.
Kept as one ensemble arm. See RESEARCH.md.

---

## STATUS 2026-09-04 (late) — datagen filter armed

**Running on box (tmux, survive disconnect):**
- `qwenarm` (PID 502263): Qwen eval, 31/120 puzzles, ~35-39% on eval2 sample.
  Full 120, `--grad-ckpt --max-seq-length 3072 --max-steps 32`. ~a day left.
- `arcfilter`: difficulty filter, WAITING for >=14000MiB GPU free. Auto-starts
  when qwenarm frees the card. Logs -> datagen/filter.log.
- `train_p01` (Sep 1): the USER's job, not mine. Leave it.

**Datagen pipeline (datagen/):**
1. gen_tasks.py -> DONE: 450/450 generators, 89,900 tasks in out/raw/*.jsonl.
   Schema: {task_id, generator_hash, difficulty(easy/med/hard heuristic),
   instance_hash, seed, train[], test[]}.
2. difficulty_filter.py (GPU) -> scores each task by BASE sft139 per-token NLL
   (teacher-forced, QwenFormatter, 16-tok vocab, NO LoRA). High NLL = hard =
   keep. Writes out/scored.jsonl (+ nll_per_tok) and out/hard.jsonl (top 50%).
   Patched with scores_with_oom_retry() (halves batch on CUDA OOM). Resumable
   by instance_hash. Launcher: filter_launch.sh (gates on GPU free).
   Rationale: forum 733930 (Ravindra) — easy synthetic data doesn't improve
   hard ARC-AGI-2; must filter to what the model fails.
3. NEXT (not yet written): continued-SFT on hard.jsonl from sft139 checkpoint,
   then re-eval + ensemble.

**Selection A/B done (tools/ab_selection.py):** kgmon == probmul3 == select_two
on Qwen-only dumps (all 34.8%). Our select_two edge needs the TRM arm; decisive
A/B is on COMBINED dumps. TODO: select_two single-source fallback to kgmon.

**Forum intel (RESEARCH.md 2026-09-04):** LB leaders >70%; public NVARC repro
~33.89%; L4x4=96GB / ~12h submit budget; models now fine-tunable; 2B variant
sft141 exists. Reproduction caps ~33% — past that needs hard-data continued-SFT.

**Order when GPU frees:** filter (quick, <2h) -> TRM arm dumps -> combined
ensemble + select_two A/B -> continued-SFT (big) on hard.jsonl.

**Gotchas:** long `sleep` in an ssh cmd dies on laptop disconnect (heartbeat
bw2z35leg exit 4) — box work must live in tmux, not the ssh session. Never
`pkill -f qwen_launch.sh` from an ssh cmdline containing that string (self-match).

---

## STATUS 2026-09-04 (later) — decision: BOTH, in order

User chose "both, in order": bank the ~30-33% reproduction submission FIRST,
then continued-SFT (reach) on top.

**Done this session (compute-free):**
- arc/ensemble.py: select_two now has a single-source fallback. With one arm it
  ranks by votes(dominant)+z(tiebreak), NO invariant penalty -> provably can't
  regress below kgmon. Verified: select_two == kgmon == probmul3 = 11/28
  (39.3%) on eval2 Qwen-only. Invariant/diversity logic engages only with >=2
  arms (the decisive A/B is on TRM+Qwen). Synced to box.
- datagen/continue_sft.py + continue_sft_launch.sh: STAGED (not queued).
  LoRA r=256 + rslora incl embed/lm_head continued-SFT of sft139 on hard.jsonl.
  Loss ONLY on test-answer tokens = the exact quantity difficulty_filter scored
  (join hard.jsonl.instance_hash -> out/raw grids). Launcher gates on
  hard.jsonl AND out/_SFT_GO sentinel AND GPU free, so it will NOT front-run the
  reproduction/TRM work. Greenlight later with: touch datagen/out/_SFT_GO.

**Queue order when GPU frees (reproduction first):**
1. arcfilter (armed) -> hard.jsonl. Quick (<2h). [path 2 prep, cheap]
2. TRM arm dumps  <-- NEXT to queue; NOT yet queued. Needed for reproduction.
3. combined-arm ensemble + select_two A/B vs kgmon (the real edge test).
4. wire Kaggle submission notebook (r=256 / 1200s-per-puzzle time-gate / L4x4);
   bank the ~30-33% submission. <-- still to build; nothing wired end-to-end yet.
5. THEN touch out/_SFT_GO -> continued-SFT (reach) -> re-eval from stronger base.

**Still TODO for path 1:** TRM arm launcher + the actual submission notebook.
Those are the gaps between "arms produce dumps locally" and "a scored Kaggle sub".

---

## STATUS 2026-09-05 — TRM arm queued (reproduction path)

**GPU queue now serialized (tmux, box-resident):**
  qwenarm (running, 60/120, ~37-40%) -> arcfilter (waits GPU free) ->
  trmarm (waits hard.jsonl + GPU free). No races: trmarm needs hard.jsonl
  which only the filter writes, so filter strictly precedes TRM.

**TRM arm (TRM/trm_launch.sh, tmux trmarm):** NVARC config verbatim from
reference notebook arc2-trm-v31 (competition-rerun branch):
  run_eval_arc.py arch=trm data_paths=[.../data-trm/arc2eval-aug-128]
  arch.L_layers=2 arch.H_cycles=4 arch.L_cycles=4 arch.halt_max_steps=10
  freeze_weights=False +load_checkpoint=.../trm-031/step_220708 ema=True
  lr_warmup_steps=200 lr=1e-4 global_batch_size=128 epochs=4000 (TRM_EPOCHS env)
  DISABLE_COMPILE=1, single V100 (in-process dataloader, no torchrun).
  Smoke (5 epochs) validates pipeline+memory before the full multi-day run;
  aborts if no submission.json. Full run -> scratch-trm/eval/
  evaluator_ARCPuzzleEvaluator_step_4000/{submission.json,votes.json}, then
  touch scratch-trm/_TRM_DONE.

**Consumable:** evaluators/arc.py (LOCAL PATCH) writes BOTH submission.json
(2 attempts) AND votes.json (full vote lists). arc.candidates.load_trm_votes_json
reads votes.json (up to 10 cands). Dataset verified: identifiers.json +
test_puzzles.json + train/test .npy present.

**TODO for combined ensemble (when _TRM_DONE):** TRM votes.json keys are puzzle
identifiers (identifiers.json), Qwen dumps key on "<taskid>_<testidx>". Must map
TRM keys -> the same convention before merge_pools + select_two. Then the real
select_two-vs-kgmon A/B on TRM+Qwen (single-arm they tie; the >=2-arm case is
where our diversity/invariant edge can finally show points).

**Expectation:** TRM alone historically ~10% (NVARC); its value is the ~2-3
puzzles Qwen misses that TRM gets, recovered via cross-arm diversity in attempt_2.

---

## STATUS 2026-09-05 (midday) — Qwen done, corpus 3x, filter bug fixed

**Qwen eval COMPLETE: 120/120.** Final honest single-arm score on full eval2:
**30.9% (30/97 tests)**. Dead-on the public NVARC reproduction (~33.89%, within
seed variance) — the Qwen arm is a faithful reproduction. Dumps in
scratch-qwen/out (all 120). GPU freed cleanly.

**Gen v2 COMPLETE: 269,308 tasks** (was 89,900). Used 28 CPU workers @ ~346
tasks/s (~6x the 6-worker run), nice -19, GPU untouched. User authorized server
CPU when free+helpful; both held. Bigger raw corpus -> bigger hard set for SFT.

**FILTER BUG (fixed):** my OOM-retry patch put scores_with_oom_retry() at module
level, but calc_scores is imported INSIDE main() -> NameError, filter crashed on
batch 1 (0 scored), which left hard.jsonl absent and stalled trmarm. Fix: pass
the scorer in — scores_with_oom_retry(scorer, qs, ans, tok, model), flush passes
calc_scores. Smoke-tested 16 tasks OK (to a throwaway dir so no premature
hard.jsonl), synced to local, relaunched arcfilter on the full 269k. Now scoring
(GPU 100%). ~1-2h est.

**WATCH:** first 16 tasks (easy-tier gen) had tiny nll_per_tok (med 0.03) — model
nails them (the "too easy" trap). scored.jsonl keeps ALL nlls, so after the run
inspect the distribution; if even the kept top-50% have low absolute NLL, tighten
selection (re-run difficulty_filter selection with --min-nll or smaller
--keep-frac; no rescoring needed — it reads scored.jsonl).

**Chain still serialized:** filter (running) -> hard.jsonl -> trmarm (waiting,
auto-proceeds) -> combined ensemble. continued-SFT staged behind _SFT_GO.

---

## STATUS 2026-09-05 (evening) — full send, both resources pegged

User: "desperately want to win, don't let GPU/CPU free." Both now saturated.

**GPU queue (serialized, auto-cascades):**
  arcfilter (running, 269k) -> out/hard.jsonl
  -> trmarm (waits hard.jsonl+GPU) -> smoke -> 4000-epoch TTFT -> _TRM_DONE
  -> arcfilter2 (waits _TRM_DONE + gen3-done + GPU) -> out2/hard.jsonl
  -> continue_sft (staged, gated out/_SFT_GO) trains on out+out2 hard sets.

**CPU:** datagen3 (tmux) -> out2/raw, n-per-gen 1000, seed-start 600 (no overlap
with out/raw's 0-599), 30 workers, nice -19, ~450k tasks target.

**New dev artifacts:**
- tools/score_combined.py: qwen_only / trm_only / combined_naive (diversity+
  invariant OFF) / combined_full (ON). combined_full - combined_naive = the
  value of our edge on >=2 arms. KEYS ALREADY ALIGN (both -> "<taskid>_<tidx>";
  load_trm_votes_json normalizes TRM). Tested Qwen-only = 30.9%. Run when TRM
  writes scratch-trm/eval/evaluator_ARCPuzzleEvaluator_step_4000/votes.json.
- continue_sft.py: --hard/--raw now accept comma-separated lists (multi-corpus).
- filter2_launch.sh (tmux arcfilter2): 2nd filter pass over out2.

**TRM output keys = task_id (test_puzzles.json), listed per test index -> exactly
"<taskid>_<tidx>". No remap needed (earlier HANDOFF TODO resolved).**

---

## STATUS 2026-09-06 — CRITICAL: Qwen coverage gap + box reboot

**BOX REBOOTED** (~03:00, was up 8d). Killed all tmux. Everything on DISK
survived (741 qwen dumps, 269k+177k corpus, TRM smoke output). Jobs must be
relaunched after any reboot — they are NOT auto-restarted.

**TRM smoke SUCCEEDED at gbs=16** (gbs=128/32 OOM on 16GB V100; eval mem is the
limit). Reference gbs=128 assumes 4xL4/24GB. Use gbs=16 epochs=500 (matched
total steps). Evaluator dir is `evaluator_ARC_step_<N>` (class "ARC"), NOT
ARCPuzzleEvaluator — fix any hardcoded path. votes.json format confirmed good.

**CRITICAL FINDING — real Qwen score is ~17.4%, not 30.9%:**
eval2 = 120 tasks / **172 test inputs**. Qwen produced candidates for only 97
test-keys / 76 tasks. **56 tasks have >=1 missing test-key** (44 fully blank, 0
files). score_dumps' 30.9% was computed ONLY over the 97 covered tests; the real
denominator is 172 -> 30/172 = **17.4%**. NOT a length issue (a 1120-tok task is
missing, a 4793-tok task is present) -> those puzzles ERRORED during the run
(per-puzzle try/except writes a done-marker even on failure -> "120/120 done" but
no dump). Likely transient (GPU contention w/ RSNA job + the reboot).

**FIX IN PROGRESS (highest-value lever — could ~2x the real score):**
- Built TRM/kaggle/combined/eval2_missing.json (56 tasks).
- Re-running qwen_arm on them (exclusive healthy GPU) -> scratch-qwen/out_missing.
- Testing 3 first (eval2_missing_test3.json). If dumps appear -> re-run all 56 ->
  copy out_missing/* into scratch-qwen/out -> re-score for TRUE coverage.
- Long tasks (>3072 tok, e.g. 16b78196=4668) may still skip at max-seq 3072;
  consider a 2nd pass at higher max-seq for those.

**REVISED PRIORITY (reproduction first, 1xV100 serial):**
1. Qwen COVERAGE fix (this) -> true ~30% [GPU]  <-- doing now
2. TRM full gbs=16 epochs=500 -> 2nd arm [GPU, ~16-24h]
3. combined ensemble select_two vs kgmon (score_combined.py; TRM dir =
   evaluator_ARC_step_<N>/votes.json)
4. continued-SFT: FILTER IS TOO SLOW at 269k (~0.5 tasks/s = days on 1 V100 w/
   4B fwd). Rethink: SAMPLE ~30-50k + use_cache=False + big batch. Or defer.
5. submission notebook (still unbuilt) = the actual banking mechanism.

**tools/score_combined.py works** (qwen_only/trm_only/combined_naive/full).
Tested w/ 5ep smoke TRM (0% — too weak): combined dragged DOWN by TRM noise, as
expected. A weak arm HURTS the merge -> only include TRM once it's properly
trained, and consider gating TRM candidates by vote strength.

---

## STATUS 2026-09-06 (later) — Qwen coverage fix RESOLVED + recovery running

**Root cause of the 56 blank tasks = the DFS threshold, not a transient error.**
qwen_arm decode: turbo_dfs prunes any path whose CUMULATIVE NLL exceeds
max_score = -log(0.2) = 1.6. For LARGE-output grids (hundreds of tokens),
even a confident model's best path sums past 1.6 -> no complete path -> the
`if decoded:` guard writes nothing -> blank. (cut_to_len does NOT drop long
tasks; it shot-reduces them, so all 56 reach decode.)

**Fixes that FAILED (16GB V100):**
- custom greedy_generate fallback -> OOM (12.6GB resident post-TTFT+decode).
- fallback via turbo_dfs at max_score=1000 -> unbounded 13-ary tree, ran the
  full 540s/subkey budget (looked hung).
- max_score=-log(0.03)=3.5 -> still too tight for 136b0064.

**FIX THAT WORKS:** max_score = -log(0.0003) ~= 8.1 (self-limits by model
confidence) + turbo_dfs per-subkey budget 540s->60s (bounds exploration).
Validated: 136b0064 went 0 -> 2 dumps. Separate greedy_fallback() DISABLED
(call neutered; function still defined, unused). All patched in
qwen/qwen_arm.py, synced to local reference/kernels/qwen/extracted/qwen_arm.py.

**RUNNING:** tmux qwenrecover -> qwen/recover_launch.sh: reprocesses all 56
eval2_missing.json tasks -> scratch-qwen/out_missing, durable restart loop until
out_missing_state/_ALL_DONE. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
~6-20 min/task (per-puzzle cap 1200s) -> up to ~18h for 56.

**WHEN DONE:** copy scratch-qwen/out_missing/* into scratch-qwen/out, then
re-score: true Qwen coverage should rise from 17.4% (30/172) toward the ~30%
NVARC band. NOTE: these are the HARD tasks; many recovered candidates may be
wrong, so expect a partial lift, not a jump straight to 30%.

**Also true now:** score_dumps 30/97=30.9% was over COVERED tests only; real
denominator is 172. Always report X/172.

**GPU queue after recovery:** TRM full (gbs=16 epochs=500) -> combined ensemble
-> (reach) continued-SFT. Filter at 269k is too slow (~0.5 t/s); SAMPLE it later.

---

## STATUS 2026-09-06 (recovery running) — filter optimized; queue simplified

**GPU NOW:** tmux qwenrecover = 56-task Qwen coverage recovery (durable restart
loop). ONLY GPU job. TRM/filter were killed by the reboot + my interventions —
they are NOT auto-cascading anymore; relaunch MANUALLY after recovery:
  1. recovery done -> copy scratch-qwen/out_missing/* into scratch-qwen/out ->
     re-score (report X/172).
  2. launch TRM: tmux new -s trmarm 'bash ~/arc-prize-2026/TRM/trm_launch.sh'
     (gbs=16 epochs=500; waits for GPU free).
  3. combined ensemble: tools/score_combined.py with
     scratch-trm/eval/evaluator_ARC_step_<N>/votes.json
  4. (reach) filter -> continued-SFT.

**FILTER OPTIMIZED (difficulty_filter.py):** was ~0.5 tasks/s (use_cache=True
forced OOM-split to batch-1 => ~1 week for 269k). Added fast_scores() with
use_cache=False + batch 16 (no KV cache, no OOM) => ~10-20x faster, and
--sample-frac F (deterministic subsample by instance_hash) so a representative
~40-130k subset filters in ~1-4h. scores_with_oom_retry now unused. Synced local.
Run later e.g.:
  $PY difficulty_filter.py --model ../models --tasks out/raw \
    --out out/scored.jsonl --sample-frac 0.3 --keep-frac 0.5 --max-seq 2048
(filter_launch.sh still has old --batch 4; update to drop it + add --sample-frac
when relaunching.)

**Corpus on disk:** out/raw 269,308 + out2/raw 177,508 tasks.

---

## STATUS 2026-09-07 — recovery DONE, true score, TRM running

Recovery complete: 56/56 processed, 22 recovered. Coverage 97->115 test-keys
(merged out_missing/* into scratch-qwen/out). BUT recovered tasks (the hardest)
added 0 correct -> **true Qwen eval2 score unchanged: 30/172 = 17.4%** (30/115
on covered). 34 tasks (57 test-keys) timed out on 16GB, stay blank.

KEY REFRAME: 17.4% is a MEMORY-CONSTRAINED lower bound. The blank tasks failed
only for 16GB OOM/timeout; the real submission runs on 4xL4=96GB where they
decode (longer contexts). Local V100 = dev proxy that UNDERSTATES the submission.

Decode fix that recovered coverage: max_score -log(0.2)->-log(3e-4)~8.1 +
turbo_dfs budget 540->60s (qwen/qwen_arm.py). Greedy fallback code exists but
DISABLED (OOM'd). recover_launch.sh in qwen/.

TRM auto-started (gated on _ALL_DONE). smoke at 04:45, then full gbs=16 ep500,
~16-24h -> scratch-trm/eval/evaluator_ARC_step_<N>/{submission,votes}.json.
Then: score_combined --trm-votes <that>/votes.json for the real ensemble A/B.

Autonomous 10h monitoring loop active (local sleep + ssh status, ~30-45min).

---

## CHECKPOINT 2026-09-07 09:5x — GPU RELEASED to user

User asked to release the GPU (will signal when to resume). GPU now idle (5MiB).
TRM-100 run (100-epoch, gbs=16) was STOPPED mid-eval (~batch 700/~1375). It was
NOT checkpointed -> trained weights LOST -> resume restarts from scratch.
Lesson: eval_arc only saves at eval_interval (=epochs here), i.e. AFTER the slow
~5h eval. TODO before next TRM run: save the trained model right after training
and/or reduce eval augmentations so eval isn't a 5h uncheckpointed liability.

STATE (all on disk, safe):
- Qwen arm: 115/172 test-keys covered (out/ merged with recovered dumps).
  TRUE eval2 score 30/172 = 17.4% (memory-constrained lower bound; ~30% on the
  real 4xL4 submission env). Recovery of the 56 hard tasks done (22 recovered,
  0 additional correct -> score flat, coverage up).
- Decode fix in qwen/qwen_arm.py: max_score=-log(3e-4)~8.1, turbo_dfs budget 60s.
- TRM: checkpoint step_220708 staged; gbs=16 VALIDATED (smoke produced output);
  TRM/trm_full_launch.sh runs 100-epoch (TRM_EPOCHS env) direct (no smoke).
  Eval over aug-128 is the bottleneck (~5h). votes.json (when it exists) ->
  scratch-trm/eval/evaluator_ARC_step_<N>/votes.json.
- Ensemble: tools/score_combined.py ready (qwen_only/trm_only/combined_naive/
  combined_full). Keys align (<taskid>_<tidx>).
- Datagen: out/raw 269k + out2/raw 177k; filter too slow at scale (sample it).
- continue_sft.py + filter2/continue_sft launchers staged (gated).

TO RESUME (when user says): re-launch trmarm with TRM/trm_full_launch.sh
(TRM_EPOCHS=100). When votes.json lands: python -m tools.score_combined --qwen
scratch-qwen/out --trm-votes <that votes.json> --challenges ... --solutions ...

NEXT BIG GAP: the actual Kaggle submission notebook (unbuilt) = the only thing
that converts all this into a leaderboard score. Build on 4xL4 assumptions.

---

## STATUS 2026-09-07 (6h autonomous, GPU busy w/ user's job) — SUBMISSION PIPELINE built

GPU occupied by user (PID 536767, ~14GB) -> did compute-free work: the SUBMISSION
pipeline, the missing piece that turns local work into a leaderboard score.

**tools/make_submission.py (TESTED):** dumps -> complete Kaggle submission.json
({task_id:[{attempt_1,attempt_2}]}), select_two per test, safe defaults for any
blank so it's always complete (all 120 tasks/172 tests, 0 malformed).
- `--trm-mode gapfill` (DEFAULT, safe): TRM only fills Qwen-blank tests -> can't
  regress below Qwen-only. Verified: gapfill=30/172=17.4% (== Qwen-only) with
  FULL 172/172 coverage; merge=25/172 (weak smoke-TRM displaces Qwen picks).
- `--trm-mode merge`: full cross-arm select_two; use only when TRM is strong.

**SUBMISSION.md:** exact Kaggle notebook recipe. Qwen arm = reference
kernels/qwen notebook (starter.py queue-per-GPU) with TWO edits: max_score
-log(0.2)->-log(3e-4)~8.1 (stop large-output blanks) + r=256/longer max_seq for
96GB. TRM arm = reference trm notebook (torchrun 4 GPU, gbs=128, aug-128). Cell 8
= make_submission (our ensemble). Input path /kaggle/input/arc-prize-2026/
arc-agi_test_challenges.json (confirm). Reference is NVARC's ~33.89% Qwen-only.

**Key ensemble lesson:** a WEAK arm HURTS a full merge (displaces the strong
arm's correct picks). gapfill is the floor; merge only wins with a strong TRM.
The select_two-vs-kgmon edge is still unproven on strong combined dumps.

**To resume TRM (when GPU frees):** TRM/trm_full_launch.sh (TRM_EPOCHS=100), or
build aug-32 first for a ~2h tractable run. FIX FIRST: make it checkpoint the
trained model before the slow eval (last run lost ~4h when stopped mid-eval).

---

## STATUS 2026-09-07 (12h autonomous, GPU = user's) — SUBMISSION PIPELINE DONE

GPU occupied by user (PID 536767, ~14GB). Kept to compute-free critical path.

DELIVERED + VERIFIED:
- tools/make_submission.py: dumps (+TRM votes) -> COMPLETE Kaggle submission.json
  (every 172 test gets attempt_1/attempt_2; blanks -> identity + common-shape
  default). Verified on eval2: 120 tasks/172 tests/0 missing, scores 30/172=17.4%
  (matches true Qwen-only -> packaging correct). Reads the reference notebook's
  per-subkey bz2 dump format directly (drop-in).
- SUBMISSION.md: full Kaggle recipe (datasets, 4xL4 config r=256/p>=0.2/1200s,
  run flow = reference 4-GPU Qwen queue -> dumps -> our make_submission select_two
  ensemble; TRM optional = our edge; expected ~30-33% + ensemble; 17.4% local is
  a 16GB lower bound). KEY: do NOT re-implement the proven 4-GPU queue; our
  contribution is make_submission swapped in for their arc_decoder selection.
- difficulty_filter.py: added fast_calc_scores + --no-kv-cache (use_cache=False,
  bigger batch) to fix the ~0.5 tasks/s bottleneck for the reach-goal filter.

STAGED (auto/manual when GPU frees):
- trmarm (tmux): waits SUSTAINED GPU-free -> TRM aug-32 100-epoch (~2h) ->
  scratch-trm/eval32/evaluator_ARC_step_<N>/votes.json + _TRM_DONE. aug-32 built.
- When votes.json lands: python -m tools.score_combined + make_submission
  --trm-votes to get the real 2-arm ensemble number.
- Reach (continued-SFT): filter --no-kv-cache on 269k+177k corpus -> hard.jsonl
  -> continue_sft. TRIGGER MANUALLY after TRM + reliable GPU (don't auto-cascade
  a day of speculative GPU work).

BOTTOM LINE FOR WINNING: the submission mechanism now exists end-to-end. The
actual leaderboard score comes from running the reference 4-GPU Qwen queue (+TRM)
on Kaggle's 96GB and packaging with make_submission. Everything is staged/doc'd.

---

## STATUS 2026-09-09 — GPU freed, TRM ran, COMBINED ENSEMBLE MEASURED

User's GPU job finished; TRM aug-32 (100-epoch) auto-ran -> votes.json
(scratch-trm/eval32/evaluator_ARC_step_2089/votes.json). GPU now idle.

REAL 2-ARM RESULTS (eval2, /172):
- Qwen only: 30/172 = 17.4%
- TRM only (100-ep/aug-32, weak/undertrained): 6/172 = 3.5%
- full MERGE (select_two on both everywhere): 25/172 = 14.5% -> weak TRM HURTS
  (near-tied TRM cands displace Qwen's correct picks)
- GAPFILL (Qwen where it has cands, TRM only on the 57 Qwen-blank tests):
  31/172 = 18.0% -> BEATS Qwen-only. make_submission --trm-mode gapfill (DEFAULT).

KEY LESSON: combine strong+weak arms by GAPFILL, not full merge. make_submission
has --trm-mode {merge,gapfill}; gapfill is default and correct for a weak 2nd arm.
On 4xL4 a fully-trained TRM (4000-ep/aug-128) would be far stronger -> merge may
then help; keep gapfill as the safe default.

BUG FIXED: select_two was non-reproducible on near-tied candidates. Added
deterministic tie-break (-fused, -votes, grid.tobytes) in arc/ensemble.py.
make_submission now stable across PYTHONHASHSEED (31/172 for seed 0/0/42).

RECONCILIATION (was 25 vs 31): score_combined uses full-merge (25);
make_submission defaults to gapfill (31). Both correct for their strategy.
TODO: add gapfill mode to score_combined for apples-to-apples.

Final submission generator: tools/make_submission.py (gapfill default). Verified
COMPLETE (172/172, deterministic). This is the packaging for the Kaggle notebook.

---

## STATUS 2026-09-11 — TRM-500 done, ensemble MAXED, honest ceiling

TRM-500 (aug-32, 500-ep, matched steps) completed 2026-09-09 ->
scratch-trm/eval32_ep500/evaluator_ARC_step_10462/votes.json.

FINAL MEASURED (eval2 /172):
- Qwen only: 30/172 = 17.4%
- TRM-500 alone: 11/172 = 6.4% (vs 6 at 100-ep -> more training helped a bit)
- full merge: 26/172 = 15.1% (weak TRM noise displaces Qwen on overlap -> HURTS)
- smart merge (Qwen + TRM top-1 on overlap): 32/172 = 18.6% (== gapfill; TRM
  never recovers a Qwen overlap-miss); smart2 (top-2): 29 (worse)
- **GAPFILL = BEST = 32/172 = 18.6%** (Qwen on its 115 + TRM fills 2 of 57 blanks)

CANONICAL SUBMISSION (this box's best):
  python -m tools.make_submission --challenges <test> --qwen scratch-qwen/out \
    --trm-votes scratch-trm/eval32_ep500/evaluator_ARC_step_10462/votes.json \
    --trm-mode gapfill --out submission.json     # 32/172 = 18.6% on eval2

HONEST CEILING ON THIS HARDWARE:
- 17.4% Qwen / 18.6% gapfill are 16GB-V100 LOWER BOUNDS; the real 4xL4 submission
  covers all 172 (no OOM/timeouts) + fully-trained arms -> ~30-33% reproduction band.
- continued-SFT = evidenced NO-OP (our synthetic corpus is too easy for sft139;
  base NLL med 0.037 -> the Ravindra trap). Not worth GPU-days.
- Stronger TRM = diminishing (500-ep added +1 test via coverage only).
- The 70% frontier needs harder/eval-like data + multi-GPU SFT we don't have.

DELIVERABLE STATE: reproduction + gapfill ensemble + full submission pipeline
(make_submission gapfill default, SUBMISSION.md recipe) are DONE and competitive
for the achievable ~30% range on Kaggle's 4xL4. This is the realistic result.

---

## STATUS 2026-09-11 (later) — notebook packaged + aug-128 TRM staged ("both")

1. KAGGLE NOTEBOOK: kaggle/notebook_cells.md — copy-paste cells: offline setup,
   reference 4-GPU Qwen queue (r=256/p>=0.2/1200s/max_seq>=4096), optional TRM
   arm (aug-128 gbs=128 4000-ep on 4xL4), then OUR make_submission --trm-mode
   gapfill. Attach datasets: sft139, trm-031, this-repo-as-utility, wheels.
   make_submission verified: complete/deterministic (172/172), gapfill best.
2. AUG-128 TRM: TRM/trm_aug128_launch.sh (tmux trm128) — gated on sustained
   GPU-free >=14000 (won't co-tenant with RSNA's 9GB). epochs=150 aug-128 ->
   scratch-trm/eval128_ep150/evaluator_ARC_step_<N>/votes.json + _TRM128_DONE.
   NOTE: literal 4000-ep aug-128 = ~weeks on 1 V100 (reference used 4xL4);
   150-ep aug-128 is the feasible reference-augmentation run (~15-20h on free card).
   Marginal expected gain (aug-32 500-ep only added +1 test via coverage).

When eval128 votes.json exists: re-run tools.score_combined + make_submission
gapfill with it; compare to the aug-32 gapfill 32/172=18.6%.

---

## STATUS 2026-09-11 — FIRST KAGGLE SUBMISSION IN FLIGHT

Pushed the proven public LB33.89 NVARC repro forked under the user's account:
  https://www.kaggle.com/code/eeshsaxena/arc-agi2-nvarc-repro  (version 1)
  RUNNING on 4xL4 (~10h). This is the reliable baseline first real LB number
  (~34% expected). Our gapfill edge = submission #2 after this validates.

KAGGLE AUTH (important, was broken):
- Legacy ~/.kaggle/kaggle.json (username+key) is EXPIRED -> 401.
- Valid creds = OAuth ~/.kaggle/access_token (from laptop, Jun-15, still valid).
- Box 2.2.4 CLI (~/arc-prize-2026/.venv/bin/kaggle) authenticates with
  access_token. Laptop CLI has a py2 slugify bug on push -> DO NOT push from
  laptop. Push/submit from the BOX. (Copied laptop access_token -> box ~/.kaggle/.)

WHEN KERNEL COMPLETES (status COMPLETE): submit with
  ~/arc-prize-2026/.venv/bin/kaggle competitions submit arc-prize-2026-arc-agi-2 \
    -k eeshsaxena/arc-agi2-nvarc-repro -v 1 -f submission.json -m "NVARC repro baseline"
Check status: kaggle kernels status eeshsaxena/arc-agi2-nvarc-repro

NEXT (submission #2, our edge): fork this notebook, add our repo as a utility
dataset + swap the final selection cell for `tools.make_submission --trm-mode
gapfill` (Qwen + TRM). Also the aug-128 TRM (tmux trm128) still gated for a
stronger 2nd arm. Notebook recipe: kaggle/notebook_cells.md.

---

## STATUS 2026-09-11 — FIRST SUBMISSION LANDED (pending scoring)

Submitted: ref 56164204, "NVARC LB33.89 repro - first baseline", status PENDING
(Kaggle re-running on hidden test -> publicScore). Kernel eeshsaxena/
arc-agi2-nvarc-repro v1 ran the public-test commit in ~28min, produced valid
submission.json (120 tasks). DAILY QUOTA NOW 0 -> submission #2 tomorrow.

Check score: kaggle competitions submissions arc-prize-2026-arc-agi-2 (via BOX
2.2.4 CLI + ~/.kaggle/access_token; legacy kaggle.json expired).

Expected publicScore ~33-34 (proven repro). SUBMISSION #2 (our edge, tomorrow):
fork this kernel, add our repo as utility dataset, swap final cell for
tools.make_submission --trm-mode gapfill (Qwen + TRM). See kaggle/notebook_cells.md.

---

## STATUS 2026-09-11 (later) — TRM-500 done, gapfill validated 18.6%

Submission #1 (56164204) still PENDING (hidden-test scoring, hours).
TRM-500 (aug-32) FINISHED: step_10462 checkpoint + votes at
scratch-trm/eval32_ep500/evaluator_ARC_step_10462/votes.json.

STRONGER-TRM ensemble (eval2 /172):
- Qwen only 30/172=17.4% | TRM-500 alone 11/172=6.4% (100-ep was 3.5% -> training
  helps) | full-merge 25/172 | GAPFILL 32/172 = 18.6% (BEST, beats Qwen-only +1.2)
=> gapfill(Qwen + trained-TRM-on-blanks) is our validated edge. Stronger TRM ->
   better. select_two deterministic tie-break in place.

SUBMISSION #2 (tomorrow, quota resets): fork lb3389 (submission #1 = NVARC Qwen
repro), add TRM arm + tools.make_submission --trm-mode gapfill. Plan in
kaggle/notebook_cells.md. Expected: baseline repro + small ensemble gain.

---

## STATUS 2026-09-12 — SUBMISSION #1 ERRORED (no score); fix identified

56164204 -> SubmissionStatus.ERROR after ~17h. Kernel = eeshsaxena/
arc-agi2-nvarc-repro (lb3389/arc-agi2-lb33-89-minimal-perfpatch.ipynb), SINGLE
NvidiaL4, 9-cell minimal repro. Had global_end_time=12h-10min but writes
submission.json ONLY at the end -> timeout/crash before final decode => ERROR/0.

ROOT-CAUSE FIX (in kaggle/notebook_cells.md): write submission.json
INCREMENTALLY via tools.make_submission after each puzzle (make_submission fills
undone tests with defaults => always a complete, scoreable file on disk). PLUS
use 4xL4 (single L4 was ~4x too slow) + keep per-puzzle 1200s + global gate.

QUOTA: 0 today (used on #1). Resubmit TOMORROW with the robust notebook.
Local pipeline unchanged/validated: Qwen 17.4% / gapfill+TRM-500 18.6% (eval2,
16GB lower bounds). make_submission gapfill is the packaging.

---

## STATUS 2026-09-12 — v2 RESUBMITTED with flush fix (validated)

v1 (56164204) = ERROR (timeout, submission written only at end).
v2 (56179362) = PENDING, submitted with the incremental-flush fix.

FIX VALIDATED in the v2 commit log: "[flush] wrote submission.json (120 tasks)"
appears repeatedly; "[Rank 2] ... done!" @17GB/worker confirms it runs on 4xL4
(4 workers), NOT single L4. So a timeout can no longer -> ERROR; the last flush
leaves a complete scoreable submission.json.

Fix location: kaggle/lb3389/...perfpatch.ipynb cell 6 (starter.py): non-blocking
mp.spawn(join=False) + flush_submission() loop every 120s (defensive dump load +
completeness fill). Arm code (cells 3-5) untouched. Config: r=256, max_seq 8192,
4xL4, 1200s/puzzle, global_end_time=12h-10min.

Quota 0 today. Watch: kaggle competitions submissions arc-prize-2026-arc-agi-2.
Expect a real publicScore this time (~30-33 if enough puzzles finish in 12h;
partial otherwise). v2 is the current best submittable.

---

## STATUS 2026-09-13 — TRM-500 done; best ensemble = 18.6%; v2 still scoring

TRM-500 (aug-32, 500ep) DONE -> scratch-trm/eval32_ep500/evaluator_ARC_step_10462/
votes.json. Stronger than TRM-100 (alone 11/172 vs 6).
LOCAL eval2 ensemble progression (gapfill, /172, 16GB lower bounds):
  Qwen only        30/172 = 17.4%
  + TRM-100 gapfill 31/172 = 18.0%
  + TRM-500 gapfill 32/172 = 18.6%  <- BEST. sub file: scratch-qwen/sub_trm500.json
Stronger TRM helps modestly (+1.2% over Qwen-only). On real 4xL4 both arms
stronger -> higher.

SUBMISSIONS: v1 56164204 ERROR (timeout, no incremental write). v2 56179362
(incremental-flush fix, Qwen-only) submitted 09-12 05:41, STILL PENDING >24h
(Kaggle scoring-queue backlog). Awaiting v2 publicScore = our first real number.

NEXT (submission #3, after v2 scores + quota): add TRM-500 arm to the Kaggle
notebook (run TRM eval -> votes.json) + make_submission --trm-mode gapfill. This
is the 18.6% ensemble. Wiring TRM into the notebook is the remaining build.
