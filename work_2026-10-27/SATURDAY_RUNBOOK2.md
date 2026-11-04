# Saturday 10-31 runbook 2: one command

Written 2026-10-28 ~05:30 UTC. It supersedes the HANDOFF "SATURDAY 10-31 RESET RUNBOOK" and GOLD2_PLAN 2.2 where they differ. Its rules come from GOLD2_PLAN 5.1 / 5.4, SATURDAY_BUILDS.md 3.3, FORGE_PLAN 3 (G-H) and X1TK_PREREG.md. Nothing in this file has been pushed or submitted.

## 0. The one command

```
python work_2026-10-27/saturday_go.py go                # safe to re-run at any time; never submits
```

- **What `go` does:**
  1. Reads `kaggle kernels status` for every running kernel.
  2. Pulls every finished kernel into `work_2026-10-27/sat_out/<name>/` and runs its readout.
  3. Pushes the next wave-1 kernels into the free GPU slots. It first runs the preflight if the last PASS is older than 3 h.
  4. Prints the decision table, with the exact `submit_poller.sh` command for Eesh to approve.
- **How to run it:**
  - Run it every 30-60 min, by hand or from a session.
  - It never sleeps and never loops.
  - Every step is recorded in `work_2026-10-27/saturday_state.json`.
  - **After a session restart:** run `python work_2026-10-27/saturday_go.py status`, then `go`.
- **Plain `go` also pushes the wave-2 kernels that the decision asks for** (since 10-28): the TB-off build on the S1 path, and the T 1.0 twin after X1TK GO. They go first, before the rest of wave 1.
  - Why: the session crons run plain `go`. The 10-28 timeline simulation showed that without this, the noTB fallback and the twin were never pushed, so the both-TB-only branch had no S1 at all and the twin never reached S2.
  - `go --no-auto-wave2` restores the old behaviour: a slot is kept free for each, and you push it with `push 2 --only NAME`. `--auto-wave2` is still accepted; it is now the default.

Other subcommands:

| Command | What it does |
|---|---|
| `preflight` | Runs `inputs_check.py`, `make_saturday_builds.py --check-only`, a kaggle CLI auth check (it reads hybrid-v4b's status; no secret is printed) and a push-dir check per kernel, then lists what will be pushed. |
| `push 1` | Wave 1, in priority order, into the free slots. |
| `push 2 --only NAME` | One wave-2 build, on demand only. |
| `push 1 --repush NAME` | A new version of a kernel, after an infra failure or a MISSING output. |
| `status [--all]` | Status of every pushed kernel, with expected landing times. `--all` also asks Kaggle about kernels this state never pushed, which helps after a lost state file. |
| `pull NAME\|all [--no-download]` | Downloads the output, then runs the readouts. `--no-download` reruns the readouts only. |
| `decide [--subs-csv F]` | Prints the S1/S2/S3 table, the provisional picks and the command to approve. It makes a read-only `kaggle competitions submissions` listing. |

- Every subcommand takes `--dry-run`: it prints each command it would run and writes nothing.
- Tests: `v8_tests/test_saturday_go.py`, item (o) of `run_all_v8.py`. It runs against the fake CLI `v8_tests/fake_kaggle.py`: 73 checks, ALL PASS (about 30-50 s; 10-28 review: + the NO_SESSION state, the speed rule (c), the twin push while S1 scores; 10-28 timeline: + the scope rules of 4.4; 10-28/10-30 final review: + row 2 before row 3, a CLI notice line before the CSV header). `t_speed_check.py --selftest` is item (p), the X1-T-K kernel mock item (q), and `v8_tests/test_saturday_go_pull.py` item (r): 10 checks (a push line without a version number, a download that fails part way, `pull --force` on an unfinished run).
- **Timeline simulation:** `v8_tests/test_saturday_timeline.py`, item (s), about 10 min.
  - It runs `go` on the session crons' real clock, Sat 00:07 UTC to Mon 22:43 UTC, against the fake CLI's timeline mode (queued / running / complete by the clock, the concurrency limit, quota billing).
  - A simulated `submit_poller.sh` "runs" every APPROVAL line, as the cron prompt says.
  - 16 branches, checked against an independent oracle of the 10-28 rules: 1/day, max 3, never while pending, own G-C, S1 chain + cutoff, S2/S3, no stale poller, no double push, quota, S3 by Mon 23:59, the picks.
- A real read-only preflight on 10-28 05:24 UTC gave PASS:
  - inputs_check ALL PASS;
  - builds check ALL PASS;
  - auth OK;
  - all wave-1 dirs ready except X1-T-K, which was not built yet.
- A second real read-only preflight on 10-28 09:28 UTC (scratch state file, review): PASS, all ten push dirs ready, X1-T-K included (x1t_kaggle/push, x1tk.py f85afa2d, build_kernel.py --check CHECK OK). `status --all` read arc-rows8-bench as NO_SESSION and the other nine slugs as not created.

## 1. What gets pushed, in this order

The build dirs are push-ready as they are: each has its own slug in kernel-metadata.json, and its code_file is the notebook. So a push is `kaggle kernels push -p <dir>`.
- There is no copy into hybrid_nb_b. HANDOFF step 1(b) is superseded (SATURDAY_BUILDS section 2).
- Before every push the driver checks:
  - the notebook sha against the pinned prefix and against saturday_builds.json;
  - kernel-metadata: id, sources, image pin, NvidiaL4, private, GPU, no internet;
  - the rows8 bench script against its reviewed sha, 1476e1d0.

| Wave / priority | Name | Kernel | Push dir | Gate (readout, automatic in `pull`) | Wall, idle queue | Quota h |
|---|---|---|---|---|---|---|
| 1.1 | v73 (K2) | eeshsaxena/arc-agi2-hybrid-v73 | v73_build (1b27e0a2) | G-C: `v8_commit_readout.py --mode off --expect-route-order r1 --inline-commit` | ~2 h | 3.0 |
| 1.2 | v74 (K4) | eeshsaxena/arc-agi2-hybrid-v74 | v74_build (50db52a2) | G-C as v73 + `rows8_commit_check.py` | ~2 h | 3.0 |
| 1.3 | rows8 (K1) | eeshsaxena/arc-rows8-bench | forge/nvarc-stage/kaggle_bench | G-R: `rows8_readout.py` (+ booking +0.45 / +0.25) | ~1.7 h | 2.8 |
| 1.4 | x1t (X1-T-K) | eeshsaxena/arc-x1t-temp | x1t_kaggle/push (the driver requires `build_kernel.py --check` = CHECK OK) | `x1t_kaggle/x1tk_readout.py`, last line `X1TK VERDICT: GO\|NO-GO\|INVALID` | ~5.7-5.9 h (AB arms, 18 clients) | ~11.4-11.9 |
| 2 | v73notb, v74notb | -v73notb, -v74notb | v73notb_build (b84bb254), v74notb_build (45768f38) | G-C without `--inline-commit` (+ rows8 check for v74notb) | ~2 h | 3.0 each |
| 2 | v73t, v74t, v73notb_t, v74notb_t | -v73t, -v74t, -v73notbt, -v74notbt | the *_t_build dirs (QWEN_TEMP=1.0) | the base build's G-C + its log must say `QWEN_TEMP: temperature 1.0` | ~2 h | 3.0 each |

- **The x1t estimate** comes from the X1-T-K agent's model, `x1t_kaggle/x1tk_walltime_output.txt` (X1TK_PREREG.md, "Wall time and quota").
- **The QWEN_TEMP line check** is the driver's own. A non-T build must log no QWEN_TEMP line, and a T build must log 1.0. Otherwise the verdict is FAIL: the commit could not certify the temperature.
- **G-C verdicts:**
  - PASS;
  - TB_ONLY: every FAIL line is one of TB0-TB5 and the ROWS8 check passes. This is the streamed token_ids failure;
  - FAIL;
  - MISSING: no notebook log was downloaded;
  - READOUT_ERROR.
- **NVARC 1a:** v8_commit_readout PASSes NVARC 1a at >= 3.0, so a luckier NVARC draw is not a failure (SATURDAY_BUILDS 3.1).

## 2. Concurrency: assumed limit 2 GPU sessions

- **Evidence:**
  - Forum 743927, 10-06: a participant asked Kaggle staff (herbison) to "cut down on per user allowed concurrent session to 1 instead of 2 during Save and Run All (Commit)". That implies the limit is 2.
  - FORUM_UPDATE_2026-10-07 section 8 and FORGE_PLAN 4 ("Kaggle slots A and B (2 concurrent)") record the same.
  - On 10-27 we ran two 4x L4 kernels at once, twice:
    - EXP-T (pushed ~06:15, result 08:25) with EXP-F v1 (pushed 07:10);
    - EXP-F v2 (~09:00 to 09:53) with EXP-P (pushed ~09:45).
  - Three at once was never tried.
  - The Gemma 4 comp shares the per-user pool, but its submissions are zip files scored by the host, not commits from our account.
- **What the driver does:**
  - It fills only `2 - (kernels it knows are queued or running)` slots.
  - A third push is not attempted. `push 1 --max-active 3` tests whether 3 work.
  - A refused push (concurrency, quota or any error) is recorded and the wave stops there. Re-run later; nothing retries in a loop.
- **[U]:**
  - whether a submission's scoring run occupies one of the 2 slots (assumed not);
  - the exact text of Kaggle's concurrency refusal (matched broadly).

## 3. Timeline from the reset (R)

- **When R is:**
  - Eesh's "67 h" at 04:48 UTC 10-28 puts R at about **Fri 23:48 UTC = Sat 05:18 IST**.
  - The plan assumes Sat 00:00 UTC (05:30 IST).
  - The driver refuses to push before Fri 23:00 UTC; `--ignore-reset-time` overrides that.
  - Run `preflight` on Friday evening IST, and again right at R (`go` does it).
- **Typical times:** EXP-T's ~2 h 10 min from push to result (10-27).
- **Pessimistic times:** add the 7-17 h 4x L4 commit queue of the 10-07 week to every kernel.

| R + | UTC / IST (R = Sat 00:00 UTC) | Event | `go` does | Eesh |
|---|---|---|---|---|
| 0:00 | Sat 00:00 / 05:30 | reset | preflight, push v73 + v74 (both slots) | nothing (the pushes are pre-approved by 5(a)) |
| ~2:00 (pess. 9-19 h) | Sat 02:00 / 07:30 | v73, v74 land | pull both, G-C; push rows8 + x1t (or rows8 + the noTB build if TB_ONLY and v7.3 is out too, section 6) | |
| ~3:45 (pess. 18-38 h) | Sat 03:45 / 09:15 | rows8 lands | G-R; decide prints S1 and the command | **approve S1** (section 5(b)) |
| ~4:00 | Sat 04:00 / 09:30 | S1 submitted by the poller (1/day UTC: Saturday's slot) | | |
| ~8:00 (pess. 22-42 h) | Sat 08:00 / 13:30 | x1t lands: X1TK verdict | on GO: decide asks for the T twin of S1's config (push 2) | **approve the twin push** (5(c)) unless pre-approved |
| ~10:00 | Sat 10:00 / 15:30 | twin G-C lands | twin PASS and `T SPEED: PASS` (4.3): the next slot uses it | |
| S1 + 14-18 h | Sat 18:00-22:00 / Sat 23:30-Sun 03:30 | S1 lands: G-H (public >= 31.0) | decide prints S2 | **approve S2** (5(d)); the poller submits at Sun 00:00 UTC (05:30 IST) at the earliest |
| S2 + 14-18 h | Sun 14:00-18:00 / 19:30-23:30 | S2 lands | decide prints S3 and the provisional picks | **set provisional picks** in the UI (section 7) |
| Mon 00:00 | Mon 00:00 / 05:30 | S3 submitted (poller) | | approved in advance (5(e)) |
| S3 + 14-18 h | Mon 14:00-18:00 / 19:30-23:30 | S3 lands (P about 0.26 by 17:00 UTC) | decide re-ranks the picks | swap S3 in only if healthy and landed before his bedtime |
| deadline | Mon 23:59 / Tue 05:29 | | | |

**In the pessimistic queue:**
- S1 slips to Sat afternoon or evening UTC (S1 cutoff, 4.2).
- S2 then lands Monday.
- S3 likely misses.
- The picks then come from S1, S2 and the version 7 draws.

## 4. Decision tree (pre-registered; `decide` prints it)

### 4.1 S1

The first matching row wins, in this order:

| Row | Condition | S1 |
|---|---|---|
| 1 | G-R PASS and v7.4's own G-C PASS | **v7.4** |
| 2 | otherwise (G-R FAIL, or v7.4's G-C FAIL or TB_ONLY): v7.3's G-C PASS | **v7.3** |
| 3 | v7.3 out, G-R PASS, v7.4's G-C fails only on TB0-TB5, v7.4-noTB's own G-C PASS (`go` pushes it: `push 2 --only v74notb`) | **v7.4-noTB** |
| 4 | v7.3's G-C fails only on TB0-TB5, v7.3-noTB's own G-C PASS (`push 2 --only v73notb`) | **v7.3-noTB** |
| none | | no pre-registered S1: ask Eesh. decide names each gate; a noTB build is pre-registered (and pushed) only after a TB_ONLY G-C. The version 7 draws stay the picks |

- While a stronger row is still pending, decide prints `WAIT`. It also names the ready fallback and the action that unblocks it (push / pull / wait).
- **Eesh approved this on 10-28** as "S1 = v7.4 if G-R and its own G-C pass, else v7.3, else noTB". Since the 10-28 final review the driver checks the rows in exactly that order (1, 2, 3, 4).
  - SATURDAY_BUILDS 3.3 had row 3 before row 2: v7.4 failing ONLY on TB0-TB5 with G-R PASS and v7.3 PASS gave v7.4-noTB. It now gives v7.3 at once, as the approved wording reads.
  - The two are worth about the same (EV +0.53 vs +0.55). v7.3 is the one whose own Kaggle G-C showed TB working, it needs no extra commit (3 quota h, ~2 h), and a cron no longer has to ask in that branch.
- **ENGINE_DEATH (TB6) is a FAIL, not TB_ONLY** (pre-registered; FIXTURES m09). If both TB builds die, no row passes and decide asks Eesh; its message then says the noTB build is the likely fix (`push 2 --only v73notb`).
- **4.2, APPROVED 10-28 (rule 1):** the S1 cutoff.
  - If the stronger row is still pending at T0 + 9 h (T0 = the first push), S1 takes the best row that has passed.
  - Reason, from critic c1: S1 at ~09:00 UTC costs 0.09-0.16 on S3, more than v7.4's central +0.08 over v7.3.
  - It is coded as `S1_CUTOFF_H = 9` in saturday_go.py. Set it to a large number to switch it off.

### 4.3 Temperature (X1-T-K)

- **X1TK GO:**
  - the T 1.0 twin of the chosen config (v74 -> v74t, v74notb -> v74notb_t, v73 -> v73t, v73notb -> v73notb_t) is pushed (while S1 scores, if S1 is already in);
  - **S2 uses it if, by S2, the twin's own G-C and the speed rule have passed** (rule 2, approved 10-28).
  - S1 is never a T twin, even when everything is in early.
  - A twin that passes only after S2 is not used: S3 stays a further draw of the leader. decide notes it; using it then is Eesh's call.
- **Speed rule (c) (pre-registered 2026-10-28 ~09:40 UTC, before any result; X1TK_PREREG.md "Speed rule"):**
  - Why: T 1.0 lowers MTP acceptance. EXP-T's Kaggle server log at T 0.6 shows a mean acceptance length of 2.540 at 299 tok/s, and the fresh-levers model predicts 2.26-2.42 at T 1.0 (4-11 % fewer tok/s). X1-T-K's rho counts tokens only.
  - Rule: a T build replaces its twin only if X1TK GO, its own G-C PASS, and **speed-adjusted rho = X1-T-K rho x Q >= 1.10**.
  - Q = the T build's commit run / its T 0.6 twin's commit run: Qwen decode tok/s at matched concurrency from vllm_server.log, or the MTP mean acceptance length if tok/s is not comparable. Neither measurable: INVALID, and the twin stays at T 0.6.
  - `decide` runs `v8_tests/t_speed_check.py` on the two pulled outputs and prints its `T SPEED: PASS|FAIL|INVALID` line. By hand: `python work_2026-10-27/v8_tests/t_speed_check.py sat_out/v74t sat_out/v74 --rho <rho of the X1TK VERDICT line>`.
  - The T build's EV is booked at the speed-adjusted rho: +0.70 x (rho_adj - 1) / 0.25 (section 7).
- **NO-GO, INVALID, READOUT_MISSING, or X1-T-K never ran:** T 0.6 throughout, and no T build is ever submitted.
- **The S1 hold for the twin is OFF:** Eesh's rule 2 (10-28) is "S1 never waits for a T twin". The pre-registered rule applies: S1 at T 0.6, S2 to the twin.

### 4.4 S2 and S3

Eesh's rule 3 (10-28) scopes these: "S2/S3 = further draws of the best healthy config". The crons submit what decide prints, so decide prints a command only inside that scope.
- **S2:** when S1 lands.
  - S1 healthy (G-H: public >= 31.0): S2 = a second draw of S1's config, or its twin per 4.3.
  - S1 unhealthy (< 31.0 or ERROR): **ask Eesh.** No healthy config exists to draw again, so this is outside the scope.
    - decide names this section's fallback: v7.3 (v7.3-noTB if v7.3 was TB-only), or says that S1 was the fallback itself.
    - It prints no command.
- **S3:** at Mon 00:00 UTC, or when S2 lands if that is later.
  - **decide WAITs while S2 is pending.** The leader can change when S2 lands, for example a healthy T twin.
  - S3 = another draw of the leader: the config with the highest offline EV that has a healthy draw. It is never a first T draw (4.3).
  - If the leader is version 7 itself, or there is no healthy draw: ask Eesh.
- **At most 3:** once S1-S3 are in, decide prints no command. A 4th needs Eesh.
- **The command:** `bash work_2026-10-07/hybrid/submit_poller.sh <VERSION> 30 <slug> [DRAW]`.
  - VERSION is the version whose G-C was read.
  - DRAW is added only for a repeat draw.
  - The poller waits until no submission is pending and the UTC day's slot is free.
  - The poller does not check G-H. decide prints S2 only after S1 has landed with G-H read, and S3 only after S2 has landed.
- **When decide prints the APPROVAL line** (10-28 timeline fix): only if the poller would submit at once (nothing pending, today's UTC slot free), or if the choice can no longer change.
  - The choice is fixed at S3 once S2 has landed. At S2 it is fixed with X1TK NO-GO / INVALID, or with GO and the twin's G-C read.
  - Otherwise decide prints `NOT ARMED YET`, and the first `go` after 00:00 UTC re-decides and prints the command.
  - So a poller armed early never carries a stale choice. The cron prompt arms one poller per slot, and the poller re-checks only its tag.
- **If the submissions listing fails,** decide prints no command for that run, because the next slot is unknown.
  - It used to assume "no submission yet". That could re-print S1 for a config that had passed since S1 was chosen, and the simulation shows that becoming an unplanned S2.
- **A dead poller:** the poller logs a line every 20 min. A `submit_poller.log` silent for more than 25 min means it died, for example with the session. The next `go` prints the same command, so arm it again.

## 5. What Eesh approves, and when (IST = UTC + 5:30)

**Friday 10-30, before ~22:00 IST**, conditional OKs in one message:
- (a) Push wave 1 at the reset (Sat ~05:30 IST).
  - This spends quota (section 8), not submissions.
  - Also the wave-2 builds that the tree names: the noTB build on the TB-only branch, and the twin on X1TK GO.
  - Since 10-28 plain `go` pushes them (section 0), because the crons run plain `go`. The approved rules 2 and 3 cannot happen without these G-C runs. `go --no-auto-wave2` holds them back.
- **10-28 ~12:50 UTC: Eesh answered "yes to all three rules"** (memory feedback-arc-conditional-submits):
  - the cutoff (4.2);
  - S1 never waits for a T twin (4.3);
  - S1 by 4.1, S2/S3 = further draws of the best healthy config (4.4).
  - The crons submit what decide prints inside that scope. Anything else is "ask Eesh".
- (b) S1 = whatever row 1-4 of 4.1 gives, submitted with the printed `submit_poller.sh` command.
- (c) The T twin rule of 4.3.
- (d) S2 per 4.4.
- (e) S3 per 4.4.
- (f) The two proposals (4.2 cutoff, 4.3 hold), yes or no.
- (g) Liveness: keep a session alive Sat-Mon, or create the poller as a scheduled task himself. Persistent tasks created by the session were denied as persistence.
- Also ask for the exact countdown in the Kaggle quota bar.

**Saturday:**
- ~09:00-10:00 IST: the S1 command (if (b) was not given).
- ~13:30 IST: the twin push on GO (if (a) did not cover it).

**Sunday evening IST:** set the provisional picks (section 7).

**Monday by his bedtime (~22:30-23:30 IST = 17:00-18:00 UTC):** final picks. The deadline is Tue 05:29 IST.

## 6. Failure branches

| What happens | Driver behaviour | Branch |
|---|---|---|
| G-C fails only on TB0-TB5 (TB off: no streamed token_ids on Kaggle) | verdict TB_ONLY; if v7.3 PASS, S1 = v7.3 at once (4.1 row 2); otherwise decide asks for v74notb (or v73notb) and `go` pushes it first (with `--no-auto-wave2` it only keeps a slot free for it, so x1t waits) | 4.1 rows 3 / 4 |
| G-C FAIL for another reason, or the kernel ERRORs | it is pulled anyway (the log) and read; FAIL | next row of 4.1 |
| G-C fails ONLY on 2a (server up > 600 s; version 7 read 400 s). The 10-30 forum read reports slow dataset IO and slow 4x L4 hosts | FAIL, as pre-registered (2a is version 7's criterion, not TB). If both TB builds hit it, decide says ask Eesh | 10-30 final review: a 2a-only FAIL with everything else PASS is a host-speed signal, not a code defect. Eesh may accept it by hand; the crons never do |
| G-R FAIL | v7.4 is out | row 2 |
| X1-T-K INVALID, NO-GO, readout missing, not built, or never ran | READOUT_MISSING or not_ready is recorded; `pull x1t --no-download` once the readout exists | stay at T 0.6 |
| a T build without its `QWEN_TEMP: temperature 1.0` line | FAIL | the twin is never used |
| a T build passes G-C but `T SPEED:` is FAIL or INVALID | decide says "stay at T 0.6" and prints the T SPEED line | the twin is never used |
| a kernel exists remotely without a session (arc-rows8-bench: the quota-refused push of 10-27 created it; the CLI answers "404 ... GetKernelSessionStatus") | status NO_SESSION; it does not block this state's first push of it, and it takes a slot only once pushed | |
| output MISSING (nothing downloaded) | decide: `pull X` again; if still empty, `push N --repush X` | |
| `kernels output` fails part way (rc != 0; the copy may be partial, e.g. a commit without its submission files would read FAIL) | verdict DOWNLOAD_FAILED, never a decision value (its gate stays PENDING); the next `go` downloads it again (an earlier copy is kept as `<name>.prev*`) | |
| `pull X --force` on a kernel that has not finished (a peek at X1-T-K, say) | verdict PARTIAL, never a decision value; once it is COMPLETE, `go` pulls it again and reads it | |
| push printed "Kernel version successfully pushed" with no number (CLI 2.2.4 when the API sends none) | recorded as pushed, version "?": it takes its slot and is not pushed again. Read the version on the kernel page before approving a submit (`<VERSION?>`) | |
| push refused: concurrency | recorded, the wave stops, NEXT says re-run `push 1` / `go` later | |
| push refused: quota | recorded, the wave stops | before R: wait for the reset; after R: read the quota bar (section 8) |
| the CLI reports invalid sources at push | recorded; `status` flags "INVALID SOURCES" | look at the kernel page; the run will likely fail |
| preflight FAIL (a source vanished, a build changed) | push refuses | read the FAIL lines; INPUTS_CHECK.md section 4; `--skip-preflight` only after that |
| a kernel runs past 2.5x its typical time | `status` flags LATE | look at the kernel page |
| session restart | `status`, then `go`: everything is in saturday_state.json | |
| state file lost | a push first asks Kaggle whether the slug exists. If it does, the kernel is recorded (version "?"), it takes a slot, and it is not pushed again. Read the version on the kernel page before approving a submit (the command then shows `<VERSION?>`) | |
| a draw scores below 31.0 | unhealthy: never picked; after an unhealthy S1, decide says ask Eesh (it names the v7.3 fallback, but prints no command) | 4.4 |
| the submissions listing fails | decide prints no command that run (the next slot is unknown) | re-run `go` |
| a poller died (session restart) | the next `go` prints the same command; `submit_poller.log` silent for > 25 min = dead, arm it again | 4.4 |

## 7. Final picks

- **Two healthy draws** (public >= 31.0), **chosen by offline EV, never by public score.** Ties go to the earlier draw. `decide` prints them every time.
- **Offline EV over version 7:**

| Config | EV |
|---|---|
| version 7 | 0 |
| v7.3-noTB | +0.10 (r1) |
| v7.3 | +0.53 (r1 + TB +0.43) |
| v7.4-noTB | +0.10 + R |
| v7.4 | +0.53 + R |
| T twins | on X1TK GO only: +0.70 x (rho_adj - 1) / 0.25 on top, rho_adj = the speed-adjusted rho of 4.3 (0 without a speed measure) |

- R is G-R's booking, +0.45 or +0.25.
- Version 7 (57592836, 34.72) is a pick only when the leader has a single healthy draw.
- **Set the picks provisionally in the Kaggle UI as soon as two healthy best-config draws exist** (likely Sunday evening IST). Kaggle may auto-pick by public score [U], which would break the rule. Swap S3 in only if it has landed healthy before Eesh's cutoff.

## 8. Quota arithmetic (30 h per week; 4x L4 bills 2x = 15 h of 4x L4 wall)

| Item | Quota h | Running total |
|---|---|---|
| v73 commit | 3.0 | 3.0 |
| v74 commit | 3.0 | 6.0 |
| rows8 bench | 2.1-2.8 | 8.8 |
| X1-T-K (AB, 18 clients, x1tk_walltime) | 11.4-11.9 | **~20.7** |
| one noTB commit (TB-only branch) | 3.0 | 23.7 |
| the twin's G-C (on GO) | 3.0 | 26.7 |
| a second noTB commit, or one repush | 3.0 | 29.7 (the cap) |

- **Order when the quota runs short:**
  1. the S1-path noTB commit;
  2. the twin G-C (GO only);
  3. a repush after an infra failure.
- `push` WARNs when its estimate crosses 30 h. The Kaggle quota bar is the truth.
- A run that hits the cap may be stopped [U].
- Submission scoring does not bill the quota [M: CPMP in 694745, plus the 10-27 arithmetic in GOLD2 5.3].
- If X1-T-K's ~12 h would starve the S1 path (for example two noTB commits plus a repush), push it last. `push 1 --skip x1t` holds it back.

## 9. Files

- `work_2026-10-27/saturday_go.py`: the driver.
- `work_2026-10-27/saturday_state.json`: its state. It is created by the first real command; the tests never touch it.
- `work_2026-10-27/sat_out/<name>/` (downloads) and `sat_out/<name>_readouts/` (readout logs). An earlier download is kept as `<name>.prev*`.
- `work_2026-10-27/v8_tests/test_saturday_go.py`, `test_saturday_go_pull.py`, `test_saturday_timeline.py` (the Sat-Mon simulation) and `fake_kaggle.py` (with its clock-driven timeline mode).
- `work_2026-10-27/v8_tests/t_speed_check.py`: the speed rule (c) of 4.3; `--selftest` on version 7's real commit output.
- `work_2026-10-07/hybrid/submit_poller.sh`: it gained descriptions for the four T slugs. Tags and behaviour are unchanged for every other slug.
