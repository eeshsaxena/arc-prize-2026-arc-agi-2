# ARC-AGI-2 forum / notebooks / LB update (2026-10-27 local, data as of 2026-10-26 19:13 UTC)

Scope: everything new since 2026-10-24 12:00 UTC. Read-only (anonymous internal JSON API + `kaggle kernels list/pull`).
Note the clock: local date is 10-27 but UTC is still **10-26 19:13**, so the 10-26 deadlines below are still open
(~4.8 h left at snapshot time).

Raw data in this folder:
- `raw/arc2_full/` all 115 ARC-AGI-2 topics, fresh JSON (+ `_index.json`, `_getcompetition.json`); `raw/arc2/` same via incremental refresh
- `new_since_1024.txt/.json` every ARC-AGI-2 message (822) flattened; the .txt holds the 29 messages posted since 10-24 00:00 UTC
- `raw/arc3_recent/`, `arc3_new_since_1024.txt` ARC-AGI-3 topics active since 10-24 (same storage incident, host posts)
- `notebooks/` kernel listings (DATE_RUN, SCORE_DESCENDING, keyword searches), `kernels_run_since_1023_table.txt`, 16 pulled notebooks (code only, `.py.txt` renders)
- `lb/lb_compare_2026-10-26.txt` (4 snapshots: 10-23 06:47, 10-23 15:30, 10-24 05:57, 10-26 18:59), `lb/team_mergers_since_1024.txt`
- `scripts/` refresh2.py, refresh3.py, new_msgs.py, list_kernels.py, lb_compare.py, nb2py.py, kapi.py

## 1. Most actionable findings

1. **No new method disclosures anywhere since 10-24.** The ARC-AGI-2 forum had only 10 active topics / 29 new messages,
   all about infra, rules, deleting datasets, recruitment. No harness, prompt, engine, drafter or budget details were
   posted by anyone in the top 150. The 10-23/10-24 harness research (`work_2026-10-24/gold/forum_harness/`) is still
   the latest public information. Mode R has no new public reference design to copy or to fear.

2. **Late-scoring and final-selection mechanics (María Cruz, Kaggle, topic 751292, 10-23 23:39 UTC; still the latest host word):**
   a submission made before 11-02 23:59 UTC keeps queuing and is scored after the deadline; to use a still-pending one as a
   final pick you must tick its selection box **before** the deadline. The private LB appears once all pre-deadline
   submissions have finished. No reruns for the private LB (CPMP and Darren in 752694, 10-26): the run that gives the
   public score also gives the private one, so final picks are fixed outputs.

3. **Turnaround is ~19-21 h again and only one submission may be pending at a time.** Data points: topic 752531
   (amn/nisshokuitsuki #10 "last submission took 21 hours", 10-26 13:43; Jiasheng Yun #97 "19 hours", 10-25; chiefkeith #17:
   the queue backed up again because earlier failed runs are being rerun; it had reached ~48 h at one point).
   With the one-pending limit (host post 747515, 10-08) each submission blocks the next for ~20 h. Submitting just
   after 00:00 UTC keeps a daily cadence: about 7-8 slots are left (10-26 if still unused, then 10-27 to 11-02). The 11-02 one scores after the
   deadline and has to be pre-selected without a score.
   Fact from the LB CSV: our LastSubmissionDate is 10-24 11:33 UTC (v7, scored 34.72), so the 10-25 UTC slot went
   unused, and the 10-26 slot was open until 23:59 UTC (about 4.8 h after the snapshot). Submitting is Eesh's call.

4. **The storage incident is not over, and hosts have said nothing since 10-24 11:50 UTC.**
   - ARC-AGI-2 data points: Trian (#38) got a "Kaggle Error" after ~18 h (57604760, 10-25). Nischay Dhankhar (#48) still got
     0.00 on 57606520 (10-25). Amiteshhhhhhhhh (#26 Flying Pandas) says v7.2 scored 55.97 against 63.06 for the same
     pipeline and blames slow reads (~7 points). Yuhua Ke (#5 rabbithole) had 3 days of Kaggle Error in a row, including
     an identical config (752284). CPMP (#4) found a dataset download archive corrupted at 22 bytes (752876, 10-26).
   - ARC-AGI-3 (same storage): Kaggle Error after 15 h for Richard Csaky (#9) and Grigoriy Zatravkin (#7) on 10-26. A
     185 GB precache took 1,373-1,503 s against 321 s normally (S@i, 10-26). ERRORED_MOUNTING_DATASET on model mounts
     (CPMP 752147).
   - Dustin (Kaggle) on 10-24 cleared "poisoned cache entries" and was rescoring earlier failed runs. He then reported a
     new kind of issue in a different region's cache. Requests for reruns, extra slots or a deadline extension (Harp404 #26, 10-26) have no answer.
   - Mitigations people report: put weights in **Kaggle Models** (NFS mount) rather than Datasets (GCSFUSE), as Dustin
     advised in 751344. Copy to local disk at startup. Use a generous server-start timeout: andy2709's 45-min timeout was
     exceeded when 180 GB loaded slowly. Use keep-alive while loading.
   - Our setup already loads Qwen3.8 from Kaggle Models (`mikedan7/qwen3-8-27b-fp8-official`) and copies it to /tmp
     (v6/v7). The vLLM env comes from a kernel-output source (`eeshsaxena/qwen38-vllm0271-py312`). Worth confirming that
     our server-start wait and the NVARC-only fallback cope with a 30-60 min load and still write submission.json.
     Our v5 and v7 both scored, so we have not been hit so far.

5. **No public notebook scores 34 or more, and none runs Qwen3.8 behind a code harness with a real score.** The ceiling is still
   33.89 (`koushikrudra/failed-in-aimo`, Aug). Of the ~60 notebooks run since 10-23, the best are NVARC forks at 30.6-32.2:
   `evgendvorkin/arc-2-2026-3-4` 32.22, `woguoat/arc2-nvarc-full-cost-sota-triple-pass` 31.94,
   `dalezhong/arc-agi2-nvarc-plus-ckpt` 31.94, `woguoat/arc2-nvarc-trm-evidence` 30.69 (new 10-25),
   `saiprakashnayak/arc2-nvarc-reproduction-lb33-89` 30.56. All use `sorokin/qwen3_4b_grids15_sft139` + TTT. They are
   our NVARC stage, without the Qwen3.8 stage. The only public Qwen3.8 agents are still madarshbb's (KaggleARC #86, 15.69,
   10-09) and russcore's (10.14), both already analysed on 10-23.
   **Herd risk is low but not closed.** `kernelsPublishingDisabledDeadline` = 2026-10-26 23:59 UTC
   (from GetCompetition), so a strong notebook can still be published in the last ~4.8 h. Re-run
   `scripts/list_kernels.py` after 00:00 UTC 10-27 to close this out. A fork wave of a 30-32 notebook only moves the
   bronze/silver lines, which are 2-3 points below us.

6. **Flash-Next prize-eligibility question is open (752709, Darren Amadeus Martin of #3 Domdolus Tolus, 10-26 01:18 UTC, 8 votes).**
   He writes that "Many teams in both competitions" build on Qwen3.8-Flash-Next. This confirms again that Flash-Next is
   common at the top. No host answer yet, and the same question in ARC-AGI-3 (745079) is also unanswered. It affects prize
   eligibility, not Kaggle medals. Our 27B FP8 path is not the subject of the thread.

7. **Grand-prize basis is disputed.** María says the 85% target is judged on the private LB. CPMP says that contradicts
   an ARC Prize tweet. Greg Kamradt has not answered. This does not matter for us.

8. **Kaggle Error and the daily slot are unclear.** CPMP: "After a Kaggle error you don't get a submission anyway" (no
   score). In ARC-AGI-3, Tong Hui Kang says a Kaggle Error usually lets you resubmit the same UTC day. Rabbithole (#5) says
   they could not resubmit. Errors that arrive 13-18 h after submission land in the next UTC day either way. Submitting
   early in the UTC day is the only lever.

## 2. Leaderboard movement (CSV 10-26 18:59 UTC vs 10-24 05:57 vs 10-23 06:47)

| snapshot | teams | gold (rank 16) | silver (5%) | bronze (10%) | rank 50 | rank 100 | rank 150 | #>=34 | #>=40 | #>=50 | ours |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10-23 06:47 | 3,195 | 66.53 | #159 32.64 | #319 31.81 | 43.47 | 34.03 | 32.64 | 101 | 61 | 40 | #436 31.53 |
| 10-24 05:57 | 3,252 | 68.06 | #162 32.64 | #325 31.81 | 45.14 | 34.86 | 32.78 | 109 | 66 | 45 | #105 34.44 |
| 10-26 18:59 | 3,378 | **69.17** | #168 **32.78** | #337 **31.94** | 47.50 | **36.11** | 33.06 | 120 | 71 | 47 | **#111 34.72** |

- We are #111 at 34.72 (tied with T0m0t0m0 W), up 0.28, but we lost 6 places. We are +1.94 above the public silver line
  and +2.78 above bronze. To get back into the top 100 we need more than 36.11 (98-100 are tied at 36.11). Rank 120 is 34.03.
- The 34-50 band grew from 64 to 73 teams (61 on 10-23). [36,38) went from 16 to 24 teams. The 33-34 band grew from 37 to 42.
- Teams in or near our band that jumped since 10-24 (none of them posted a method):
  Laureano Arcanio 37.50 -> 61.25 (#32), Nischay Dhankhar 31.39 -> 49.72 (#48, 77 subs), rxe/albartrose 29.86 -> 47.36 (#51),
  Sajad Goudarzi 37.08 -> 45.42, carbonapi 35.56 -> 43.47, Giovanny Rodriguez 31.53 -> 41.53 (8 subs),
  insuperabilehart 16.67 -> 40.42, Kaz 32.78 -> 37.50, maze 33.61 -> 37.36, Richard Freinschlag 29.17 -> 37.08,
  KaggleARC 34.86 -> 36.94, usernam 30.97 -> 36.25, Jiasheng Yun 30.97 -> 36.25, Giba 34.44 -> 36.11,
  Igor V 32.78 -> 35.28, thwaitsusa2 32.78 -> 35.14, alexey pavlov 30.14 -> 34.86, T0m0t0m0 W 33.89 -> 34.72.
  New entries straight into the band: Arshjot Khehra 52.50 (1 sub), Adapton/i7p9h9 33.75 (1 sub).
  This is the hybrid/harness wave reaching the 30-40 tier: the move we are trying to make.
- Top: Domdolus Tolus 73.47 -> 82.08 (#3, now above nvbanana). Ravi Teja Chilakala 55.97 -> 74.17 (#9, 12 subs).
  guoqin gu 69.31 -> 72.22. Lashen Learning 59.03 -> 66.53 (6 subs). yuritosci 55.69 -> 65.56. masspeaks 55.83 -> 63.75.
  Tufa 88.06 and Yi-Chia 84.72 are unchanged.
- Team mergers (deadline 10-26 23:59 UTC): "ảc" (#16, 69.17) = andy2709 65.97 + Bao Loc Pham 63.61 + Thanh Hau Nguyen
  54.72 + minhtu. Its "+14.45" is mostly the merger; the real gain is +3.2 over andy2709. Shin & Maciej & Natalia (#23) =
  ARCward + shiiin9. codjjj absorbed "intern" (34.86). Khaotic Sethesis absorbed Chris Deotte. Sam-wiz absorbed 2 teams.
  Mergers in the bands above us free up places, which slightly helps our rank.
- Bronze and silver are crowded by public NVARC forks: 126 teams moved up by at least 1 point to reach 30 or more,
  most of them new at 30.56-32.22. The bronze line is 31.94 and silver 32.78. Team count went from 3,252 to 3,378 and
  entries close 10-26 23:59 UTC, so the line ranks will barely grow from here (about #168 silver, #337 bronze).

## 3. Risky items / incidents

- Storage/queue incident still active (item 4). Hosts silent since 10-24 11:50 UTC; no new rerun or extension policy.
  0.00 early-finish, partial scores (~-7 points) and late "Kaggle Error" (13-18 h) are all being reported up to 10-26.
- Today is the last day for entries, team mergers and notebook publishing (all 2026-10-26 23:59 UTC). Nothing to do for
  us unless a merger is wanted.
- No rule changes. Daily limit 1, 2 final selections, 720 GPU-minutes, `submission.json`, `rerunMaxStaggerMinutes` 10.
- Paper/recruitment noise: cosmorin's "Why #1 is #1" notebook (10-25) is opinion only. It says the 88 comes from a
  training-side data factory and the public NVARC recipe plateaus at ~30. candiceevawilliams' paper notebook is a
  negative result: demonstration-consistency re-ranking of NVARC candidates does not beat S0, and both checkers rate the
  generator's own wrong candidates above the truth. That is one more reason not to use likelihood re-scoring as a selector.
