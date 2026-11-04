# ARC Prize 2026 (ARC-AGI-2): forum and leaderboard update, 2026-10-07

Scope: 85 indexed forum topics up to 2026-10-06, the public LB snapshot of 2026-10-07, public notebook scores fetched 2026-10-07, and code diffs of 6 pulled notebooks. Your last read was 2026-10-03. Claims marked "(unverified)" come only from lower-priority extractions that were not adversarially checked.

---

## 1. Headline

- **Our 30.14 is about average or a bit better for this pipeline. The fork is not weak.**
  - Identical copies of the NVARC perfpatch pipeline score anywhere from about 27 to 33.9 ([742027], [745846], [742271], [733930], `luxluxshan/arc2-nvarc-v1`).
  - Across 234 single-submission teams running stock-length NVARC jobs, the mean is 28.98 with sd 1.65. That puts 30.14 at roughly the 80th percentile of one draw (tracker data, section 4).
  - The 33.89 headline is the stock notebook on a lucky draw. Its own author reruns the same settings and gets 28-29 [733930].
- **No public notebook in the 30-34 band has shown a real mean gain over ours.**
  - LoRA, TTT data, views, DFS thresholds and selection are identical across the family.
  - The current public `koushikrudra/failed-in-aimo` has an add-on that is probably broken. Forking a higher-scoring notebook gets us nothing (section 5).
- **Two of our working beliefs were wrong:**
  - We already decode **16 views, not 2.** `augment(n=2)` gives 8 dihedral transforms x 2 colour permutations. So the staged "eval-aug n>2" knob adds roughly 50% or more decode time, and it breaks the hardcoded batch offsets. Shelve it.
  - adam99's claim that the hidden test set is sized like training was measured on the public placeholder file [724073], [745846]. Keep calibrating on eval2-sized tasks.
- **The cheapest real rank lever is to use every daily slot.**
  - The public LB keeps our best score.
  - About 99 teams are tied at 30.14 ahead of us on the tie-break, so even +1/6 of a task (30.28) passes all of them.
  - Planning with the conservative estimate, about 26 more draws give roughly a 2-in-3 chance of clearing 31, which is about rank #430 or better.
  - This does nothing for the private score.
- **The gap above us comes from a different kind of method.**
  - CPMP: Qwen 3.8 "reshuffled everything" [745787]. Ten teams are above 45.
  - Naive Qwen 3.8 submissions score 8 to 14 [745787], [742796].
  - A hybrid is the only plausible route past about 35, and it would be a multi-day, high-risk build.
- **Prize eligibility doesn't matter at our rank** (public #8 is 48.33), but our stack is clean. The sorokin 4B checkpoint is Apache 2.0 and has been fine-tunable since 2026-08-14 [735058].
  - Hard dates: team merger and entry Oct 26, final submission Nov 2, writeup Nov 9 ([740808], checked against the rules page; [743581]).

---

## 2. Leaderboard and field

Snapshot from 2026-10-07: 2539 teams.

| # | Team | Public | Subs | Last sub |
|---|---|---|---|---|
| 1 | Tufa Labs | 83.61 | 46 | 10-06 |
| 2 | rabbithole | 80.56 | 107 | 10-04 |
| 3 | Yi-Chia Chen | 77.22 | 16 | 10-05 |
| 4 | nvbanana (cpmpml, darraghdog) | 76.67 | 136 | 10-05 |
| 5 | ALbert RUehlman | 66.81 | 6 | 10-05 |
| 6 | _hans | 60.42 | 10 | 10-05 |
| 7 | Dawid Kopiczko | 55.00 | 30 | 10-06 |
| 8 | Majkel1337 | 48.33 | 34 | 10-05 |
| 9 | ARC Raiders | 47.22 | 64 | 10-06 |
| 10 | Khaotic Sethesis | 45.83 | 151 | 10-05 |
| 11 | Anil Thomas | 44.31 | 18 | 10-05 |
| 13 | Nguyen | 39.58 | 69 | 10-06 |
| 23 | Team BlackBox (koushikrudra) | 33.89 | 130 | 10-06 |
| 24 | Mithil A Vakde | 33.89 | 45 | 07-06 |
| 25 | Jack Cole | 33.61 | 179 | 10-06 |
| **868** | **Eesh saxena** | **30.14** | 1 | v2 |

**How crowded it is around us**

| Score | Teams above it |
|---|---|
| 50 | 7 |
| 45 | 10 |
| 40 | 11 |
| 35 | 18 |
| 33 | 48 |
| 31 | 427 |
| 30.14 | 768 |

- 1219 teams (48% of the field) sit in the 28-32 band.
- Ranks #769 to #868 are all tied at 30.14 and ordered by submission time, so about 99 tied teams are ahead of us.

**Score units**
- The public LB is 120 tasks, so one task is worth 0.833 points.
- Multi-test tasks give partial credit k/N, so scores move in steps of 0.139 (1/6 of a task) [699858].
- 30.14 = 36 1/6 tasks. Reaching 31 needs about +1.1 tasks (31.04 to 31.11). Reaching 33 needs 39 2/3 tasks (33.06), which is +3.5.

**Movement**
- The top 4 are unchanged from your Oct 3 brief, and so is our rank.
- Ranks #5 to #11 (44 to 67) look like the Qwen 3.8-era movers the forum describes [745787], [746149]. I have no Oct 3 snapshot, so I can't compute per-team changes.
- Heavy resubmitters in the NVARC family level off at 33.6-33.9: Team BlackBox after 130 submissions, Jack Cole after 179. BlackBox has sat at 33.89 since about 06-07 (tracker data via the notebook diff).
- The snapshot file flags "US" rows for SireeshLimbu (#44) and Aneesh (#777). Those are substring matches on "eesh", not our team.

---

## 3. New since Oct 3

- **[745787] Qwen 3.8 token generation speed (10-04 to 10-05).** This is the most important new thread.
  - CPMP: "We got 70+ before Qwen 3.8, and this model reshuffled everything", and he expects the LB to be "hot" for 4 more weeks.
  - Anil Thomas: good results need xhigh effort. He saw a median of about 64K tokens per query, there are about 330 queries, and his rough estimate for a full single pass is about 30.
  - juliencst: a pure Qwen 3.8 submission scored 8.xx.
  - NguyenThanhNhan shared a partial sglang config: FP8 + EAGLE/MTP, and a forced commit to a grid after 49k tokens. He managed 1 pass; his score is only in a screenshot. He thinks a simple harness would solve many more tasks.
  - Public notebook `russcore/arcagi2-qwen38-freeform-direct` exists. Its author warns it may have mistakes, and its 40960-token cap was called too low.
- **[745846] adam99 (-1 votes).**
  - A verbatim fork of our parent scored 28.06 with 128 TTT sequences and 27.22 with 64.
  - A byte-identical public twin shows 31.53, possibly from an earlier version.
  - His test-vs-eval distribution numbers are wrong: they come from the placeholder test file [724073].
- **[746149] Pruning big models (10-06).**
  - dots3 (280B) is impractical: a 68 GB quant is still very slow, and CPMP calls a 280B model unrealistic here.
  - Opinions with low to medium credibility: last week's jump came from tuned Qwen 27B Q4 inference; Tufa uses scaled distillation/SFT; nvbanana is "not doing agentic stuff (at least yet)".
  - Rough requirement: about 700 tok/s to cover about 240 tasks.
- **[746307] (10-06).** Is the Qwen Community License 1.0 (Qwen3.8-Flash-Next) prize-eligible? No answer yet.
- **[743927] Queue jam (09-27 to 10-06).**
  - L4x4 commit waits of 7 to 17 hours.
  - Admin Dustin (10-06): "far more user sessions than we have machines"; a regional dataset-mount outage is in progress (ERRORED_MOUNTING_DATASET after a 13h wait).
  - CPMP's submission did not start. The Gemma 4 competition shares this pool.
- **[689054] (10-01 to 10-06).**
  - Admin: "status code 56" failures came from an attached utility script blocking Jupyter startup.
  - TPUs may be used for training but not for submission.
  - L4x4 uses GPU quota at 2x, which the official overview page confirms.
- **[745922] (10-05).** GPU quota appears to be under-counted. An admin is looking into it, and it may be corrected.
- **[743581] (10-05).** Admin: each team files one Paper Track writeup, covering ARC-2, ARC-3 or both.
- **[740808] (to 10-05).** The Oct 26 merger deadline is confirmed on the official rules page.

---

## 4. Variance and reproducibility

**Evidence that identical code lands in different places**

| Source | Code | Scores |
|---|---|---|
| `luxluxshan/arc2-nvarc-v1` header | identical NVARC notebook, 5 reruns | 29.7, 31.8, 26.9, 32.2, 31.4 (mean ~30.4, sd ~2.2) |
| [742027] DancingLumberjack | byte-identical, 2 runs | 29.86, 30.14 |
| [742271] | copies of Perfpatch V2 / RS V2 | 29.72, 29.31 (authors show 32.22) |
| [745846] adam99 | verbatim mikelou1 fork | 28.06 (twin shows 31.53) |
| [733930] koushikrudra | 33.89 settings | "consistently 28-29" |
| [685142] hongan | jonathanchan upstream | 28.47 three times |
| [743880] | original NVARC vs reproduction | 23.33 vs 32.22; CPMP: "we were unlucky" |
| `mikelou1/...-perfpatch` | our parent | titled 33.89, now shows 32.22 |
| Tracker population [709522] | 234 single-sub teams, 10-12.5h runtime | mean 28.98, sd 1.65, max 32.22 |

**Reconciling the two estimates**
- The tracker population probably includes some modified or broken forks, which pulls it low. lux's 5 reruns are self-reported and may be high.
- The population model holds up well. A best-of-N bootstrap from it matches the observed best scores of teams with 6 to 50 submissions (30.32 vs 30.81, 30.98 vs 31.13, 31.26 vs 31.44). Only teams with 51+ submissions beat it.
- The lux distribution would predict about 34.5 for best-of-20, yet BlackBox and Jack Cole have stalled at 33.6-33.9. That suggests lux-based estimates are optimistic.
- Best guess: a single draw has a mean of about 29.5 to 30.4 and an sd of about 1.6 to 2.2.

**Causes confirmed in our code**
1. `ours.py:889` calls `aug_dataset.augment(seed=hash(bk) % 1024**2)`, where `bk` is a str.
   - PYTHONHASHSEED is never set, and workers start through `mp.spawn`, so every worker on every run gets a new hash salt.
   - That changes the 8 scoring views and reshuffles near-tied `score_kgmon` picks.
   - Zero effect on the mean and a small effect on variance, because the vote count dominates kgmon [742027].
2. bf16 Unsloth / flash-attn TTT is nondeterministic, so the LoRA weights and therefore the candidate pools differ: a correct grid can be in one run's pool and missing from another's [742027]. This is the main source. The poster says SDPA math attention would remove it but does not fit 8k tokens on an L4 [742027].
3. Wall-clock caps: 540 s per DFS call, 1200 s per task decode, global stop at 12h minus 10 min. Plus timing-dependent assignment of tasks to the 4 GPUs. DFS calls were measured at 7 to 129 s, so the 540 s cap rarely binds [742027].
4. Infrastructure speed varies. The same nvbanana notebook once needed about 2 extra hours [738313].

**What this means for us**
- One public score cannot detect a change smaller than about 3 to 4 points. Testing NVARC tweaks on the LB would take roughly 40 draws per arm to see +1 point, and we get 1 slot per day. Decide changes offline.
- Reruns are a public-LB-only lottery. Using the conservative population numbers, per draw:
  - P(beats 30.14) is about 20%
  - P(reaches 31 or more) is about 4.3%
  - P(reaches 32 or more) is about 0.4%
- Over about 26 remaining slots that gives roughly 68% for at least one draw of 31 or more, and about 10% for 32 or more.
- The private score is on 120 different tasks and is read from the same runs with no rerun [740422], so public luck does not carry over.
- **Next submission:** resubmit v2 as committed; no new commit is needed. Switch to the v3 robustness bundle (section 9) once its 4-task commit passes. Don't touch seeds.
  - Determinism fixes (crc32, PYTHONHASHSEED=0) neither raise the mean nor make LB A/B readable while TTT stays nondeterministic. Use them only in offline harnesses.
- **Final 2 picks:** choose by expected value (best offline evidence, completed under 12h), not by the luckiest public draw [740422].

---

## 5. What the top public notebooks change versus ours

**Shared by every notebook in the family**

| Setting | Value |
|---|---|
| Model | `sorokin/qwen3_4b_grids15_sft139` |
| LoRA | r=256, alpha 32, rslora, all projections plus embed_tokens and lm_head; lr 5e-5 cosine, 1 epoch, bs1, seed 42 |
| TTT data | `augment(n=16)` = 128 sequences at 8192 tokens |
| Eval views | `augment(n=2)` = 16 views, in 4 batches of 4 |
| DFS | p >= 0.2; 540 s per DFS call, 1200 s per-task decode cap, global 12h-10min |
| Workers | 4, one per L4, alphabetical queue |
| Selection | `score_kgmon` top-2 |

**Per notebook**

| Notebook | Public | Differs from ours | Verdict |
|---|---|---|---|
| `koushikrudra/failed-in-aimo` | 33.89 | The scoring version is scriptVersionId 312063593 (2026-04-16, 964 lines, the same length as the stock repro `yiheng/reproduce-nvarc-2025-results` at 30.97). The pull of that exact version returned 403, so "stock" is inferred. The current public version (2117 lines) adds a "Leg C" Qwen2.5-Coder-7B induction pre-pass with a 1h budget, but the coder model is not attached. `resolve_model_path()` would probably load the grids model as the coder and burn up to 1h. It also uses the legacy model path, and its merge step demotes base attempt_1. | Do not fork. Likely negative EV. |
| `mikelou1/arc-agi2-lb33-89-minimal-perfpatch` (parent) | 32.22 | Baseline plus an algebraically identical GPU logsumexp/gather perfpatch, with use_cache=False. Byte-identical copies score 31.81, 31.53 and 31.39; adam99's fork scored 28.06. | Same code as ours. |
| ours `eeshsaxena/arc-agi2-nvarc-repro` | 30.14 | Parent plus a non-blocking spawn and a submission.json flush every 120 s. Runtime was 645 min against a population median of 650, so the flush costs nothing measurable. | Already the safest version. |
| `chiakazirim/learned-from-aimo` | 32.22 | Adds an "AIF" object heuristic. Its beam_score penalty does nothing under kgmon. Its fast path skips the LLM on "perfectly solved" translation tasks, which risks those tasks. Task cap raised to 1800 s. | No gain; small risk. |
| `luxluxshan/arc2-nvarc-v1` | 32.22 | A real restructure: PYTHONHASHSEED=0, crc32 seed, worker retries, cheap-first queue. Pass A runs at half cost (64 sequences, 8 views, 800 s cap), then a catch-up pass, then an independent pass B (seeds 137/17/29) at half cost. Candidates are pooled under kgmon with pass A's top pick forced in. | Cleanest template to port. Mean gain unproven: 32.22 is inside the noise band. |
| `ghazarosbarseghyan91/fork-of-nvarc-plus-adaptive` | 31.81 | lux base, plus a phase 2 on "starved" outputs (24 views, min_prob 0.1), plus a Qwen3.8-27B-fp8 voter loaded from a third-party repack with an unclear license. Its own notes say an extra 7B scored 27.64 and an MCTS fork 28.06, and that its 31.81 is a plain mikelou1 copy. | Ideas only. Do not copy the Qwen phase: it runs with thinking off in 4-bit. |

The notebook-diff verdict also says the hidden test set "looks like the TRAINING split". Ignore that part. It rests on adam99's numbers, and those were shown to describe the placeholder test file:
- The first public test task, 13713586, is in training2.
- Recomputed training2 stats match adam99's "test" row exactly.
- The file is about 4.2 KB per task, like training, not about 8.2 KB like eval [724073], [745846].

Runtime agrees: a stock full run takes about 10 to 10.75 h ([738313]; our 645 min [709522]). That fits eval-sized tasks.

---

## 6. Technique intel from credible sources

**CPMP (NVARC 2025 winner, nvbanana, #4)**
- Compute is the main limit. They optimised inference to produce as many candidates as possible [684857].
- 2025 numbers, from memory: 30.5% pass@2 vs about 40% pass@10 on public eval, i.e. "our scorer algorithm missed 10%" [697859].
- 30% eval became 27% public LB for the Qwen pipeline. TRM went from 22% to 10.83% [697859].
- Simple tweaks to their 2025 solution won't win this year [685142], [691081]. The #2 team moved "beyond knob fitting" [724647].
- They were at 70+ before Qwen 3.8, which "reshuffled everything" [745787].
- Their runs average 10 h, with a maximum of 10h30 [738313].
- In June they were at about 46% with "the same code as previous N submissions, with new model weights" [704408] (unverified). This suggests better weights were their early lever.
- Other recursive models did no better than TRM [729743]. They will disclose nothing before the deadline [741315], [724647].

**Others**
- Adarsh [729743] reports that these did not move the LB: NLL thresholds and selection variants. These did help speed: largest-first queueing and TTFT early stopping. Second-seed decoding rounds, leftover-time decoding and a TRM ensemble also gave nothing (about 1-2 tasks unique to TRM; TRM alone about 10 on the LB) (unverified detail).
  - His deterministic harness is `madarshbb/reproduce-nvarc-2025-results` (batch_invariant_ops plus cached adapters). It is slow.
- Adarsh [733930]: NVARC is near-optimised, and 33 needs lucky seeds. Ravindra [733930]: extra SFT on data that is too easy does not help hard tasks. That matches our continued-SFT dead end.
- **Pure LLM approaches score badly:**
  - juliencst, pure Qwen 3.8: 8.xx [745787]
  - Gladstone025, agent: 13.75 [742796]
  - Two 35B MoE models: 0/64 on eval [732723] (unverified)
- **Published arcprize.org results for Qwen3.8-27B** (checked during verification of [745787]): xhigh 42.4% ($0.4469/task, about 65K tokens per query); low 22.8%; medium 13.2% (hurt by a chat-template quirk); thinking off 1.5%. Never use medium.
- **Agents:**
  - cm391 inferred the tool schema of nvidia/Nemotron-SFT-ARC-AGI-v1 (arc-python-executor, commit, augmenter) and guesses about a 14B model with no TTT [724647]. Speculation.
  - TheDivine Aurora says nvbanana is not agentic yet [746149] (medium credibility).
  - So our prior that "top teams use code agents" is unconfirmed, at least for #4.
- **Queue order:**
  - Largest-first gives better load balance. Cheap-first is better when the deadline binds, because the losses then fall on heavy tasks with low solve rates.
  - Neither changes the score on runs that finish early, which ours did (645 of 710 min). Cheap-first wins as insurance.
- **2B sibling:** `sorokin/qwen3_2b_grids15_sft141` has been fine-tunable since 08-25 [735058]. No LB number exists for it. It is a possible second candidate source, unproven.
- **Not worth our time:**
  - DSL or rule solvers (0% on eval) [734018], [691202]
  - dots3 / 280B models [746149]
  - TOPAS claims [695556]
  - the downvoted "invariant wall" posts [741314], [741315]

---

## 7. Rules and licensing risks to prize eligibility

**Facts**
- **Submissions:** 1 per day. The host declined to raise it [694745], [704079], [689254].
- **Scoring:**
  - Each submission is scored on 240 hidden tasks: 120 public (semi-private, the same set as the arcprize.org verified board and as 2025) and 120 private.
  - At the end you select 2 submissions; their private scores are read with no rerun, and the better one counts [699858], [740422], [685142], [743880].
- **Dates** (official pages, checked under [740808]):
  - Entry and team merger: Oct 26, 23:59 UTC
  - Final submission: Nov 2
  - Paper Track: Nov 9
  - Winners: Dec 4
  - Maximum team size is 5. We are entered in ARC-AGI-2, not in the Paper Track competition.
- **Prizes:**
  - Progress prizes for 1st to 8th: $75k / 50k / 40k / 35k / 25k / 20k / 15k / 15k.
  - $275k Grand/Innovation prize to the best writeup, judged on 6 criteria including Accuracy (LB).
  - $150k bonus for 85%+. CPMP says that threshold applies to the private set [742796].
  - Paper Track: $50k / 20k / 5k, plus up to $375k for papers scoring above 4.5/5 [684662], [740808].
  - Public #8 is currently 48.33.
- **Release license:**
  - Kaggle's winner license is CC BY 4.0. An admin said code may be CC BY 4.0, MIT or CC0 [743581]. arcprize.org asks for CC0 or MIT-0.
  - Artifacts must be published within 7 days of Nov 2 and attached to the team's single Paper Track writeup [743581].
- **OSAID (Section 2.5.a) vs the carve-out for "pretrained models with an incompatible license":** unresolved, with no organizer reply [740268]. It affects every Qwen-based team equally, and NVARC won 2025 on Qwen3-4B.
- **Our components:**
  - `sorokin/qwen3_4b_grids15_sft139` v1: Apache 2.0, fineTunable=true since 2026-08-14 (checked 10-07 with the read-only Kaggle CLI). Our v2 came after that date [735058]. The Qwen3-4B base is Apache 2.0.
  - `sorokin/pip-install-unsloth-flash-patch`: unsloth (Apache-2.0), flash_attn wheels (BSD-3), unsloth_zoo (believed LGPL-3.0, unverified).
  - The parent notebook is public Kaggle code. Apache 2.0 is believed to be the default; confirm on the page.
- **Qwen 3.8:**
  - Qwen3.8-27B is Apache 2.0 on Hugging Face (checked).
  - Flash-Next is claimed to be under the Qwen Community License 1.0, which is not OSI-approved. The eligibility question is unanswered [746307].
  - The 27B FP8 repack used in the adaptive notebook is third-party with an unclear license.
- **Other rules:**
  - AI coding assistants are allowed during development [701528].
  - No private sharing of code or data outside the team, and Discord is not an approved place to share code [684441].
  - Training off Kaggle is allowed (CPMP, unofficial) [685621].
  - Frontier/API LLMs may not be used at inference [690497].
- **Not yet checked:** the licenses of the Nemotron ARC datasets.

**What we must do**
1. Spend no submission slots on licensing.
2. Write a LICENSES/NOTICE file listing each component above with its license and Kaggle version ID, crediting sorokin/NVARC and mikelou1/koushikrudra.
3. Only if we reach prize range, after Nov 2: license our own code as CC BY 4.0 plus MIT-0 (or CC0); keep Apache notices on inherited code; make the notebook public; Eesh joins the Paper Track himself and files one writeup by Nov 9.
4. Before adopting any new model or dataset, check two things: its license and its Kaggle fineTunable flag. Prefer Qwen3.8-27B (Apache) over Flash-Next. Do not use the adaptive notebook's repack.
5. Do not publish our notebook before the deadline. There is no benefit.

---

## 8. Infra and runtime notes

- **Queue:**
  - L4x4 commits wait 7 to 17 hours. Submissions may queue too (CPMP's did not start) [743927].
  - The Gemma 4 competition, where we also submit, shares the pool and our per-user quota and concurrency (reportedly 2 concurrent commits) [743927].
  - Expect results 1 to 2 days after submitting.
- **Dataset-mount outage on 10-06:** a job hit ERRORED_MOUNTING_DATASET after a 13h wait [743927]. If a run fails early, check for this and resubmit.
- **Quota:**
  - L4x4 uses quota at 2x, so the 30 h/week covers about 15 h of L4x4 [689054], [696364].
  - Submission runs do not count toward quota [694745].
  - The current under-counting may be corrected [745922].
- **Our runtime:**
  - v2 took 645 min on the tracker. The tracker is accurate to about ±30 min and includes queue/poll lag [709522].
  - Runs of this family cluster at 630 to 660 min. Runs that hit the deadline cluster at 705 to 735 min.
  - Our internal stop is 12h minus 10 min, which is a thin margin if infra slows by about 2 h, as happened once to CPMP [738313].
- **The flush does not cover a 12h hard kill.** Kaggle very likely fails an overrunning notebook regardless of what submission.json contains. Our Gemma notes record the same behaviour, but this is not verified for this competition. The flush protects against crashes in our own code only.
- **Possible exit hang** (from reading the code, untested): after the main loop, non-daemon `mp.spawn` workers are joined at interpreter exit. A worker stuck in `trainer.train()` or a CUDA hang would block exit until the 12h kill.
- **Odd failures:**
  - Kaggle system errors: the daily slot was refunded and an unchanged resubmit succeeded [738313].
  - A fast "silent 0" scored normally the next day [704408] (unverified).
  - A consistent 0 means a real bug [704408].
- **Setup gotchas:**
  - Accelerators are switched off automatically, so save before submitting [697859]. Our CLI `kernel-metadata.json` pins `machine_shape: NvidiaL4`.
  - The visible logs come from the commit run, not the hidden-set run [697859].
  - Status code 56 comes from heavy utility scripts [689054], [699675].
  - Forks may drop attached inputs (fixed in July) [724231].
  - Large files under /kaggle/working can mark a finished run as ERROR [732723] (unverified).
  - CLI submission sometimes returns 403 [697831] (unverified).
- **V100 limits:** no bf16 tensor cores, no FlashAttention-2, no FP8. It cannot time L4 runs or reproduce candidate pools. Use it for logic smoke tests and CPU re-ranking on dumps only.

---

## 9. Ranked action list

| # | Action | Expected public impact | Effort | Risk | V100 or Kaggle |
|---|---|---|---|---|---|
| 1 | **Use every daily slot, starting now.** Submit just after 00:00 UTC. Use the committed v2 now, then v3 once it passes. Keep a ledger: version, change, submit time, score. | P(improve) about 20% per draw (conservative). About 26 draws give roughly 68% odds of reaching 31 or more (about rank #430 or better) and about 10% of 32 or more. Even 30.28 passes about 99 tied teams. No private gain. | 5 min per day | None to our best score; no quota cost | Kaggle only |
| 2 | **v3 robustness bundle** (no change to the mean): (a) after the main loop, kill live workers, flush, `os._exit(0)`; (b) atomic dump writes (tmp file plus `os.replace`), try/except in `load_decoded_results`, and cell 8 falls back to the flushed file; (c) end margin from 10 to 25 min; (d) cheap-first queue using lux's `estimated_work`; (e) flush every 600 s; (f) a first Python cell that asserts 4x L4 via `nvidia-smi -L` | About 0 to +0.3 mean; avoids zeroed or timed-out runs on slow-infra days | 2-3 h of code plus one 4-task commit (7-17 h queue) | Low, if the commit passes | V100 for a logic smoke test, Kaggle commit for the real check |
| 3 | **One measurement commit** (not a submission). 60 public-eval tasks, two independent full-config passes (different LoRA, augmentation and scoring seeds), save the dumps. Measure the oracle against kgmon top-2, for a single pass and for the pooled pair. Our 33/172 vs 37/172 came from a reduced V100 config (seq 3072, 32 steps, r=64, 57 keys blank), so it says little about the submission. | 0 directly. Tells us whether actions 4a, 4b or 4c are worth building. | Small code change; about 5-6 h of 4xL4, which is about 11-12 h of weekly quota | Uses most of a week's quota, shared with the Gemma competition | Kaggle only |
| 4a | If pooled coverage beats single by 3 or more outputs: **port lux's two-pass pooled design** and keep our flush | About +0 to +2 mean (unproven; lux's best 32.22 is in-band) | About 1 day | Medium: each half-cost pass is weaker, and it must finish in 12h | Kaggle commit to validate |
| 4b | Cheaper option: **gated leftover phase 2.** Start only if 45 min or more remain; only outputs with fewer than 2 distinct candidates; new LoRA seed; separate dump directory; never displace attempt_1 | About +0 to +1 task | About 0.5 day | Low, because it is gated | Kaggle |
| 4c | If kgmon top-2 falls short of the oracle by 3 or more: **CPU re-ranker** on the dumps (votes, beam score, aug score, consistency), chosen by leave-one-out | About +0 to +2 | About 1 day | Overfitting a set of about 60-120 tasks | V100/CPU |
| 5 | **Qwen3.8-27B (Apache 2.0) feasibility spike.** One interactive 4xL4 session: offline sglang/vLLM wheelhouse, aggregate tok/s with FP8 plus MTP (log the acceptance rate), solve rate at low vs capped xhigh on tasks NVARC fails. Continue only at 350 tok/s or more. If it passes: hybrid with NVARC on a reduced budget for attempt_1 and Qwen for attempt_2 on low-confidence tasks, ideally through a code-verify harness. | Speculative +1 to +5 if it works; negative if it starves NVARC. Pure Qwen runs score 8 to 14. | 3-6 days | High | Kaggle only (V100 has no FP8, and 27B does not fit) |
| 6 | **LICENSES/NOTICE file plus calendar entries** for Oct 26, Nov 2 and Nov 9 | 0 | 15 min | None | Local |
| 7 | **Choose the final 2 by hand (by Nov 1):** the best-expected-value runs that finished in under 12h | 0 public; protects private | 10 min | None | Kaggle |
| 8 | Optional: **merger talks before Oct 26**, only if we bring a validated gain. A merged team still gets 1 submission per day, and prizes are split. | Instant rank only if the partner is higher | Unknown | Low odds | n/a |

Quota note: action 3 (about 11-12 h) and the action 5 spike together exceed one week's roughly 15 h of L4x4. Do one this week and the other next. Decide by about Oct 15 whether to pursue action 5, given the Nov 2 deadline.

**Do not do**
- Fork the current `failed-in-aimo`.
- Raise `n_eval_aug` across the board. It adds decode time, breaks the hardcoded batch offsets and drops the transposed geometries.
- Run the V100 eval-aug A/B (out_a2 vs out_a8). It uses different decode settings and will not transfer.
- Continue SFT.
- Build a batch-invariant harness on the V100.
- Submit a pure-Qwen3.8 run.
- Judge any single LB change under about 3 points.
- Pick the finals by public luck.

---

## 10. Open questions and what we could not verify

1. **The true single-draw distribution.** The tracker population says 28.98 ± 1.65; lux's reruns say 30.4 ± 2.2. The odds in section 4 depend on which is right.
2. **Does Kaggle score a flushed submission.json when a run is killed at 12h?** Believed not; unverified for this competition.
3. **What are the real full-config oracle and selection numbers on eval?** Our notes also flag possible eval2 contamination for sft139 (median NLL per token 0.009). That sits oddly with CPMP's 30% on eval vs 27% on the LB [697859], so treat absolute eval2 numbers with caution.
4. **Does the pooled two-pass design raise the mean?** The "half-cost" runs cited by verifiers (Mithil 33.89 in 230 min, Nguyen 35.97 in 344 min) are unknown pipelines, not proven half-cost NVARC.
5. **What was in the exact 33.89 scoring version?** The pull returned 403. "Stock" is inferred from its 964-line length.
6. **Qwen 3.8 practicalities:** offline throughput on 4xL4, the Flash-Next license, and the scores NguyenThanhNhan and Russell Kirk posted only as screenshots [745787].
7. **The OSAID ruling** [740268], the Nemotron dataset licenses, the unsloth_zoo license, and the default license of public Kaggle notebooks.
8. **What the top teams actually do:** whether nvbanana and the top 3 use agents, and Tufa's method [746149], [724647].
9. **Whether queue jams delay submissions** or only commits [743927].
10. **Whether the worker exit hang can actually happen** (code reading only).
11. **Tracker runtimes are upper bounds** because they include queue and polling lag [709522].

**Claims discarded after checking**
- "The hidden test set is sized like training" [745846].
- "Raise eval views because we only use 2" [693607], [684857].
- "Cheap-first ordering by itself gains score" [745846]. It is insurance only.
- "Diff the jonathanchan upstream for better settings" [685142].
- "A 64k turn_max_tokens fixes our run" [745787]. We have no such knob.
- "Avoid Qwen3.8-27B for license reasons" [746307]. The 27B is Apache 2.0.
- "A sorokin notebook is the cited NVARC base" [691081]. That was a question, not a citation.

Source files: `C:/Users/eeshs/AppData/Local/Temp/claude/C--Users-eeshs-Downloads/444a2520-0ac1-43c4-a40a-83fe1b8ef9b0/scratchpad/arc_forum/` (`_leaderboard.txt`, `_notebooks_scores.txt`, `_index.json`, per-topic files) and `.../scratchpad/arc_nbs/` (`ours.py`, `parent-mikelou1.py`, `failed-in-aimo.py`, `learned-from-aimo.py`, `lux-nvarc-v1.py`, `nvarc-plus-adaptive.py`).