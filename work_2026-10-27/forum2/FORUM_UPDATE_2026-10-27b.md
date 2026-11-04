# ARC-AGI-2 forum / LB / notebooks / Flash-Next update (2026-10-27b, data as of 2026-10-27 04:30-05:30 UTC)

Scope: everything new since the previous sweep (`../forum/FORUM_UPDATE_2026-10-27.md`, data as of 2026-10-26 19:13 UTC),
plus a fresh look at Qwen3.8-Flash-Next facts from primary sources. Read-only: anonymous Kaggle internal JSON API,
`kaggle` CLI list/pull/metadata, Hugging Face public API, GitHub API, a few web pages. Nothing was posted, voted, forked,
submitted or published. No weights downloaded; the largest download is the 2.4 MB Qwen tech-report PDF.

Labels: **[V]** read this session from a primary source (file path or URL given); **[U]** second-hand / unverified /
author claim I could not check; **[M]** my own arithmetic.

Raw data in this folder:
- `raw/arc2/` all 115 ARC-AGI-2 topics (2 re-fetched), `raw/arc3/` 4 ARC-AGI-3 topics active since 10-26 18:00,
  `raw/paper/` the Paper-Track forum index + 2 topics, `raw/topic_745079.json`, `raw/topic_746307.json` (licence threads)
- `new_since_1026_19.txt/.json` (ARC-AGI-2, all 825 messages flattened; .txt = the 3 new ones),
  `arc3_new_since_1026_19.txt/.json`
- `lb/arc-prize-2026-arc-agi-2-publicleaderboard-2026-10-27T04_49_44.csv`, `lb/lb_compare_2026-10-27T0449.txt`
  (5 snapshots 10-23 06:47 .. 10-27 04:49)
- `notebooks/` DATE_RUN + SCORE_DESCENDING listings, 18-term keyword search (`kernel_searches_1027b.json`,
  `search_table_1027b.txt`), 7 pulled notebooks (code only, `.py.txt` renders) in `notebooks/pulled/`
- `web/` HF API metadata (`hf_*.json`, `hfq/`, `quant_sizes.txt`, `hf_search_flashnext.json`), model cards
  (`readme_Qwen_*.md`), licence, ARC Prize leaderboard JSON (`arcprize/`), Qwen tech report (`qwen_tr/`), GitHub READMEs (`gh/`)
- `kaggle_assets/` Kaggle Models/Datasets listings for Flash-Next, LB movers and top-70 members; kibuna's dataset
  metadata and three small config/README files (`kibuna/`)
- `scripts/` copies of the old scripts plus `lb_compare2.py`, `search_kernels.py`, `owner_assets_delta.sh`,
  `owner_models_delta.sh`. Run the Python ones with `python -P`: `-I` drops the user site, where `requests` lives.

No observed content tried to instruct me (no prompt-injection text found in forum posts, notebooks or pages read).

---------------------------------------------------------------------------------------------------------------------

## 1. Most actionable for reaching 55+ (read this first)

1. **Nothing public changed the picture: no new method disclosure, no new >34 notebook, no top-team writeup.**
   - Forum delta since 10-26 19:00 UTC is 3 ARC-AGI-2 messages, all queue complaints, and 5 ARC-AGI-3 posts
     (sections 2-3) [V `new_since_1026_19.txt`, `arc3_new_since_1026_19.txt`].
   - The public-notebook ceiling is still 33.89 (`koushikrudra/failed-in-aimo`); the notebook publishing lock passed at
     10-26 23:59 UTC, so this is now final [V `notebooks/kernels_score_1027b.json`; `raw/arc2/_getcompetition.json`].
   - No ARC-AGI-2 2026 solution writeup from any top team exists on the web, GitHub, arcprize.org/blog or the Paper Track
     forum (section 6). The Paper Track deadline is 11-09 23:59 UTC [V `raw/paper/_getcompetition.json`], so writeups,
     if any, come after our deadline.
   - So the 55-75 band's recipe is still known only from public *assets*, not code. The 10-23 inference
     ("Qwen3.8 behind a code/agent harness, on a newer or custom engine, for the full 12 h") still stands.

2. **Asset evidence: Flash-Next on 4xL4 is now clearly common in the 40-75 band, through non-stock engines.**
   - **#20 kibuna (67.22, +5.83 since 10-26; was 54.72 on 10-23)** holds public datasets with a
     **Qwen3.8-Flash-Next EXL3 3.05 bpw** checkpoint and an **exllamav3 1.6.3 + tabbyAPI** offline runtime
     (both 10-19), next to 27B GPTQ-INT4 and 27B FP8-rowwise mirrors [V `kaggle_assets/kibuna/`, `dl_mirror_d/config.json`:
     `quant_method exl3, bits 3.05, head_bits 5, mtp_bits 3`; `runtime_e_files.txt`: `exllamav3-1.6.3+cu128.torch2.11.0-cp313`].
     Sizes: 52.3 GB of main weights + a 32.6 GB `ngram_embedding.safetensors` [V file listing]. The shard sizes match
     HF `doth4580/Qwen3.8-Flash-Next-EXL3-3.05bpw` byte for byte [V]. The 10-24 extract called these "Flash-Next BF16
     mirrors"; that was wrong. Which stack produced 67.22 is unknown [U].
     - Why it matters [M]: ~52 GB on GPU against ~72.6 GB for W4A16, so about 2x the KV room on 4xL4 and ~25-30% fewer
       bytes per token.
     - turboderp's card shows little GPQA loss at 2.7-3.2 bpw (91.4 vs 91.7) [V].
     - The open questions are exllamav3 TP speed on L4 and how it batches many concurrent streams.
     - kibuna's `qw-mirror-c` (10-19) is part 1 of **ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO IQ3_XXS** GGUF (47,039,860,096
       bytes, exact match) [V HF API]. So this team built two ~3-bit Flash-Next paths (EXL3 and llama.cpp GGUF) on top of
       27B INT4/FP8.
   - #10 amn/nisshokuitsuki: Merlin (halt95's vLLM fork for sm80/86/89) wheels, but the Kaggle Models are **27B** FP8 +
     DFlash2 + DSpark drafters + a FlashInfer JIT cache + standalone CPython 3.12. That is a 27B path, not Flash-Next
     [V `kaggle_assets/top70_models.txt`]. #42 codjjj: Merlin Flash-Next, PP2xTP2;
     #48 Nischay: Merlin Flash-Next W4A16 weights; #47 Khaotic (Seth Moudry): "Qwen3.8-Flash-Next mixed FP8 with the routed
     main experts as INT4 W4A16 ... Built for ARC Prize 2026 (4x L4)" (8 parts, ~178 GB, 29.5K downloads) [V Kaggle
     Model `sethmoudry/qwen38-flash-next-fp8-int4-experts`, `kaggle_assets/getmodel.json`; the rest V in the 10-24 extract].
   - #3 Domdolus Tolus (Darren): "Many teams in both competitions have spent a lot of time building pipelines around this
     model" (752709) [V].
   - Section 5 has the top-70 members' assets updated since 10-20.

3. **The only cheap infra lesson this round (ARC-AGI-3, Pathik Patel, 753007, 10-26 22:33) [U, single user]:**
   - Model loads are slower this week. Flash-Next (~185 GB) became ready at ~700-760 s, and up to ~30 min, against a
     hard-coded 720 s server deadline in the Duck notebooks, which produced 0.00 runs. He says a 60-min ceiling fixes the 0.00.
   - He also says "Datasets mount faster than Models right now" (seconds vs minutes). That is the opposite of Dustin's
     earlier advice (Models = NFS, faster).
   - For us: our 27B is 31 GB from a Kaggle Model and loaded in 34.9 s on v5 [V addendum], so this is low risk. Still,
     confirm the v8 server-start timeout is at least 45-60 min and that the NVARC-only fallback still writes `submission.json`.

4. **Host statements new since 10-26 19:00 UTC:**
   - Paper Track, Greg Kamradt (HOST), 751337, 10-26 16:53 (outside the old sweep's ARC-AGI-2 scope): a paper may reference
     a notebook made public before the 10-26 lock; "As long as you os before the end of the competition it'll qualify" [V].
     Prize eligibility needs open-sourcing before the end; Kaggle medals do not.
   - ARC-AGI-3, María Cruz (ADMIN), 752835, 10-26 20:14: the early "New entrants are not allowed" bug was fixed [V].
   - **Nothing** on reruns, extra slots, the storage incident, or Flash-Next licence eligibility. 752709 has one hidden
     comment from Mark Barney (a participant, not host; 02:03 UTC 10-27). The anonymous API does not return it.

5. **What this means for a 55+ attempt in 6 days [M]:**
   - Turnaround is still 19-23 h (Van-Phuc #133: "~23 hours" and 0.00; Jiasheng #99: 32.78 after ~19 h) [V 752531]. With
     one pending submission at a time, about 5 scored slots remain (10-27 to 11-01 UTC). Each submission blocks the next
     for ~20 h, so the cadence slips unless each lands just after 00:00 UTC.
     The 11-02 slot scores after the deadline and must be pre-selected blind.
   - **Our own queue [V `kaggle competitions submissions`]:** 57675966 ("hybrid-v4b version 7 draw 2") has been PENDING
     since 2026-10-26 18:59 UTC. At 19-23 h it should finish around 10-27 14:00-18:00 UTC. Until then it blocks the
     10-27 slot (one pending at a time), so the next run submitted on 10-27 would land around 10-28 10:00-17:00 UTC.
   - A Flash-Next port is an engine change: vLLM >= 0.30/0.31, Merlin 0.32, SGLang or exllamav3, never 0.27.1
     (section 7). Adding a new harness on top makes it two unmeasured changes in 5 slots.
   - The realistic order of value is unchanged:
     1. The Mode R/A harness on the unchanged 27B/v5 engine, if EXP-1/EXP-2 pass their gates.
     2. Then the 27B INT4/FP8-tuning levers in `../quant/QUANT_PLAN.md`.
     3. Flash-Next only as a measured rental experiment. Throughput per byte on 4x24 GB is at best equal to 27B
        (section 7.5), so it is not a free 2x.

6. **A drop-in 27B lever seen in top-50 assets: ThinkingCap-Qwen3.8-27B** (BottleCap AI "token-efficient" fine-tune).
   - **Kaggle mirror:** Model `nischaydnk/thinkingcap-qwen38-27b-fp8` (PyTorch/fp8/1, 31.3 GB, created 10-07, 6,563
     downloads). That is #48 Nischay's [V internal GetModel]. Same size and format as our `mikedan7` FP8 27B, so it
     should serve on our vLLM 0.27.1 stack [M; architecture name not checked].
   - **Card claims (H200, vLLM 0.29, xhigh)** [V `web/readme_thinkingcap_27b.md`; author claims]:
     - reasoning tokens −37% on the macro average;
     - AIME26 98.1 -> 94.3 at −30% tokens;
     - HMMT Feb 95.8 -> 94.7 at −22%;
     - LiveCodeBench 91.1 -> 91.2 at −20%;
     - GPQA-D 89.9 -> 88.0 at −43%;
     - FP8 build matches BF16 (GPQA 88.0 -> 87.8).
   - **Licence:** PolyForm Small Business 1.0.0 + a personal-use grant (not OSI). The HF repo is gated. Medals are
     unaffected; prize eligibility is doubtful.
   - **Effect on ARC: unmeasured [U].** Our traces say 55% of thinking is grid bookkeeping. If ThinkingCap shortens that
     rather than the search, it could buy ~20-30% more outputs per engine-hour. If it cuts verification, it could cost
     solves.
   - **Cheapest decisive test [M]:** the G2c 48-output replay on the rental (same prompts and caps), measuring solves per
     1M tokens against the 15/48 at 3.067M baseline. It is one engine swap; the harness and engine are unchanged.
   - Also on Kaggle: `lamdang/thinkingcap-qwen3-8-flash-next-w4a16-autoround` (181 GB, 10-23, SGLang) and halt95's
     ThinkingCap Merlin W4A16 builds.

---------------------------------------------------------------------------------------------------------------------

## 2. Forum delta: ARC-AGI-2 (since 2026-10-26 19:00 UTC)

115 topics, unchanged count. Only 2 topics had activity after 18:00 UTC [V `raw/refresh_log.txt`].

| Time (UTC) | Topic | Who (rank) | Content |
|---|---|---|---|
| 10-26 21:49 | 752531 queue | Van-Phuc Huynh (#133) | "The queue took ~23 hours, and I still got a score of 0.00" [V] |
| 10-26 21:50 | 752531 | Van-Phuc Huynh | asks Jiasheng his score [V] |
| 10-27 01:16 | 752531 | Jiasheng Yun (#99) | "It got 32.78" (after the 19 h run) [V] |
| 10-27 02:03 | 752709 Flash-Next eligibility | Mark Barney (participant, ~#64 on 10-22) | hidden from the anonymous API (msg 3545285); not a host [V list entry; content unknown] |

- No method hints from any top-50 team.
- No host or Kaggle-staff post in the ARC-AGI-2 forum since 10-24 11:50 UTC [V].
- Licence threads re-read:
  - 746307: no answer since 10-07.
  - 745079 (ARC-AGI-3): the latest host word is still María Cruz on 10-16: "we cannot offer any guidance or provide
    interpretation on model licenses under the light of the competition rules" [V `raw/topic_745079.json`].
  - Late replies in 745079: CPMP ("An attorney.") and a joke (10-26). Jayantsaxena11 (10-26 07:20) asks again for an
    ARC-AGI-3 Tufa-harness + SGLang stack [V].

## 3. Forum delta: ARC-AGI-3 (shared infra / Qwen3.8 harness)

| Time (UTC) | Topic | Who | Content |
|---|---|---|---|
| 10-26 20:14 | 752835 | María Cruz (ADMIN) | entry bug fixed; affected users can enter [V] |
| 10-26 22:33 | **753007** | Pathik Patel (#768) | Duck notebooks start games after `/health` OR a 720 s deadline. Flash-Next (~185 GB) precache ~460 s, server ready ~700-760 s, sometimes ~30 min this week, so games start against a dead server and score 0.00. Fix: `SERVER_STARTUP_TIMEOUT = 60*60`; "I recovered a run from 0.00 to ~29". Also: attaching big weights as a **Dataset** loaded "seconds vs minutes" faster than as a **Model** this week [V text; claims U] |
| 10-26 23:02-23:44 | 753007 | xz (#1181), Muurur (#188), Pathik | slow loading eats the 9 h ARC-3 budget; regional unfairness; "staff have been ... re-running affected scores" [U] |
| 10-26 19:15, 10-27 04:32 | 751598 (scoring 0 / dataset loading) | deleted / hidden (Son Pham at 04:32) | not readable [V] |

ARC-AGI-3 has a different accelerator (RTX Pro 6000) and a 9 h budget, but shares the storage/mount layer with ARC-AGI-2.

---------------------------------------------------------------------------------------------------------------------

## 4. Leaderboard (CSV 2026-10-27 04:49:44 UTC) [V `lb/lb_compare_2026-10-27T0449.txt`]

| Snapshot | Teams | Gold (rank 16) | Silver | Bronze | Rank 50 | Rank 100 | #>=34 | #>=40 | #>=50 | #>=60 | #>=70 | Ours |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10-24 05:57 | 3,252 | 68.06 | #162 32.64 | #325 31.81 | 45.14 | 34.86 | 109 | 66 | 45 | 26 | 11 | #105 34.44 |
| 10-26 18:59 | 3,378 | 69.17 | #168 32.78 | #337 31.94 | 47.50 | 36.11 | 120 | 71 | 47 | 32 | 14 | #111 34.72 |
| **10-27 04:49** | **3,393** | **69.44** | **#169 32.78** | **#339 31.94** | 47.36 | **36.11** | 122 | 72 | 47 | 32 | 14 | **#112 34.72** |

- **Our row:** "Eesh saxena", 34.72, 5 subs. LastSubmissionDate is still 10-24 11:33 UTC, so no newer run had scored by 04:49 UTC.
  - Tied block is ranks 112-113.
  - We are +1.94 over silver and +2.78 over bronze.
  - Top-100 needs >36.11 (ranks 100-102 are at 36.11).
  - Rank thresholds: rank 75 = 39.17, rank 50 = 47.36, rank 30 = 61.53, rank 20 = 67.22.
- **Entries are closed** (10-26 23:59), so N will barely grow. The lines are now fixed at ranks 16 / 169 / 339 [V
  GetCompetition deadlines].
- **Gold line 69.44 = Lashen Learning (#16, 66.53 -> 69.44, 7 subs).** ảc (69.17) dropped to #17.

**Big movers since 10-26 18:59 (>= +0.5, score >= 30):**

| Rank now (was) | Team | Score change | Subs | Notes |
|---|---|---|---|---|
| 16 (19) | Lashen Learning | 66.53 -> 69.44 (+2.91) | 7 | new gold-line holder |
| 20 (30) | **kibuna** | 61.39 -> 67.22 (+5.83) | 23 | Flash-Next EXL3 + exllamav3 runtime + 27B INT4/FP8 datasets (section 5) |
| 21 (22) | artificialagencylab.com (Richard Csaky) | 65.56 -> 66.81 | 15 | also ARC-AGI-3 top 10 |
| 22 (21) | ibyyue | 65.56 -> 66.25 | 79 | |
| 24 (29) | mtg (michaeltgao) | 62.08 -> 65.83 (+3.75) | 12 | no public assets |
| 30 (45) | **Yanming (Owen) Dong** | 51.67 -> 61.53 (+9.86) | 17 | no public assets |
| 35 (46) | Nguyen (Chan Kha Vu, arazzd, nguyennguyen599) | 50.97 -> 58.19 (+7.22) | 92 | Chan Kha Vu: AIMO-style custom vLLM builds (older), no ARC assets |
| 41 (50) | Rick (rikitomo0526) | 47.50 -> 54.86 (+7.36) | 28 | no ARC assets |
| 51 (66) | Giovanny Rodríguez | 41.53 -> 46.67 (+5.14) | 9 | |
| 52 (62) | Junhua Yang | 42.92 -> 46.67 | 207 | |
| 57 (65) | Hira Norm | 41.67 -> 44.86 | 59 | |
| 67 (1733) | **megsub (tjbhdata)** | 29.03 -> 41.25 (+12.22) | **2** | a 2-submission team jumping to 41 |
| 68 (77) | Tatu Helander | 37.64 -> 41.25 | 12 | |
| 76 (98) | monsaraida | 36.11 -> 38.89 | 9 | |
| 79 (90) | thisray | 36.39 -> 37.78 | 20 | |
| 90 (101) | ИТМОНЯ AI B2B 67 SaaS | 35.97 -> 36.67 | 40 | |
| 102 (126) | Adapton (i7p9h9) | 33.75 -> 36.11 | 2 | |
| 119 (461) | Null Hypothesis Enthusiasts | 31.81 -> 34.31 | 7 | |

- The top 15 did not move. 11 of them show a last scored submission on 10-25; Domdolus, Majkel1337, Youssef Nader and
  ảc show 10-26 00:00, with no gain.
  - Our own row still shows 10-24 11:33 although a newer run is pending, so this column appears to count scored runs only.
  - Expect another wave of 10-26 results around 10-27 12:00-24:00 UTC.
- Band counts barely moved: 34-50 has 75 teams; [36,38) 24; [40,45) 16; [45,50) 9; [50,60) 15; [60,70) 18; >=70 14.
- Many of the 10-26 ARC-2 runs will land in the next 12-20 h. Re-run `scripts/lb_compare2.py` with a new CSV after
  ~20:00 UTC 10-27 to see the 10-26 wave.

---------------------------------------------------------------------------------------------------------------------

## 5. Public assets of top-70 teams updated since 10-20 (method hints)

Method: for all 120 members of the top-70 teams [V `kaggle_assets/top70_users.txt`]:
- public Datasets updated on or after 10-20 (`kaggle datasets list --user`, filtered by date) [V `kaggle_assets/top70_assets_since1020.txt`];
- the 8 newest public Kaggle Models (`--sort-by createTime`) [V `kaggle_assets/top70_models.txt`];
- for the LB movers, all public datasets [V `kaggle_assets/movers_assets.txt`].

Top teams keep their current ARC-2 stacks private. Only 6 of 120 members published a dataset after 10-20, and only
4 of those are ARC-related. New or corrected items:

| Rank | Team / member | Asset (date) | What it says about the method |
|---|---|---|---|
| 2 | Yi-Chia (threerabbits) | Models `opd-32b-v33-s200-gptq-w4a16` (18.8 GB, 06-24), `dflash-32b-draft-v2test-phasel(-int4mlp)` | own on-policy-distilled 32B, GPTQ W4A16, own DFlash drafter (known since 10-23) [V] |
| 5 | rabbithole (xiezejian) | Models `ludus-eval-image` (10-22, v11 updated 10-26), `ludus-eval-env` (10-13, v22 10-25) | **ARC-AGI-3** harness ("Pennyroyal SGLang, CUDA 13.3, the mirari agent ... RTX PRO 6000 ... with dfranzen's Qwen3.8-Flash-Next model and MTP drafter") [V GetModel]. No ARC-2 asset |
| 10 | amn (nisshokuitsuki) | Models: Qwen3.8-27B FP8, 27B DFlash2 drafter, 27B DSpark drafter (RedHatAI), FlashInfer JIT cache cu129, CPython 3.12 standalone; Dataset `qwen-merlin-h95-wheels` (10-14) | **27B FP8 + drafters on Merlin (vLLM 0.30 fork)**: the 72-73 path on 4xL4 is 27B-based for this team [V] |
| 20 | **kibuna** | Datasets `qw-mirror-d` (Flash-Next EXL3 3.05 bpw, 10-19), `qw-runtime-e` (tabbyAPI + exllamav3 1.6.3, 10-19), `qw-mirror-c` (Flash-Next GSQ-RCO IQ3_XXS GGUF part 1, 10-19), `qwen38-27b-fp8-rowwise` (10-17), `qwen38-27b-gptq-int4` (10-15) | 3-bit Flash-Next on a non-vLLM engine, **or** 27B INT4/FP8; 54.72 -> 61.39 -> 67.22 over 10-23..10-27 [V assets; attribution U] |
| 36 | Daniel Franzen | Models: Intel Flash-Next W4A16 (09-28), albucino W4A16-FP8PLE (10-12), INT4 MTP drafter (09-28) | Flash-Next W4A16 + MTP; ARC-3 M2 #1 stack; ARC-2 57.64 [V] |
| 42 | codjjj (gravity20, li325040229) | Datasets/Models "ARC3 A5B trimmed view", "ARC3 ThinkingCap view" (10-23/24), Merlin compile cache (10-19) | ARC-3 work on a pruned A5B Flash-Next and ThinkingCap; the ARC-2 Merlin Flash-Next stack is known since 10-23 [V] |
| 47 | Khaotic (sethmoudry) | Model `qwen38-flash-next-fp8-int4-experts` (10-06, 8 parts ~178 GB) | Flash-Next FP8 + INT4 routed experts (Marlin) "Built for ARC Prize 2026 (4x L4)" [V] |
| 48 | Nischay | Dataset Merlin Flash-Next W4A16 (10-23); Model ThinkingCap-Qwen3.8-27B FP8 (10-07, 6.6K downloads) | Merlin Flash-Next and a token-efficient 27B fine-tune [V] |
| 35 | Nguyen (Chan Kha Vu) | only older AIMO custom vLLM/EAGLE builds | no ARC-2 asset [V] |
| 30, 24, 16, 41, 67 | Yanming Dong, mtg, Lashen, Rick, megsub | none | private [V] |

**Read [M]:**
- Of the top-70 teams with public ARC-2 serving assets, the 27B side (#10, plus #2's own 32B) and the Flash-Next side
  (#20?, #36, #42, #47, #48) are about evenly split.
- Every team in this table shows a newer or forked engine (Merlin, SGLang Pennyroyal, exllamav3, llama.cpp), drafters,
  or sub-4-bit quants. None of their public assets is a stock vLLM 0.27.1 setup like ours. The 10-24 extract adds
  Enes Kulak (then #21, now #23 at 66.11) with vLLM 0.31.0 for sm89.
- That supports the 10-23 inference: the gap is the harness plus the engine, and model choice is secondary.

---------------------------------------------------------------------------------------------------------------------

## 6. Public notebooks (publishing locked 10-26 23:59 UTC) and writeups

**Notebooks [V `notebooks/kernels_daterun_1027b.json`, `kernels_score_1027b.json`, `search_table_1027b.txt`]:**
- Only 7 competition notebooks ran after 10-26 12:00 UTC:
  - none scores above 31.39;
  - none uses Qwen3.8;
  - best is `defiaudit/arc-agi2-lb33-89-minimal-perfpatch` 31.39 (an NVARC fork).
- SCORE_DESCENDING top is unchanged: 33.89 `koushikrudra/failed-in-aimo`, then 32.22 forks.
- **No public notebook >= 34 exists, and none runs Qwen3.8 (27B or Flash-Next) with a code/REPL harness and a real score.**
  The only Qwen3.8 agent notebooks are still madarshbb (15.69 / 21.5 claimed), russcore (10.14), and the unscored
  khoinguyennguyen / delongyang / abisheksrivastav. All were covered on 10-23/10-24.
- Keyword search: 18 terms, 272 unique kernels, 9 not seen before; none of the 9 is relevant.
  - "flash-next" hits are false positives: they match `sorokin/pip-install-unsloth-flash-patch`.
  - Pulled and checked anyway (`notebooks/pulled/`):
    - `seasthaalores/` and `rajrajak99/cprs-arc-agi-2-apex-sota-engine-v7` (30.56 / 30.97): NVARC + a Qwen2.5-Coder-7B DSL
      sampler, no vLLM;
    - `andreyvinajerazamora/lora-for-arc-prize-2026-arc-agi-2` (0): Qwen2.5-Coder-7B;
    - `victorzhong0110/arc-agi2-eval-ep2`, `smitalib/anchor`, `robinamirbahar/eda-gemini-4-argon...` (29.17) and
      `medvax/arc-agi-2-qwen-ttt-with-symbolic-fallback` (29.72): NVARC forks;
    - `tomdupuis24/arc-agi-2-frozen-learner`: CPU.
- Herd risk from public code is now closed.

**Writeups / talks [V searches; nothing found]:**
- No ARC-AGI-2 2026 solution writeup or talk from Tufa, Yi-Chia, Domdolus Tolus, nvbanana, rabbithole or any top-50 team
  on the web or GitHub.
  - arcprize.org/blog has only the Milestone-1 post. The Milestone-2 winners were announced only on X (752709), and the
    X post is not fetchable (HTTP 402).
  - GitHub repos created since 10-01 mentioning ARC-AGI-2 are NVARC reproductions or small projects. For example,
    `manunicholasjacob/arc-budget` is an NVARC compute-allocation paper (29.72 LB): "Runtime carries no information about
    success" and "Selection discards a fifth of the credit" (26.1% scored vs 32.5% oracle among generated candidates)
    [V `web/gh/manunicholasjacob_arc-budget_README.md`]. Not a top-team recipe.
- ARC-AGI-3 milestone writeups have no new commits since 10-23 (da-fr, Tufalabs/duck-harness, tonghuikang mirror,
  LohitSiriki) [V GitHub API]. Their recipes are summarised in `../../work_2026-10-24/gold/duck_harness/notes/sources.json`:
  - **da-fr (M2 #1; ARC-2 #36 57.64):** Intel Flash-Next W4A16 AutoRound + Albucino INT4 MTP drafter (3 tokens); SGLang
    "Pennyroyal" fork on one RTX Pro 6000 with a prefix-cache patch that keeps end-of-prefill Mamba checkpoints; 10 streams,
    131K context; reasoning kept in history; trim hysteresis; priority scheduler.
    - He reports that each switch Qwen3.6-27B -> Qwen3.8-27B -> Flash-Next was a "substantial improvement" [V WRITEUP.md line 15].
  - **lordhansolo (M2 #2):** Flash-Next mixed NVFP4/FP8, vLLM nightly + Mamba-align prefix-reuse patches, MTP 3,
    `reasoning_effort=xhigh`, `preserve_thinking=true`, 14 seqs, target context 81,536.
  - New ARC-3 repo `Richard-OOO/ARC-AGI-3-Milestone2` (10-22): "D-prime scheduler, fresh-first rollout, static REPL
    variants", notebooks only, no licence [V GitHub API]. Not inspected further; ARC-3-specific.
- **Concrete ARC-AGI-2 recipe of any top team: still not public.** The best public proxy is the ARC-3 Duck family above
  plus the asset evidence in sections 1.2 and 5.

---------------------------------------------------------------------------------------------------------------------

## 7. Qwen3.8-Flash-Next facts

### 7.1 Size and architecture [V `web/readme_Qwen_Qwen3.8-Flash-Next.md` lines 40-71, HF API]

- **125B total with 6B activated, plus a 51B n-gram embedding and a 4B MTP layer** (stored ~180B; Artificial Analysis lists
  "180B total / 6B active").
- 48 layers, hidden 2560, layout 12 x (3 x (Gated DeltaNet -> MoE) + 1 x (Qwen Sparse Attention -> MoE)).
- MoE: 512 experts, 10 routed + 1 shared active, expert dim 640.
- QSA: 24 Q / 2 KV heads, head dim 256, indexer budget 512 blocks / 2,048 tokens.
- Gated Residual with 4 branches; n-gram table of 20M bigram/trigram entries at layer 2 ("amenable to offloading").
- 262,144 native context (1M with YaRN). Thinking on by default.
- Recommended thinking sampling: T 1.0, top_p 0.95, top_k 20 (the 27B card differs).
- Supports `enable_thinking`, `preserve_thinking` and `reasoning_effort`. The card warns that lower effort in multi-turn
  agentic tasks can raise total tokens through retries.
- HF architecture tag `qwen4_exp` (vLLM class `Qwen4ExpForConditionalGeneration`). The card calls it "an experimental
  preview of the architecture that will underpin Qwen4". Released 2026-08-27 [V HF lastModified].

### 7.2 Licence [V `web/flashnext_LICENSE.txt`]

- **Qwen Community License 1.0.** It is MIT-style permission to use, modify, distribute and fine-tune, with two conditions:
  1. a model-name display requirement above 100M MAU or US$20M monthly revenue;
  2. a separate licence for "Model as a Service" or "AI Work Assistant" businesses.
- Not OSI-approved (field-of-use condition). The 27B is Apache-2.0 [V HF API].
- **Kaggle prize eligibility: unanswered.**
  - Host on 10-16 (745079): "cannot offer any guidance or provide interpretation on model licenses" [V].
  - 752709 (10-26) and 746307: no host reply [V].
  - Rules 2.5.a.1 (OSI open-model requirement) vs 2.5.a.3 (exemption for pretrained models with incompatible licences)
    stay ambiguous.
  - ARC-AGI-3 Milestone-2 prizes reportedly went to Flash-Next solutions (forum claims; X post unreadable) [U].
  - Medals are not affected. NVIDIA's NVFP4 build is under the NVIDIA Open Model License instead [V HF API].

### 7.3 Quantizations and sizes [V `web/quant_sizes.txt`, HF API `?blobs=true`, safetensors bytes]

| Checkpoint (HF) | Format | Size | PLE / n-gram table | Notes |
|---|---|---|---|---|
| Qwen/Qwen3.8-Flash-Next | BF16 | 360.0 GB | BF16 | |
| Qwen/Qwen3.8-Flash-Next-FP8 | FP8 block | 185.5 GB | BF16 | vLLM recipe's tested checkpoint (172.78 GiB) |
| **halt95/Qwen3.8-Flash-Next-W4A16-Merlin** | W4A16 AutoRound (compressed-tensors) | **123.7 GB** | **51.2 GB FP8** | Merlin recipe (vLLM 0.32 fork); 72.6 GB non-PLE |
| **albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE** | Intel W4A16 + RadixArk FP8 PLE | 128.9 GB | 51.2 GB FP8 | source of da-fr's drafter |
| Intel/Qwen3.8-Flash-Next-W4A16-AutoRound | W4A16 INC/AutoRound | 181.2 GB | BF16 | needs vLLM >= 0.31 (issue 59798) |
| azampatti/Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound | INT4 GPTQ/AutoRound, pruned to "A5B" | 130.8 GB | ? | basis of gravity20's ARC-3 "A5B trim" |
| davetha/...-DERISKED-W4A16-AWQ, cyankiwi/...-AWQ-INT4, wtdcode/...-AWQ-W4A16 | AWQ W4A16 | 179.8 / 188.3 / 180.7 GB | BF16 | |
| tcclaviger/...-MXFP4-FP8-GPTQ | MXFP4/FP8 | 120.3 GB | | |
| nvidia/Qwen3.8-Flash-Next-NVFP4 | NVFP4 experts + FP8 PLE/MTP | 132.7 GB | FP8 | NVFP4 is native only on Blackwell (sm100/120); on sm89 vLLM falls back to Marlin W4A16-style FP4 [U, ../quant/QUANT_PLAN.md] |
| local-inference-lab/...-NVFP4 | NVFP4 | 106.3 GB | | smallest NVFP4 |
| RadixArk/...-NVFP4 (SGLang) | NVFP4 | 135.2 GB | | |
| **doth4580/Qwen3.8-Flash-Next-EXL3-3.05bpw** (10-10, 8.3K downloads) | EXL3 3.05 bpw | **86.1 GB** (52.3 GB weights + 32.6 GB `ngram_embedding`) | ~5 bpw | **byte-identical shard sizes to kibuna's Kaggle `qw-mirror-d`** [V] |
| turboderp/Qwen3.8-Flash-Next-exl3 (branches 1.66-6.05 bpw) | EXL3 | (per branch) | swappable, "usually streamed from disk" | card: GPQA-D 86.4 (1.66), 89.4 (2.18), 91.4 (2.68 / 3.18), 91.9 (3.68) vs 91.7 original; "1.66 bpw ... fits on one headless RTX 5090 ... 200+ t/s in agentic workloads" [V `web/readme_turboderp_fn_exl3.md`] |
| many GGUF (unsloth, bartowski, ISTA-DASLab GSQ-RCO, ggml-org ...) | GGUF | | | llama.cpp only |

### 7.4 Kaggle mirrors [V `kaggle models list`, `kaggle models instances list`, internal GetModel; sizes in bytes]

| Kaggle ref (framework/variation) | Content | Size | Created | Use signal |
|---|---|---|---|---|
| **Model `dfranzen/albucino-qwen3.8-flash-next-w4a16-fp8ple` (transformers/default/1)** | albucino W4A16 + FP8 PLE | **124.8 GB** | 10-12 | 3,166 downloads |
| Model `dfranzen/intel-qwen3.8-flash-next-w4a16-autoround` (transformers/default/1) | Intel W4A16, BF16 PLE, resharded for fast load | 181.2 GB | 09-28 | **156 notebooks**, 82K downloads |
| Model `dfranzen/albucino-qwen3-8-flash-next-drafter` (transformers/default/1) | INT4 MTP draft head | 4.16 GB | 09-28 | 155 notebooks |
| Model `jamalsaeedi/intel-qwen3-8-flash-next-w4a16-autoround` (default + ple) | copy of the above, split | 78.8 + 102.4 GB | 10-04 | |
| Model `woochangsim/qwen38-flash-next-w4a16-autoround-4c67bf6` | Intel W4A16 pinned | 181.2 GB | 09-04 | |
| Model `lamdang/thinkingcap-qwen3-8-flash-next-w4a16-autoround` | ThinkingCap fine-tune, W4A16 | 181.3 GB | 10-23 | |
| **Model `sethmoudry/qwen38-flash-next-fp8-int4-experts` (part-01..08)** | FP8 base + INT4 W4A16 g128 routed experts (Marlin), "Built for ARC Prize 2026 (4x L4)", Apache-2.0 tag | ~178 GB in 8 parts | 10-06 | 29.5K downloads (#47 team) |
| Model `nvidia/qwen3-8-flash-next-nvfp4` (PyTorch/v1) | NVFP4 | 132.7 GB | 09-21 | |
| Model `lordhansolo/qwen3-8-flash-next-mixed-nvfp4-fp8` | mixed NVFP4/FP8 (ARC-3 M2 #2) | 180.2 GB | 09-08 | |
| Model `dineshkumar0705/qwen3-8-flash-next-fp8` | official FP8 | 185.6 GB | 09-15 | |
| Model `ram2121/qwen3-8-flash-next-gptq-4bit` | GPTQ 4-bit | 187.7 GB | 09-09 | |
| Model `gravity20/arc3-a5b-trim` | pruned A5B INT4 view, used with dfranzen's Intel model | 72.8 GB | 10-24 | codjjj member, ARC-3 |
| **Dataset `nischaydnk/qwen38-flash-next-w4a16-merlin-weights`** | halt95 Merlin W4A16 (FP8 PLE) | ~115 GiB | 10-23 | 97 downloads (#48) |
| Dataset `nisshokuitsuki/qwen-merlin-h95-wheels` | vLLM 0.30.0+merlin252.sm89 py3.12 wheelhouse | 3.8 GB | 10-14 | 485 downloads (#10) |
| Dataset `gravity20/qwen38-flash-next-merlin-compile-cache` | Merlin compile cache | 129 MB | 10-19 | #42 |
| **Dataset `kibuna/qw-mirror-d`** | **Flash-Next EXL3 3.05 bpw** (exllamav3 1.4.4 quant; 52.3 GB weights + 32.6 GB n-gram table) | ~85 GB | 10-19 | #20 |
| Dataset `kibuna/qw-runtime-e` | tabbyAPI + exllamav3 1.6.3 cu128 torch 2.11 cp313 wheelhouse | | 10-19 | #20 |
| Dataset `siddevinen/qwen38-flash-next-dflash2` | DFlash2 drafter | 0.96 GB | 10-21 | |
| Datasets `sonphamorg/arc3-flashnext-ple-fp8-v1`, `phuongncn/arc3-qwen38-flashnext-{w4a16,ple}-v128` | split W4A16 + PLE tables | 42-66 GB each | 08-31..09-27 | ARC-3 |

### 7.5 Engine support

**vLLM version support [V]:**
- **vLLM 0.27.1 cannot serve Flash-Next.**
  - 0.27.1 was released 2026-08-11 [V GitHub releases API], before the model (08-27).
  - Its `model_executor/models/config.py` has no `Qwen4Exp` [V `../../work_2026-10-24/gold/engine/src/v0271/` grep empty].
  - Our v5-v8 bundle is therefore Flash-Next-incompatible.
- **Support history:**
  - 0.29.0 (09-09): added "Qwen3.8-Flash-Next with BF16/FP8/NVFP4 and MTP (#53896)".
  - 0.30.0 (09-22): UVA PLE offload and Engram TP via `--engram-config` (#54371) [V `engine/releases/v0.29.0.md`, `v0.30.0.md`].
  - 0.31.0 (10-05): FP8 QSA KV and other Qwen4Exp fixes.
  - 0.32.0 (10-18) [V].
  - The official vLLM recipe says "vLLM 0.30.0+", tuned on nightly [V recipes.vllm.ai].
- **Intel AutoRound / INC W4A16 fails on stock 0.30.0** ("Qwen4Exp PLE embedding does not support quantization config
  INCConfig"). Issue 59798 was closed 10-05 01:52 UTC, with PR 59990 cross-referenced [V GitHub API]. 0.31.0 was
  published the same day, so whether it has the fix is unverified; **0.32.0 is the safe minimum for the Intel/INC
  build**. Merlin's build is tagged compressed-tensors; albucino's is tagged autoround, which is probably INC too
  (not checked).
- **Constraints in 0.32.0** (`Qwen4ExpForConditionalGenerationConfig`) [V `engine/src/v0320_whl/vllm_model_executor_models_config.py`
  lines 910-960]:
  - the n-gram PLE requires `pipeline_parallel_size=1`, so TP4 is the only 4xL4 layout (codjjj's PP2xTP2 is Merlin-only);
  - no DBO or microbatching;
  - speculative decoding only via native `mtp` or `ngram`/`ngram_gpu`, so **no DFlash2/EAGLE in vLLM**.
- **MTP:** native, `{"method":"mtp","num_speculative_tokens":3}` in the recipe [V].
  - Known bugs: `--moe-backend marlin` breaks MTP on NVFP4 (#56832, closed 10-13); prompt content beyond ~2,048 tokens
    "invisible" on GB10 v0.32 nightly (#62776, open 10-25); a single prefill crossing 262,144 crashes (#62383, open)
    [V titles via gh search].
  - Nothing verified on sm89.
- **Host RAM:** n-gram offload needs ">= 51 GB of host memory plus headroom" (BF16 table). The vLLM recipe says offload is
  on by default and required on 80 GB cards [V recipes.vllm.ai].
  - Our own v5 Kaggle commit logged "Available RAM: 135.79 GiB" at Qwen load time [V
    `../../work_2026-10-23/v4b_v5_commit/vllm_server.log` line 62]. The FP8 table (~48 GiB) fits; a BF16 table (~95 GiB)
    is tight next to page cache.

**Other engines [V]:**
- **SGLang:** has a Flash-Next cookbook; NVFP4 on Blackwell.
- **exllamav3:** has `architecture/qwen4_exp.py` and `qwen4_exp_mtp.py` [V GitHub code search]. Its README lists
  "Qwen 3.8-Flash-Next ✓", "Flexible tensor-parallel and expert-parallel inference", CPU offloading, and "Continuous,
  dynamic batching, speculative decoding" [V `web/gh/exllamav3_README.md`]. Releases:
  - 1.6.2 (10-14) added "Faster CPU offloading" and "TP models with DFlash2 drafters";
  - 1.6.5 (10-25) added faster loading "when offloading experts".
- **Merlin 3.0.0** (vLLM 0.32 fork for sm80/86/89) ships a Flash-Next recipe [V 10-24 harvest
  `../../work_2026-10-24/gold/kaggle_assets/datasets/github_halt95_merlin-engine/`]:
  - 4x24 GB, PCIe P2P;
  - 96 GB host-RAM allocation (the n-gram table alone ~47.7 GiB);
  - ~115 GiB checkpoint;
  - "Tested: 4x CMP 170HX"; Ada profiles untested.

**Throughput on L4 / sm89 / 4x24 GB (nothing measured on L4 by anyone public):**
- **Merlin README, 4x RTX 3090 (936 GB/s; an L4 has 300 GB/s) [V file, author-measured]:**

  | | Flash-Next W4A16 | 27B W4A16 TP4 |
  |---|---|---|
  | KV pool | 924,993 | 2,012,105 |
  | Decode, 1 stream (4K/131K/262K) | 168 / 170 / 184 | 250 / 235 / 215 |
  | **8 agents, tok/s** | **638** | **752** |

  So on 4x24 GB the MoE is **not faster** than the dense 27B and has half the KV pool.
  - Side note for `../quant/QUANT_PLAN.md` (27B, not Flash-Next): on cards without P2P, "several one-GPU 27B servers give
    more total throughput". On 4x CMP 170HX, 8 agents at 16K measured 873 tok/s with `--tp 1 --instances 4`, 523 with
    two TP2 servers and 371 with one TP4 server; 4x RTX 4090 "showed the same order for prefill" [V README lines
    214-217, author claim]. Whether Kaggle's L4s have P2P is unknown [U]. A single L4 holds 17 GB of W4A16 weights with
    little KV left.
- **Our 10-23 bandwidth model [M, `../../work_2026-10-23/research2/skeptic_flashnext/fn_check_output.txt`]:**
  - Flash-Next / 27B tokens per byte = 0.90-1.02.
  - About 68.6 GiB of weights stay on GPU, leaving ~16 GiB for KV, so ~12-14 sequences at 69K context.
- Darren (#3), 10-04: "4 L4 seems to be very slow when running these models due to lower bandwidth and slow gpu
  communication" [V forum text]. Adarsh (#110), 10-18: Flash-Next "hasn't worked out that well for me" on L4 [V].
- **The exception is a 3-bit build [M]:**
  - kibuna's EXL3 3.05 bpw puts ~52 GB of weights on GPU, against ~72.6 GB for W4A16, so ~2x the KV room.
  - Bytes read per token also drop by ~25-30%, if exllamav3 TP on L4 is efficient (unknown) and 3-bit quality holds (unknown).

### 7.6 ARC-AGI-2 quality and tokens, Flash-Next vs 27B

- **No official ARC-AGI-2 score for Flash-Next.** ARC Prize's own leaderboard data has Qwen3.8-27B only [V
  `web/arcprize/evaluations.json`, generated 10-21]:

  | Qwen3.8-27B effort | ARC-AGI-2 semi-private | $/task | Public eval |
  |---|---|---|---|
  | none | 1.5% | | |
  | low | 22.8% | 0.238 | |
  | medium | 13.2% | | |
  | **xhigh** | **42.4%** | **0.447** | 38.75% |

  The Qwen tech report has no ARC result [V `web/qwen_tr/tech_report.txt`].
- **Artificial Analysis, same harness, Flash-Next (default) vs 27B (Xhigh)** [V WebFetch of
  artificialanalysis.ai/models/comparisons/qwen3-8-flash-next-vs-qwen3-8-27b]:

  | | Flash-Next | 27B (Xhigh) |
  |---|---|---|
  | Intelligence Index | **40** | 34 |
  | HLE | 38% | 34% |
  | SciCode | 51% | 47% |
  | Terminal-Bench 4.0 | 25% | 6% |
  | AA-LCR | 80% | 82% |
  | Output tokens / task | **108k** | 67k |
  | Reasoning tokens / task | 72k | 48k |

  So Flash-Next is better per task but spends ~1.5-1.6x more tokens. Per token on AA, the 27B at xhigh is roughly equal
  or better (34/67k vs 40/108k) [M].
- **Model card (Flash-Next vs 27B):** GPQA-D 91.7 vs 89.2, HLE 35.9 vs 30.8, LiveCodeBench v6 91.9 vs 90.3 [V].
- **Competition-hardware evidence:**
  - Hiểu Vy (#57, 10-10): 8.61 with "Qwen Flash" vs 26.81 with 27B on the LB [U, 748082; setup unknown].
  - amn (#10, 10-18): "FN with an acceleration (eg. quant?) might reach a better score ... by letting it work as an agent" [U].
  - da-fr (ARC-3): Flash-Next > 27B "substantial improvement" [V WRITEUP]. That is ARC-3 on RTX Pro 6000 (1.8 TB/s, 96 GB on one card).
- **Bottom line [M]:**
  - On 4xL4 the per-token quality gain is unproven for ARC-AGI-2. Tokens per task go up ~1.5x and serving throughput is at
    best equal, so solves per GPU-hour are ~0.7-1.1x the 27B with stock W4A16.
  - The upside cases are an aggressive quant (3-bit EXL3), or a multi-turn harness where Flash-Next's agentic strength
    (Terminal-Bench 25 vs 6) shows. Both are unmeasured by us.

---------------------------------------------------------------------------------------------------------------------

## 8. Flash-Next: go / no-go inputs (one screen)

| Input | Value | Tag |
|---|---|---|
| Model size | 125B MoE (6B active) + 51B n-gram embedding + 4B MTP, ~180B stored; BF16 360 GB, FP8 185.5 GB | V |
| Quant for 4xL4 + vLLM | **W4A16 with FP8 PLE**: halt95 Merlin (123.7 GB) or albucino W4A16-FP8PLE (128.9 GB). About 72.6 GB stays on GPU; the 51.2 GB FP8 n-gram table goes to host RAM via `--engram-config '{"cpu_offload":true}'` | V sizes; fit is M |
| Kaggle mirror | Model **`dfranzen/albucino-qwen3.8-flash-next-w4a16-fp8ple`** (transformers/default/1, 124.8 GB, 10-12), or Dataset `nischaydnk/qwen38-flash-next-w4a16-merlin-weights` (~115 GiB, 10-23). The BF16-PLE Intel build is `dfranzen/intel-qwen3.8-flash-next-w4a16-autoround` (181 GB, 156 notebooks). A 3-bit alternative is Dataset `kibuna/qw-mirror-d` (EXL3 3.05 bpw, ~85 GB, exllamav3 only) | V |
| vLLM 0.27.1 | **No.** No Qwen4Exp class; it predates the model. Needs >= 0.30.0 (recipe), >= 0.31.0 for AutoRound/INC, Merlin 0.32 fork for tuned sm89; or SGLang, or exllamav3 >= 1.6.x. **This means a new engine bundle**, and PP must be 1 in stock vLLM | V |
| MTP | Native MTP only (no DFlash2/EAGLE in vLLM for Qwen4Exp); recipe uses k=3; untested on sm89 by anyone public | V / U |
| Licence | Qwen Community License 1.0, not OSI. Prize eligibility unanswered (host 10-16: "cannot offer any guidance"); 752709 open. Medals unaffected | V |
| ARC-AGI-2 quality per token vs 27B | **No ARC-AGI-2 measurement exists.** AA: index 40 vs 34 but 108k vs 67k tokens/task. 4x3090 throughput 638 vs 752 tok/s (8 agents), KV 0.92M vs 2.0M. One forum report 8.61 vs 26.81 [U] | V / U |
| Who runs it on 4xL4 | #20 kibuna (EXL3 3.05 bpw + exllamav3, and IQ3_XXS GGUF, plus 27B INT4/FP8), #42 codjjj (Merlin FN), #47 Khaotic (FP8 + INT4 experts "built for 4x L4"), #48 Nischay (Merlin FN, plus ThinkingCap 27B FP8), #36 dfranzen (Intel W4A16), #17 andy2709 (~180 GB read). The 27B side: #10 amn (27B FP8 + DFlash2/DSpark on Merlin), #2 Yi-Chia (own OPD 32B W4A16 + DFlash drafter). Which model produced each score is unknown | V assets / U attribution |
| Load time | ~115-185 GB to mount; 12-30 min to ready this week (ARC-3 report) | U |
| Verdict input [M] | Expected gain from a blind port in 5 slots is about 0 to negative. Only a rental A/B (FN W4A16 on vLLM 0.32 or Merlin vs 27B FP8 on the same Mode R harness, solves per engine-hour on 4xL4) could justify it | M |
