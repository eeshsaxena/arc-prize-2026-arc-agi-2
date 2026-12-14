# ARC Prize 2026 (ARC-AGI-2, Kaggle): working repository

![NVARC for 420 minutes, then Qwen3.8-27B on the outputs NVARC is unsure about](docs/images/cover_pipeline.png)

**Final result: 166th of 3,543 on the private leaderboard (28.06, silver medal).** The solution write-up is in
[SOLUTION.md](SOLUTION.md) and on Kaggle as
[166th place (silver): NVARC first, Qwen3.8-27B on the outputs NVARC doubts](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/166th-place-silver-nvarc-first-qwen3-8-27b-on). What the top teams did, from their write-ups, is in [FORUM_INSIGHTS.md](FORUM_INSIGHTS.md).

Working folder for the [ARC Prize 2026 / ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2) code
competition: solve 240 unseen ARC-AGI-2 tasks offline in one 12 h run on 4x NVIDIA L4, two attempts per test output.
This repository holds **code and notes only**: kernel builders, the Kaggle stage scripts, gates and tests, the submission
driver, research write-ups and the running handoff log. Data, model weights, kernel outputs and caches are not included
(see "Not in this repo").

## Result

| Submission | Kernel | What changed | Public | Private |
|---|---|---|---|---|
| 56179362 | v2 | NVARC 4xL4 reproduction, incremental-flush robustness | 30.14 | 22.92 |
| 56908332 | v3 | cheap-first queue, bounded leftover pass | 28.06 | 22.08 |
| 56925036 | v4h hybrid v3 | NVARC 330 min + Qwen3.8-27B (MTP, forced commit) on low-confidence outputs | 31.53 | 25.14 |
| 57568191 | v4b v5 | stage-2 context overflow fix; NVARC 420 min + Qwen3.8-27B, 60K cap, max-len 81,920, route < 3 votes | 34.44 | 28.75 |
| **57592836** | v4b v7 | v5 + storage insurance + 3-vote merge | 34.72 | **28.06 (final)** |
| 57675966 | v4b v7, draw 2 | same config as 57592836, second draw | **34.86** | 24.72 |
| 57830641 | v7.3 | v7 + route r1 + inline commit (thinking budget) | 33.19 | 26.81 |
| 57868990 | v7.3p | v7.3 + competition path resolved at run time | 34.03 | 25.97 |

**Private: 166th of 3,543 (28.06, inside the silver range).** Public: 152nd of 3,543 on the final public leaderboard
(best entry 34.86). Every entry lost 5.7 to 10.1 points from public to private, and two runs of the same v7 notebook
differed by 3.3 points on private.

![Public and private score of every submission](docs/images/results_public_private.png)

## Final pipeline (v4b v7)

One Kaggle notebook, two stages sharing the 12 h budget:

1. **NVARC stage (first 420 min).** NVARC's 2025 first-place recipe: per-task LoRA test-time fine-tuning of a Qwen3-4B grid
   model with augmentations, then DFS decoding and augmentation voting. It produces two attempts and a vote count for every
   test output.
2. **Qwen3.8-27B-FP8 stage (vLLM 0.27.1 with tensor parallel 4, FP8 KV cache and MTP speculative decoding).** It reruns
   only the outputs where NVARC's top candidate has few votes (fewer than 3 from v5 on), with a 60K-token thinking cap and
   a forced commit when the budget runs out. `work_2026-10-07/hybrid/qwen_phase.py` is the stage script.
   `work_2026-10-07/hybrid/build_hybrid.py` builds the notebook.
3. **Merge.** Where NVARC had a candidate, its attempt 1 is kept and the Qwen answer goes into attempt 2. Where NVARC had
   none, the Qwen answer becomes attempt 1. Under the v6 "3-vote" rule, an attempt 2 backed by 3 or more NVARC votes is
   replaced only by a natural Qwen finish, never by a forced commit.
4. **Storage insurance.** While NVARC runs, a background copy of the 28.75 GiB Qwen model directory to `/tmp` is
   size-verified and used if complete. This guards against the slow-NFS draws reported on the forum.

The step that moved the score most was the v5 fix to the stage-2 context overflow (31.53 to 34.44): forced commits had been
silently overflowing the model context. The plan and the evidence are in `work_2026-10-23/ENDGAME_PLAN_2026-10-23.md`.

## What did not work

- A symbolic program-synthesis engine (`arc/`) scored 0 on the 120 public evaluation tasks. It was kept only as a verifier.
- The v7.3 levers (route r1 and an inline commit under a thinking budget) passed their offline gates, but the public score
  fell (33.19, and 34.03 for the path-fixed rebuild). The 10-31 commit runs decoded about 14% slower than the v7 baseline,
  which suggests slower hosts in those draws.
- v7.4 (rows8 NVARC staging) failed its rows8 benchmark gate (G-R, check R2-3), and the temperature builds failed their
  X1TK gate. Neither was submitted.

## Layout

- `SOLUTION.md`: the solution write-up. `FORUM_INSIGHTS.md`: notes on the top teams' write-ups.
- `docs/images/`: the figures, made by `docs/make_figs.py`.
- `HANDOFF.md`: running handoff log, newest block first (start here). The top entries are the endgame and its submission policy.
- `PLAN.md`, `RESEARCH.md`, `SUBMISSION.md`: September plan, literature notes and the first submission recipe.
- `arc/`, `tools/`, `datagen/`, `run_baseline.py`, `analyze.py`: early work, including the symbolic engine, a two-arm candidate
  ensemble (`arc/ensemble.py`), selection benchmarks and TRM data tools.
- `kaggle/`, `kaggle-notebooks/`, `reference/kernels/`: the NVARC reproduction kernel, plus copies of NVARC's public Kaggle
  notebooks (Qwen arm by `sorokin`, TRM arm by `cpmpml`).
- `work_2026-10-07/`: the hybrid builder and Qwen stage, submit scripts (`hybrid/submit_poller.sh`), Qwen3.8 G2 / G2c
  experiments and reports.
- `work_2026-10-23/`: endgame plan and addendum, the v4b v4 to v7 commit kits and readouts, research and skeptic reviews.
- `work_2026-10-24/`: the "gold" track (port of an open code-mode harness, engine research) and leaderboard evidence.
- `work_2026-10-27/`: the final week. It holds the path-fixed builds (`v7*_build/`, `make_pathfix_builds.py`) and the
  submission driver (`saturday_go.py`, runbook `SATURDAY_RUNBOOK2.md`). It also holds the gate experiments (`exp_*_kaggle/`,
  `x1t_kaggle/`, `forge/nvarc-stage/kaggle_bench/`) and the tests (`v8_tests/`).
- `work_2026-10-30_forge/`, `work_2026-10-30_forum/`: last research round and forum digest.

## Not in this repo

Competition and task data, model weights, pip wheels, kernel outputs and logs, scraped forum or web text, cloned third-party
repositories and all credentials. The `.gitignore` is an allowlist for code and docs. A pre-push audit scanned every file,
including the kit blobs embedded in the kernel scripts, for keys and tokens. It also redacted private host addresses.

## License

The original code and notes in this repository are released under the [MIT License](LICENSE). Third-party code in it keeps
its own license: the NVARC notebook code embedded in the hybrid kernels, the copied public notebooks under `kaggle/` and
`reference/kernels/`, and the vLLM benchmark scripts.

## Credits

- NVARC, the ARC Prize 2025 first-place solution ([github.com/1ytic/NVARC](https://github.com/1ytic/NVARC)), with its public
  Kaggle notebooks, models and datasets. Our hybrid kernels embed code from those notebooks.
- TRM, Tiny Recursive Models ([github.com/SamsungSAILMontreal/TinyRecursiveModels](https://github.com/SamsungSAILMontreal/TinyRecursiveModels)), MIT.
- Qwen3.8-27B by the Qwen team, served with vLLM.
- Forum and public-notebook authors whose findings are cited by topic number in the notes.
