# ResearchForge v0.3.0: assessment for our ARC-AGI-2 push

## Bottom line

Don't connect ResearchForge's experiment engine to the ARC pipeline. It has four problems for us:

- **Weak improvement rule.** A change counts as better if it beats the baseline by any amount. A change that does nothing still passes about 20 to 33% of the time.
- **High cost.** Each idea we test turns into roughly 4 to 11 runs, and each run takes hours on a V100 the RSNA work also needs.
- **No GPU in its sandboxed mode.** Its locked-down Docker mode can't see the GPU, so GPU work has to use a mode that runs AI-written code with no restrictions.
- **Wrong target.** It can't measure the real metric, which is the hidden Kaggle LB.

What I recommend instead:

1. Keep using research mode the way we did on 0.2.0. There is no need to upgrade.
2. Write our own short script (about 150 lines) that compares runs output by output with a proper significance test.
3. Do the zero-GPU checks first (section 5) before spending any compute.

---

## 1. What it is now, and what changed since 0.2.0

ResearchForge is a local command-line tool (Apache-2.0, Python 3.12 or newer, Linux/Mac only) that wraps a strict procedure around an AI assistant. It has three parts:

- **Research mode.** It searches arXiv, removes duplicates, and ranks papers by keyword similarity, with no model call. It then imports AI-written landscape and hypotheses YAML files and checks them against a schema. This is the only part we used.
- **Experiment mode.** You write a fixed contract file (`researchforge.yaml`, locked by a hash), freeze a baseline, and import plans of code-change variants. Each variant runs in its own git worktree through screening, then a full run, then repeat runs. Winners can be shipped to a local branch.
- **`autorun`.** An automatic loop that picks which hypothesis to try on which existing result, plans the changes with an LLM, runs them, and generates new hypotheses when it runs out.

**New in 0.3.0** (CHANGELOG lines 3 to 74):

- `autorun --dry-run`: previews the next step without calling an AI.
- `experiment plan --parent`: builds a new plan on top of an earlier experiment.
- Lazy provider resolution: it only looks for an API key when it actually needs one.
- A new autorun skill (step-by-step instructions it installs for Claude Code), plus matching Cursor rules.
- Time and token-cost charts on the dashboard.
- Database schema 8.

**Nothing in research mode changed**, so upgrading the box from 0.2.0 buys us nothing for the way we use it.

---

## 2. How it decides something is an improvement, and whether that works for us

**The mechanics** (the comparisons below are at the cited lines; this session spot-checked `experiments.py:373`, `validation.py:48` and `autorun/cli.py:191`):

- **Full run.** A variant is marked PROMISING if one run beats the frozen baseline: `candidate > base_value` (`execution/experiments.py:373`, `_full_decision`). There is no margin, and it is never compared with the experiment it was built on.
- **Validation.** `summarize_validation` (`execution/validation.py`) reruns the variant `repeat_finalists` times (default 3; `--n` can lower it to 1). It is VALIDATED only if every repeat strictly beats the baseline (`_improved`, `validation.py:48`).
  - The only noise control is the optional `--stdev-max` flag. It caps how spread out the repeats are, doesn't depend on the size of the gain, and cannot trigger at n=1.
- **Baseline repeats are averaged, but their spread is ignored.** `baseline run --n-runs` stores the mean as the reference. The spread is computed and printed, but no decision uses it (`execution/baseline.py`, `domain/baseline.py BaselineRepeats`).
- **Holes in the process:**
  - **Retry until it passes.** An unconfirmed result goes back to PROMISING and can be validated again, and only the newest batch of repeats counts (`validate_run`).
  - **`autorun` never validates.** It builds new work on single-run wins (`autorun/engine.py get_current_best`).
  - **Inherited credit.** A hypothesis gets credit for gains it inherited from the experiment it was built on (`autorun/frontier.py _record`).
  - **Ranking uses the luckiest run.** Candidates are ordered by their single full-run value (`execution/ranking.py`).
  - **No correction for testing many ideas at once.** All variants in a plan (up to 8 by default) are compared against the same baseline number.

**What the numbers say for us:**

- **A change that does nothing still validates with probability 1/(n+2).** That is 33%, 25% and 20% for n = 1, 2 and 3.
  - With 8 such variants in one plan, there is about a 47% chance that at least one gets VALIDATED at the default n=3.
  - A real gain of one standard deviation validates only about 50 to 67% of the time.
- **Same-family public notebooks score 30.14 to 33.89.** That spread suggests one run varies by roughly ±1.2 to 1.6 LB points.
- **1 LB point is only about 1.7 of the 172 eval2 outputs.**
- **An exact paired test (McNemar) is the right check for "candidate vs baseline on the same outputs", and even it struggles here:**
  - A net gain of +3 outputs with no losses gives only p = 0.125.
  - To reach p ≈ 0.03 you need about 5 wins and 0 losses.
- **The fast benchmark has little room and gives no repeat evidence.** Re-selecting from cached candidate dumps takes seconds, but it is at 33 of 172 against a ceiling of 37, so at most +4 outputs. It is also deterministic, so a VALIDATED verdict there amounts to one draw. RF's own README admits seeded repeats only show "determinism, not robustness" (L171 to 178).

**Verdict on the rule:** as shipped it can't be trusted for our metric. It would certify noise, and we would then spend 12-hour Kaggle runs on that noise.

---

## 3. Security verdict for the shared box

**Installing it is safe:**

- Pure-Python package, no install hooks, nothing runs when it is imported.
- No telemetry: the only hard-coded outbound address is `export.arxiv.org`.
- Local analytics are off by default (`analytics/service.py`).

**Running research mode is safe if you take these precautions:**

1. **Install into its own venv, without the `[serve]` or `[dev]` extras.** Confirm that `python -c "import uvicorn"` fails in that venv. Otherwise almost every command quietly starts a server on 127.0.0.1:9000 that has no login and exposes all project data to every other user on the box (`cli.py:99`, `server/monitor.py ensure_hub`).
2. **Set these in the shell:**
   - `export RESEARCHFORGE_NO_HUB=1`
   - `umask 077`
   - `export RESEARCHFORGE_HOME=$PWD/.rfhome`, then create the "skills offer answered" marker file there. Otherwise the first interactive command offers, defaulting to Yes, to install 13 skills into `~/.claude/skills` (`cli.py _offer_skills_once`).
3. **Run it with the provider API keys removed:** `env -u ANTHROPIC_API_KEY -u GEMINI_API_KEY -u GOOGLE_API_KEY -u OPENAI_API_KEY -u RESEARCHFORGE_LLM`. Also pass explicit `-q` queries. If any key is set, `research search` sends your project details to an LLM without asking (`research/cli.py:97-117`).
4. **Don't use** `--user` installs, `serve --host`, or `gh` authentication on the box.

**Running the experiment engine on the shared box is not safe:**

- **AI-written code runs unrestricted.** GPU work has to use venv mode. In that mode AI-written changes, and environment variables set by the AI that are never checked (`experiments/importers.py`), run as your user. They can read `~/.kaggle/kaggle.json` and `~/.ssh` and reach the network freely, because `network.mode` is ignored in venv mode (`execution/venv_exec.py`).
- **Docker mode can't help.** It has no `--gpus` flag anywhere in the code (`execution/docker_exec.py docker_run_argv`).
- **The approval gates leak:**
  - `autorun --json` turns off the only approval prompt (`autorun/cli.py:191`).
  - After the first plan, everything runs without approval.
  - `baseline run` auto-recovery is on by default. It can rewrite and re-approve the contract with no human, install CPU-only torch when it sees "cuda" in an error, or switch the project to Docker mode (`execution/setup_recovery.py`, `execution/cli.py _try_docker_escalation`).

---

## 4. Use it or not: weighing advocate and skeptic

**The advocate's best idea is real.** Put the significance test inside the primary metric: report "reference score + the lower confidence bound (LCB) of the gain on the same outputs". RF's bare `>` then effectively means "the lower confidence bound of the gain is above 0". Add:

- a generation cache so baseline runs cost seconds,
- paired seeds, i.e. the same seeds for candidate and reference,
- a projected-Kaggle-hours hard limit that fails the run when exceeded.

That fixes most of RF's statistical problems without patching RF. The advocate's own estimate is about +1 LB point at the center (range -0.5 to +3) for about 100 V100-hours (range 60 to 200).

**But almost all of that value comes from our evaluator, not from RF.** What RF adds on top is bookkeeping, a protected scorer, and worktree isolation. What it costs:

- a new venv for every run,
- a screening baseline re-run on every plan,
- an approval typed into a real terminal for every plan,
- the 0.3.0 upgrade plus moving the database to the new schema,
- the risks of running unrestricted code (section 3),
- V100 time taken from RSNA, which merges 10-15 with the deadline 10-22, and where the box is never supposed to sit idle.

**The skeptic is right on the decisive points.** Gains of 1 to 3 points are at or below what eval2 can resolve, and RF can't touch the real Kaggle LB.

**Verdict: don't use the experiment engine. Use it narrowly or not at all.** Take the advocate's evaluator design and the skeptic's paired script, and build them without RF.

---

## 5. The narrow use worth doing

**A. Research mode, as before.** Stay on 0.2.0 and follow the precautions in section 3. Use it only when the box has internet, and keep the hypothesis list in our own notes.

**B. Build our own paired evaluator (about 150 lines, no RF).** It should:

- **Score each output against the cached baseline's correctness on that same output,** using an exact McNemar test plus a lower confidence bound from a paired bootstrap, resampled by task.
- **Freeze a split of eval2 into a tune half and a holdout half (split by task hash).** Selection sweeps tune on one half and must not lose on the other.
- **Report a projected Kaggle runtime from counted tokens, not wall-clock time.** Treat a projection over 10.5 h as a fail; this encodes our "a 12 h overrun fails the run" lesson.
- **Keep the scorer out of reach.** Run the pipeline as a separate process that never sees the solutions path, and score only after it exits.

**C. Zero-GPU checks first** (minutes of CPU, no GPU):

1. **Compare configs.** Diff our fork's settings against the 33.89 notebook.
   - If they differ in configuration, adopting theirs is a real gain.
   - If they differ only in seed, re-running just harvests public-LB noise. Don't spend submissions on it.
2. **Find out why some outputs got no candidates.** The advocate cites about 57 of 172. Check the dumps and logs to see whether each is a time skip, a length cap or the decode threshold. The answer decides whether the empty-slot fallback (H1) and the size-aware compute policy (H7) go first.
3. **Run selection variants on the cached pool,** using the evaluator from B and the holdout guard. Expect +0 to 2 outputs at best.
4. **Measure how much the proxy varies between runs:** the baseline at 2 to 3 seeds on a fixed subset, or from cached dumps if they exist. Until that number exists, no tool can say whether a change is real.

**D. GPU experiments, only after C and only when RSNA is not using the box:**

- **Order:** H1 (empty-slot fallback), then H2 (more evaluation-time augmentation: 2, then 4, then 8), then H4 (wider decoding). Each one runs on a fixed dev subset at 2 seeds, gated by the paired lower confidence bound and the runtime projection.
- **Check on Kaggle before submitting.** Do one Kaggle commit run of the finalist (it costs no submissions) to confirm score and runtime on the real 4xL4 hardware, then make one LB submission.
- **Judge memory-heavy settings on Kaggle only.** The V100 has 16 GB and runs fp16; the L4 has 24 GB and runs bf16.

**Expected value, honestly:**

- Steps A through C cost almost nothing, and step C.1 alone could recover a few points if our config differs from the 33.89 notebook.
- Step D might add about 1 LB point, with a range of -0.5 to +3.
- Any single LB change under about 2 points is not evidence of anything.
- None of this approaches the top of the leaderboard (around 83); that needs a different approach entirely.

**What stays manual:** every Kaggle submission and final-submission choice. Never choose a final submission by the highest public score or by an RF "VALIDATED" verdict.