# 166th place (silver range): NVARC first, then Qwen3.8-27B on the outputs NVARC doubts

![The 12-hour pipeline: NVARC for 420 minutes, then Qwen3.8-27B on the outputs NVARC is unsure about](docs/images/cover_pipeline.png)

I finished **166th of 3,543 on the private leaderboard** with 28.06, inside the silver range. My best public score was
34.86 (152nd). This was a solo entry, and everything I built is open in
[the GitHub repository](https://github.com/eeshsaxena/arc-prize-2026-arc-agi-2): the notebook builder, the stage
scripts, the tests and a long research log.

This write-up is also [posted on Kaggle](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/166th-place-silver-nvarc-first-qwen3-8-27b-on),
linked to my leaderboard entry. It explains what I built, the one bug fix that mattered more than any idea, what didn't work, and what I
learned from reading the top solutions after the deadline.

## The idea in one paragraph

NVARC, last year's winning recipe, is very good at the ARC tasks it is sure about and much weaker on the rest. Its vote
count tells you which is which. So I let NVARC run first for seven hours, then spent the remaining time running a large
reasoning model, Qwen3.8-27B, only on the outputs where NVARC's best answer had few votes. NVARC keeps its first
attempt, and Qwen's answer goes into the second. Where NVARC had nothing at all, Qwen's answer becomes the first attempt.

## How the score moved

![Public and private score of every submission](docs/images/results_public_private.png)

| Submission | What changed | Public | Private |
|---|---|---|---|
| v2 | NVARC reproduced on 4× L4, writing `submission.json` as it goes | 30.14 | 22.92 |
| v3 | cheapest tasks first, plus a bounded second pass | 28.06 | 22.08 |
| hybrid v3 | NVARC for 330 min, then Qwen3.8-27B with a 45K thinking cap | 31.53 | 25.14 |
| v5 | the context-overflow fix (below), NVARC 420 min, 60K cap | 34.44 | **28.75** |
| **v7** | v5 plus a local copy of the model and a stricter merge rule | 34.72 | **28.06 (final)** |
| v7, 2nd run | exactly the same notebook, run again | 34.86 | 24.72 |
| v7.3 | a different routing rule and an earlier forced answer | 33.19 | 26.81 |
| v7.3p | v7.3 with a data-path fix | 34.03 | 25.97 |

Two things in that table surprised me. Every entry dropped between 5.7 and 10.1 points from public to private. And the
same v7 notebook scored 28.06 on one run and 24.72 on the next. That spread is pure sampling noise, and it is bigger
than most of the improvements I was chasing. My best private entry, v5, wasn't one of my two final picks, because I
picked on public score.

## Stage 1: NVARC

I started by reproducing NVARC's public notebooks on Kaggle. Stock NVARC averages about 29 public across reruns, with a
spread of about 1.7, so my first job was making it reliable rather than better.

My very first submission errored because the notebook only wrote `submission.json` at the very end and ran out of time.
After that, a background loop wrote a complete file every few minutes, so a timeout could never again cost the whole
run. I also ran tasks cheapest-first. On the public eval set, 30 of NVARC's 33 solved outputs come from the first half of
its work in that order, so I could stop it at 420 minutes, lose one or two solves, and hand five hours to the big model.

## Stage 2: Qwen3.8-27B on four L4s, offline

Getting a 27B model to run at all took most of the effort.

vLLM 0.27.1 needs Python 3.12, and the NVARC image ships 3.11. I packaged a standalone Python 3.12 and a wheelhouse as a
private Kaggle dataset, and the notebook builds the environment in the background while NVARC is still running. On L4s
the FP8 attention path in FlashInfer crashes, so everything, including the speculative-decoding drafter, runs on the
Triton backend, with an FP8 KV cache and tensor parallelism across the four GPUs. Multi-token prediction with two draft
tokens was the sweet spot: 400 tok/s at long context on a rented 4× L4 versus 270 without it. On Kaggle I measured about
340 tok/s. Some Kaggle machines have slow model storage, so while NVARC runs, a background job also copies the 31 GB
model to local disk and the server loads it from there.

**Routing.** Qwen only sees outputs where NVARC is unsure. When I measured Qwen on outputs NVARC had failed, it solved
32% of those where NVARC had a low-vote candidate, but only 18% of those where NVARC had no candidate at all. So the
queue goes fewest votes first, then the no-candidate outputs, with short prompts first inside each group.

**Forced commit.** At high effort, Qwen often thinks for longer than I can afford. When a trace hits the cap, I close
the thinking block and ask for an answer with a fixed budget instead of throwing the trace away. In an early test this
alone took 4 solves to 9 out of 30. To choose the cap, I replayed saved traces cut at different lengths, and the curve
never flattened:

![Solve rate by thinking cap](docs/images/thinking_cap_curve.png)

So I used the biggest cap that fit the context window: 60K tokens.

## The bug that mattered most

The largest single gain came from fixing a silent failure, not from an idea. In hybrid v4 the forced-answer request (the
prompt, a 60K-token trace and the answer budget) could be longer than the server's context window. vLLM rejected it
with an HTTP 400, my client read that as an empty answer, and nothing showed up in the logs. An offline check showed
that every forced answer in v4 would have overflowed.

v5 clamps each request to the window and raises the window to 81,920 tokens. On the eval set, 161 of 167 outputs still
get the full 60K of thinking, and every one keeps at least 6,144 tokens to answer. It also logs every HTTP error. Public
went from 31.53 to 34.44.

## What didn't work

- **A symbolic program search** that I wrote early on solved 0 of the 120 public eval tasks.
- **TRM as a second model** helped only as a gap-filler for blank outputs (+2 locally) and hurt when merged fully.
- **Training NVARC further on synthetic tasks.** I generated about 450K tasks and filtered them by difficulty, and the
  eval loss got worse. The tasks were too easy for the model. The 3rd-place public team later found the same thing:
  variety of rules matters, difficulty doesn't.
- **The v7.3 changes** passed my offline checks and then scored lower on both leaderboards.
- **A code-writing harness.** I built and tested one offline (Qwen writes `transform()`, runs it on the training pairs,
  gets the cell differences back and retries) but never got GPU time to run it before the deadline.

## What the top teams did differently

Reading the winning write-ups afterwards was humbling and very clarifying. My notes, with links to each write-up, are in
[FORUM_INSIGHTS.md](FORUM_INSIGHTS.md). The short version:

They used a much bigger general model, mostly Qwen3.8-Flash-Next, a mixture-of-experts model, compressed hard enough to
fit four L4s. They ran it as a code agent: it writes a Python program, runs it on the training pairs, and only a program
that reproduces every example counts. At the same token budget, that beat answering directly by 13 to 25 points in their
measurements. And they rebuilt the serving stack until it produced over 1,000 tokens per second:

![Throughput comparison](docs/images/throughput_comparison.png)

One team measured my exact model as a code agent on L4s and saw its speed collapse from 725 to 129 tok/s as the
conversation grew. So my planned next step would have hit a wall. Flash-Next was released late, and several of the top
teams switched to it only in the final week or two. The single most important decision of the competition was a model
switch that I didn't make.

## What I'd do next time

1. Re-test new open models as soon as they come out, at an equal token budget, even late in the competition.
2. Treat tokens per second on Kaggle's own hardware as the main metric from day one.
3. Let code check the answer instead of asking the model to check grids cell by cell in its head. My forced answer was
   a workaround for traces that never converged.
4. Choose final submissions from repeated runs and paired offline tests, not from a single public score.
5. Hunt for silent failures before tuning anything. My best change was a bug fix.

## Thanks

To the NVARC team ([github.com/1ytic/NVARC](https://github.com/1ytic/NVARC)) and to sorokin and cpmpml for their public
notebooks, models and datasets, which my notebooks build on. To the TRM authors (Samsung SAIL Montreal), the Qwen team,
and the vLLM project. And to everyone on the forum who shared measurements during the competition and wrote up their
solutions afterwards. I learned a lot from both.
