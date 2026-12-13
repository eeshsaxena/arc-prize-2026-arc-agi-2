# Post-competition forum insights (read 2026-12-13)

What the top of the ARC Prize 2026 / ARC-AGI-2 leaderboard did, from the solution write-ups on the Kaggle forum, and how
it compares with our 166th-place NVARC + Qwen3.8-27B hybrid. Numbers are as the authors reported them.

## Sources

| Write-up | Author | Final place (Kaggle label) | Public LB |
|---|---|---|---|
| [Public 2nd: Engineering Reasoning Agents](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-2nd-place-engineering-reasonin) | Yi-Chia Chen | **1st private (91.25)** | 87.22 |
| [Scaling Qwen 3.8 Flash-Next and Dots-3 Note to >1,100 tok/s](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/solution-scaling-qwen-3-8-flash-next-and-dots-3) | mp | 4th | 75.69 |
| [Public 3rd Place Solution](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-3rd-place-solution) | Darragh and team | 6th | 83.89 |
| [The curse of good start](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/755217) | CPMP | 6th | (same team) |
| [Qwen 3.8 Flash Next is All you Need](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/Domdolus-Tolus-Solution) | Darren Amadeus Martin | 11th | |
| [Public 5th: Fit the Whale In (DeepSeek V4.1 Flash)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/fit-the-whale-in-running-deepseek-v4-1-flash-on-4) | Bushi Liu, Mutian Hong | 13th | 81.81 |
| [13th public: DeepSeek-748B at 600 TPS on 4xL4](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/deepseek-v4-1-flash) | Nguyen, Chan Kha Vu | 20th | 76.25 |

## 1. The winning recipe: a big general model, compressed, running a code agent

Every top write-up runs the same shape:

1. **Take the strongest open general model**, usually Qwen3.8-Flash-Next (a ~125B MoE), or DeepSeek V4.1 Flash (748B).
2. **Make it fit 4x L4.** They prune routed experts (320 of 512 kept for Flash-Next; 128 of 384 for DeepSeek), quantize
   to 2-4 bits with GPTQ, and move huge embedding / n-gram / Engram tables to host RAM.
3. **Repair the damage.** The methods were distillation from the full model, on-policy RL that trains only quantization
   scales and router rows, or SFT on the full model's verified traces. Pruning scores must protect the experts that
   emit tool-call and `</think>` tokens, or the agent loses its tool-call format first.
4. **Run it as a Python REPL agent.** The model writes `transform()`/`solve()`, runs it on the training pairs, and only a
   program that reproduces every demonstration counts. Answers come back as program output, so the model never retypes
   a 30x30 grid.
5. **Serve it fast with a heavily modified engine** (SGLang or vLLM forks): host-memory collectives, server-side
   sessions that keep recurrent state across tool calls, trained draft heads, 48-128 concurrent sessions.

The 1st-place private entry (91.25) added two independent solver agents per task plus a refiner that inspects both
workspaces. In paired local tests the second solver was worth about +6.1 points and the refiner another +4.6. Each solver
had a 200k generated-token budget and the run averaged about 1,240 tok/s end to end.

## 2. Throughput is accuracy

- mp (4th): "accuracy is a function of tokens". Releases replayed at equal tokens fall on one accuracy curve. A
  release that looked +14.5 better locally had used 51% more tokens; at equal tokens it was +4.8.
- On Kaggle's 4x L4 they reached 1,087-1,120 tok/s, where stock vLLM gave 140-310. Each extra 100 tok/s bought every
  test input about 12k more tokens over the run.
- Failed sessions are what cost: 29% of sessions consumed 47% of all tokens, running to the cap without a verified
  program.
- Kaggle's L4s sit on PCIe Gen3, in two pairs sharing one x16 uplink. Peer-to-peer goes through the host at 0.8-4.6
  GB/s, so host-memory all-reduce in int8 beat NCCL.

**For us:** we ran ~340 tok/s on Kaggle with stock vLLM 0.27.1. The top band spent most of its effort on a 3x faster
engine, not on prompts.

## 3. Direct reasoning loses to a REPL agent at equal tokens

- mp, pass@2 at 100k tokens per input on 40 held-out tasks: Flash-Next as a REPL agent 70.9, Dots3-Note answering
  directly 57.1, Flash-Next answering directly 45.9.
- Bushi Liu, DeepSeek on eval120: native long thinking reached p@1 ~56 at a 64k cap and ~73 at 128k+, while the tool
  harness reached 78.2 at about 68k output tokens per task. Correct generations had a median of 46k tokens; wrong ones,
  81k. Long traces are long because they fail to converge.
- Their trace analysis: most thinking tokens went into checking grids cell by cell inside the chain of thought, and only
  5% into code. The fix was to state a rule, then verify it with one tool call.

**For us:** this matches our own data exactly. Our natural finishes were 64% correct at ~33K tokens, and our forced
commits only 12%. We extracted value from the long tail with forced commits; the top band avoided the tail with code
verification.

## 4. Qwen3.8-27B was the wrong engine for a harness on L4

mp measured it directly: Qwen3.8-27B as a REPL agent scored 33.75 on their 40-task set, and on 4x L4 its decode
collapsed from 725 to 129 tok/s as contexts grew. Flash-Next, a sparse MoE, served at 1,000+ tok/s on the same hardware
once compressed.

**For us:** our planned "gold track" (a Mode R code harness on the same 27B server) would likely have hit this wall. The
lever was the model choice: Flash-Next was released late, and several top teams (mp, CPMP's team, the 11th-place team)
say they switched to it only in the last 1-2 weeks.

## 5. The specialist route plateaued (but not at 30)

- CPMP's team got 77.08 public with NVARC's Qwen3-4B ("we trained it better") and 81.39 without Flash-Next. Their 3rd
  public entry: Qwen3.8-27B with full SFT on ~6M synthetic puzzles plus NVARC-style per-task LoRA TTFT (81.39 in about 8 h),
  then a pruned Flash-Next agent on the 27B's least-confident 20% of outputs (83.89). Structurally this is our hybrid,
  done with a much stronger first stage.
- Their data lessons: rule diversity beat difficulty ("training only on the hardest puzzles did not help"), and
  regenerating NVARC's puzzles with an agent that executes and tests its generator code raised their score from ~28% to
  38%. Our difficulty-filtered continued SFT failed for the same reason.
- The 20th-place team's NVARC 4B runs plateaued at 30-37 over two months and 55 scored runs. Adding a 27B general model
  behind a router lifted them to 50.14, and pruned DeepSeek to 76.25 in 10 days.
- CPMP: leading for months made the team late to switch models.

## 6. Noise, seeds and picks

- 1st place: five runs of the same notebook scored 84.31-87.22 public (mean 85.64).
- 13th place: the same version moved 2-5 points between seeds. They required at least 4 seeds and paired comparisons
  for every candidate, and treated anything under about 3 points as noise. A version that looked best on 2 seeds fell
  back on 4.
- Our public-to-private drop (every entry lost 5.7 to 10.1 points) was not universal: the 1st-place entry went from 87.22
  public to 91.25 private. We cannot tell from the public data whether the private half was harder for NVARC-style
  models or whether our draws were simply unlucky.

## 7. Small tricks worth stealing

- **Pseudo-@2:** ask the agent for a second answer from "the strongest competing rule you considered". Two guesses
  for the wall-clock cost of one.
- **Free host-side check:** re-run every candidate program on the training inputs in a fresh process and rank
  train-passing answers first. It costs no model tokens.
- **Budget notes in every tool result** (calls and tokens left, then "stop exploring and submit" under 20%), plus
  forced-answer waves before the 12 h deadline.
- **Effort header:** a "Reasoning Effort: Minimal" system header shortened DeepSeek traces without costing accuracy.
- **Cost:** the 11th-place team built a 2-bit Flash-Next REPL pipeline mostly with Claude Code plus Colab, for about $350
  in total.

## What we would do differently

1. Track model releases weekly and re-run the equal-token comparison (direct vs REPL, 27B vs MoE) as soon as a new open
   model appears. The decisive change of the year was a model release three weeks before the deadline.
2. Treat throughput as the main metric from day one: measure tokens/s on Kaggle's own 4x L4 and invest in the engine.
3. Verify with code, not with chain-of-thought. Our forced-commit trick was a workaround for non-converging traces.
4. Pick finals by repeated seeds and paired offline tests, never by one public score.
