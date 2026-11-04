# EXP-2b pre-registration (written 2026-10-27 ~04:15 UTC, while EXP-2 is still running)

Written after seeing 19/43 EXP-2 tasks and before the EXP-2 verdict or any EXP-2b token.

## Why
EXP-2 (Mode A, preserve-thinking transcript, prefix caching) loses big-grid tasks to the 81.9K window. 8 of the
first 19 tasks failed with "prompt of 81944 tokens leaves no room". Their transcripts were ~80% preserved reasoning
(about 55K completion tokens against 1-9K of tool output). After the first refusal, every remaining turn AND the forced
final submit were refused, so the task ended with no answer.

There is also a separate bug: the forced final submit in transcript mode appended its user turn after an open
`<|im_start|>assistant\n<think>\n`, which makes the prompt malformed.

These are mechanical failures, not a tuning knob. EXP-2b measures Mode A with both fixed.

## What changes (harness sha256 c712fe8b, flag --a-compact; without the flag, EXP-2 code paths are unchanged)
1. Compaction: before each turn, if prompt + A_COMPACT_ROOM (16384 + 3072 + 512 = 19968) > ctx (81904), the
   message list is re-rendered with every earlier `reasoning_content` dropped. Code, tool calls and tool output stay.
   The prefix cache restarts from the compacted prompt.
2. A request refused with HTTP 400 (no room) ends the turn loop instead of burning the remaining turns.
3. The final submit drops the dangling generation prompt, and is compacted the same way if it does not fit.
4. Replayed (--resume cache) request records now keep usage_cached_tokens. This is logging only.

Everything else is identical to EXP-2:
- same 43 tasks / 48 NVARC-failed eval2 outputs;
- same box (RTX PRO 6000, TP1, MTP 2) and E1 engine flags (prefix caching, mamba align);
- 12 turns, 96K token budget, concurrency 20, temperature, template.

## Replay design (no re-roll bias)
EXP-2b runs with --resume over a COPY of EXP-2's requests log. The CompletionCache serves EXP-2's own completions
for every prompt that is byte-identical, so each task replays its EXP-2 trajectory up to the first point where the
EXP-2b policy diverges (a compaction trigger or the final-submit prompt), then samples fresh.

Each task's trajectory is therefore one valid sample of the EXP-2b policy. Failed tasks are NOT re-rolled from
scratch, which would bias toward success. Tasks that EXP-2 solved before any divergence point replay to the same
result. Replayed tokens count in DET exactly as generated ones (usage from the original records), and their cached
prompt tokens count as cached, as in EXP-2.

## Cost metric and gates (identical to EXP2_PREREG.md)
DET_A = generated + 0.17 x (prompt_tokens - cached_tokens) per task. Baseline G2c 15/48 at 3.067M DET.

CONTINUE to a v8-A notebook only if ALL:
  1. H_deploy_A >= 18/48
  2. rho_A >= 1.25 (cache-aware DET)
  3. verified precision >= 0.6
  4. unrecovered garbage responses = 0 (context-overflow refusals counted separately) and prefix-cache hit
     rate >= 60% from turn 2
Plus a mechanical check, which is not a gate but must hold for the run to be valid: no task ends with "leaves no
room" refusals on a turn after a compaction was possible.

If EXP-2b fails any gate, the gold track STOPS for good. No further Mode A variants. Spend the remaining budget on
MEAS-1 (A1 abort rule) and L4 FP8 tuning.

If EXP-2 itself passes all gates, EXP-2b still runs: it is the configuration v8-A would ship, and it is cheap.
