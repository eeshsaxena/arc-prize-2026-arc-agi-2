# EXP-2 pre-registration (written 2026-10-27 ~03:15 UTC, BEFORE any Mode A token is generated)

EXP-1 (Mode R, stateless code chains) = KILL: H_deploy 12/48 vs direct CoT 15/48, rho 0.52.
EXP-2 tests a different hypothesis: Mode A = multi-turn stateful python REPL (inspect grids with code instead of
manual cell bookkeeping), the shape the 45-88 band reportedly runs. Same 43 tasks / 48 NVARC-failed eval2 outputs,
same model (Qwen3.8-27B-FP8), same box (RTX PRO 6000, TP1, MTP 2), harness sha 7fdade94 + a logging-only patch
(usage_cached_tokens). Engine E1 = v5 flags + --enable-prefix-caching --mamba-cache-mode align
--no-async-scheduling --enable-prompt-tokens-details.

Cost metric: DET_A = generated + 0.17 x UNCACHED prompt tokens (prompt_tokens - cached_tokens), summed over every
request of a task. Baseline unchanged: G2c 15/48 at 3.067M DET. rho_A = (H_deploy_A / DET_A) / (15 / 3.067M).

CONTINUE (build a v8-A notebook) only if ALL:
  1. H_deploy_A >= 18/48 (beats direct CoT by >= 3 outputs)
  2. rho_A >= 1.25 (cache-aware DET)
  3. verified precision >= 0.6
  4. unrecovered garbage responses = 0 and prefix-cache hit rate >= 60% from turn 2
Otherwise: STOP the gold track for good; spend the remaining budget on MEAS-1 (A1 abort rule) / L4 FP8 tuning.
Early abort (save money): if after the first 15 code-routed tasks Mode A has < 2 verified programs AND tool-call
format errors > 30% of turns, stop the run.
