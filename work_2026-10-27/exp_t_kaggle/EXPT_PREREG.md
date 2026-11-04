# EXP-T pre-registration: ThinkingCap-Qwen3.8-27B-FP8 as a drop-in for Qwen3.8-27B-FP8

Written 2026-10-27 ~06:00 UTC, before any ThinkingCap token.

## Why
The forum sweep (work_2026-10-27/forum2/FORUM_UPDATE_2026-10-27b.md) found that team #48 (Nischay Dhankhar,
31.39 -> 49.72) mirrors ThinkingCap-Qwen3.8-27B-FP8 on Kaggle. BottleCap's card claims about 37% fewer reasoning
tokens at near-equal accuracy (AIME 98.1 -> 94.3, LiveCodeBench 91.1 -> 91.2). Its effect on ARC is unmeasured.

Our Qwen phase is compute-bound: it covers about 47 of the ~56 one- and two-vote outputs. Equal solves at fewer
tokens therefore turn directly into more covered outputs. It is the same architecture and the same FP8 size, so the
change is the model source plus the model glob, nothing else.

## Protocol
The G2c baseline, unchanged:
- `g2c.py run` on the same 48 NVARC-failed eval2 targets (`g2c_targets.json`);
- prompt = `qwen_phase.build_text` through the model's own chat template, `enable_thinking=True`,
  `reasoning_effort="xhigh"`;
- think cap 61,440, answer cap 4,096, forced commit on length, concurrency 24, temperature 0.6 / top_p 0.95 / top_k 20.

Engine: the v7 server flags on Kaggle 4x L4 (vLLM 0.27.1, TP4, FP8 KV, TRITON_ATTN, MTP 2,
max-model-len 81,920, 24 sequences). Weights: Kaggle Model `nischaydnk/thinkingcap-qwen38-27b-fp8/PyTorch/fp8/1`.

This is a commit run (no submission). Token counts do not depend on the hardware, so DET compares directly with
the baseline (which was measured on a rental).

## Metric
DET = generated + 0.17 x (prompt + re-prefill), with re-prefill = prompt + stage 1 for forced/continued commits.
This is the exact formula of `g2c_baseline_per_output.json`.

Baseline: 15/48 correct at 3.067M DET.
rho_T = (H_T / DET_T) / (15 / 3.067M), with an 80% paired task-level bootstrap lower bound.

## Gates
GO (build v8-T = version 7 with the model swapped) only if ALL:
  1. H_T >= 14/48 (no more than one solve below the baseline)
  2. rho_T >= 1.25
  3. parse failures <= the baseline's + 2, and the server comes up with MTP

Otherwise NO-GO: keep the 27B.

A server that does not start (architecture or template mismatch) is NO-GO with zero further spend.

Secondary (not gates):
- cap curve from the same traces (`g2c.py replay`, if time allows);
- mean stage-1 tokens versus the baseline's;
- Kaggle tok/s at full load.

## Licence note for the decision
PolyForm Small Business 1.0.0 (not OSI). The host has given no guidance on non-OSI licences, and prize eligibility
is unanswered for Flash-Next. Medals are reported as unaffected [U]. Eesh decides before any submission that uses it.
