# TB engine notes: vLLM v0.27.1 thinking_token_budget under version 7's engine (from source)

Sources, all from tag v0.27.1, read-only:
- `vllm_src/` (the lens's fetch): `v1/sample/thinking_budget_state.py`, `v1/sample/sampler.py`,
  `v1/sample/rejection_sampler.py`, `v1/worker/gpu_input_batch.py`, `v1/worker/gpu_model_runner.py`,
  `config/reasoning.py`, `sampling_params.py`, `entrypoints/openai/completion/protocol.py`, docs, upstream tests.
- `vllm_src2/` (fetched today from raw.githubusercontent.com/vllm-project/vllm/v0.27.1): `config/vllm.py`,
  `config/scheduler.py`, `config/cache.py`, `engine/arg_utils.py`, `envs.py`, `v1/engine/core.py`,
  `v1/engine/input_processor.py`, `v1/core/sched/scheduler.py`, `v1/core/sched/async_scheduler.py`,
  `v1/core/kv_cache_utils.py`, `v1/attention/backends/{gdn_attn,mamba_attn,triton_attn,utils}.py`,
  `v1/sample/logits_processor/{state,builtin}.py`.
- A grep of the whole v0.27.1 source tarball (scratchpad only, not kept) for every user of the holder.
- The tarball's `thinking_budget_state.py` sha256 is `f73274268a72...f99c`, the same as `vllm_src/` and
  `bench_tb.UPSTREAM_SHA`. The four big worker/sampler files in `vllm_src/` are byte-identical to the tarball.

Line numbers below refer to these files.

## 1. Call order of the holder (async scheduling ON, MTP k=2, V1 runner)

Our model (Qwen3.8 hybrid GDN) runs the V1 `gpu_model_runner.py` (section 2). MTP is an EAGLE-type method, so
`use_async_spec_decode` is on (`gpu_model_runner.py` 671-673), and the drafter runs on the GPU right after sampling
(`use_gpu_toks`, 4640-4658). Per engine step t, inside the worker:

1. **`execute_model(t)` -> `_update_states` (1192-1520).** The AsyncScheduler has already scheduled step t while
   step t-1 was still on the GPU, with `-1` draft placeholders (`async_scheduler.py` 15-16, 36-40).
   - Unscheduled, finished and preempted requests: `input_batch.remove_request` (1252-1253). This registers
     `removed_append(row)`.
   - Running requests with drafts: `-1` placeholders are appended to `output_token_ids` for the optimistically
     accepted drafts (1363-1385).
   - A request re-added after preemption gets its output list rebuilt from `all_token_ids` (a new list object;
     1459-1462).
   - New and resumed requests: `add_request` (1508-1511). `_register_add_request` takes the lowest freed row via
     `pop_removed()`, or appends, and records `added = (row, SamplingParams, prompt_token_ids, output_token_ids)`
     (`gpu_input_batch.py` 326-348).
   - Spec placeholders: `update_req_spec_token_ids`.
   - `condense()` (1516) moves the last row into each remaining hole. It records `moved = (last, hole,
     UNIDIRECTIONAL)` and pops the hole from `removed` (`gpu_input_batch.py` 708-801, `logits_processor/state.py`
     pop_removed).
   - `_may_reorder_batch` (1518): the GDN backend sets `reorder_batch_threshold = 1` (`gdn_attn.py` 86, 112), so
     `reorder_batch_to_split_decodes_and_prefills` calls `swap_states` and records `moved = (i, j, SWAP)` whenever a
     prefill sits among decodes (`attention/backends/utils.py` 665-741).
   - `refresh_metadata()` (1520) -> **`holder.sync_batch(batch_update)`**: removed, then added, then moved
     (`gpu_input_batch.py` 853-854). Then `_make_sampling_metadata()`, which sets `output_token_ids =
     req_output_token_ids` (the live lists, not a copy) iff `holder.has_tracked_requests()` (908-921).
2. `_prepare_inputs`, then the target forward is enqueued.
3. **`sample_tokens(t)` -> `_sample` (3692-3721):**
   - a. `input_batch.update_async_output_token_ids()`. This waits on step t-1's sampled-token D2H event, then
     replaces the `-1` placeholders with the real accepted tokens and trims the optimistic extras (1047-1092).
     Only runs when `output_token_ids` is set, i.e. when the holder tracks something.
   - b. If `_draft_token_req_ids` is set: `_get_draft_token_ids_cpu()` waits on step t-1's draft D2H event
     (4932-4944), and `update_async_spec_token_ids` replaces the placeholder drafts with the real ones (1094-1110).
   - c. `rejection_sampler.forward` (92):
     - The **bonus call** `self.sampler(bonus_logits, predict_bonus_token=True)` (134-140) ->
       `Sampler.apply_logits_processors` -> **`holder.update_state(output_token_ids, spec_token_ids)`** then
       **`holder.apply_to_logits(bonus, True, spec)`** (`sampler.py` 404-416). One row per request.
     - The **target call** `apply_logits_processors(target_logits)` (161) -> **`holder.apply_to_logits(target,
       False, spec)`** (339-345). len(drafts) rows per request; no second `update_state`.
     - Then temperature / top-k / top-p, and `rejection_sample`. MTP passes no draft probs, so the kernel uses
       `NO_DRAFT_PROBS`: a draft is kept iff `p_target(draft) >= u` (816-829). A forced row (logit 1e9) has
       p_target exactly 1 on its token, so a matching draft is always kept. A non-matching draft is rejected and the
       recovered token is the forced token.
   - d. If no request in the batch has drafts, `spec_decode_metadata` is None and it is ONE plain
     `self.sampler(logits)` call: `update_state` + `apply_to_logits(logits, False, spec)`, one row per request.
4. `_update_states_after_model_execute`, then the MTP drafter (`propose_draft_token_ids`, 4611-4625).
   `_copy_draft_token_ids_to_cpu` starts a non-blocking D2H of the [num_reqs, 2] drafts and records an event. It
   sets `_draft_token_req_ids` only when the metadata carries `output_token_ids` (4895-4930; skipped otherwise,
   4903-4907). `_draft_token_req_ids` is reset to None every step before the drafter runs (4607), so a stale copy
   from an older step is never applied. On the first step after tracking switches on, rows keep the `-1` draft
   placeholders instead of real drafts. Only untracked rows can be in that state (a newly tracked request starts
   with a prefill step, which has no drafts), and their lengths are right, so the target-call row layout holds. Even
   a placeholder at a forced position would be safe: the rejection kernel rejects any draft id < 0
   (`rejection_sampler.py` 809-811), and the recovered token is the forced one.
5. `AsyncGPUModelRunnerOutput` (sampled tokens D2H on the async copy stream), then `set_async_sampled_token_ids`,
   which keeps the CPU tensor and event only when `output_token_ids` is set (4820-4838, `gpu_input_batch.py`
   1030-1045).

So the holder is touched exactly once per step by `update_state`, and once or twice by `apply_to_logits`. It always
sees committed outputs through step t-1 plus the drafts proposed for step t, because (a) and (b) ran first.

The engine core does not fetch drafts in async mode (`core.py` 616-623: `take_draft_token_ids` only without async
scheduling, or for structured output in `step_with_batch_queue`).

**Preemption.** `_preempt_request` (`scheduler.py` 1274-1313) frees the blocks and resets `num_computed_tokens`. In
async mode the in-flight tokens are still delivered as stale output. The worker removes the row, and the holder's
`sync_batch` drops the state. On resume the row is re-added with the original prompt and the rebuilt output, so the
holder state is re-created from (prompt, output).
- Stock: re-computes the think count, but a request preempted mid-phrase restarts the phrase from token 0.
- Patched: resumes the phrase (tb_patch_test T7: 100/100 exact, against 8/100 upstream).

## 2. Does thinking_token_budget or --reasoning-config force or disable a scheduler mode?

No. Checked:
- **Async scheduling.** Decided in `config/vllm.py` 1057-1143 from the spec-decode method (MTP is EAGLE-type, so
  allowed), padded drafter batch, executor, pooling and ROCm DBO. `reasoning_config` is not consulted, so it stays
  ON as in version 7. `max_concurrent_batches` stays 2 (540-550).
- **Prefix caching, chunked prefill, mamba cache mode, cudagraphs.** Untouched by the reasoning config. Version 7's
  log shows `enable_prefix_caching=False`, `enable_chunked_prefill=True`, `FULL_AND_PIECEWISE`.
- **Compile cache.** `VllmConfig.compute_hash` (431-530) has no reasoning_config factor, and
  `num_gpu_blocks_override` is an ignored CacheConfig factor (`cache.py` 217-219). So a TB server, or arm D's
  server, reuses the OFF server's torch.compile cache. EXP-P's second plain start took 1.9 min.
- **V1 vs V2 runner.** `use_v2_model_runner` (578-621) returns False for a hybrid architecture that is not in the
  default-V2 list (646-664; the list has no Qwen3.5/3.8 hybrid). Version 7's log shows `gpu_model_runner.py`
  (V1).
  - Under V2, every budgeted request would be rejected: `input_processor.py` 111-126 returns a validation error,
    i.e. HTTP 400. Config would also only warn (2266-2270).
  - The kits set `VLLM_USE_V2_MODEL_RUNNER=0` anyway. It is a no-op for this model and guards against a different
    default.
- **The holder exists in version 7 already.** `--reasoning-parser qwen3` alone creates `ReasoningConfig()` with the
  parser name (`arg_utils.py` 1936, 2672-2677). `initialize_token_ids` then takes `<think>` / `</think>` from the
  parser (`config/vllm.py` 1592-1599, `config/reasoning.py` 62-107). So every v7 server builds a holder, idle
  because no request carries a budget.
  - `--reasoning-config '{"reasoning_start_str": "<think>", "reasoning_end_str": PHRASE}'` only replaces the
    strings. The phrase is tokenized once at start with `tokenizer.encode(s, add_special_tokens=False)`.
  - Nothing else reads the config's token ids: the chat reasoning parser and structured output use the parser
    object.
- **A budgeted request without a reasoning config is rejected (400) by the input processor.** That cannot happen
  with `--reasoning-parser qwen3`.

## 3. What output-token tracking switches on, and its per-step cost

The trigger is `holder.has_tracked_requests()`: at least one request in the batch has `thinking_token_budget`. Then
`_make_sampling_metadata` exposes `output_token_ids` (`gpu_input_batch.py` 908-921, a reference, no copy). From
then on, every step:

| Item | Where | Cost |
|---|---|---|
| Wait on step t-1's sampled-token copy event, `.tolist()`, placeholder repair loop over the rows | `update_async_output_token_ids` (1047-1092), in `_sample` | CPU blocks until step t-1's sampling has finished on the GPU |
| Non-blocking D2H of the [num_reqs, 2] draft ids + event record | `_copy_draft_token_ids_to_cpu` (4895-4930) | one tiny copy on a side stream |
| Wait on the draft copy event, `.tolist()`, spec-id repair loop | `_get_draft_token_ids_cpu` + `update_async_spec_token_ids` | CPU blocks until step t-1's drafter has finished |
| Keep the sampled-token CPU tensor | `set_async_sampled_token_ids` | none |
| `update_state` + 2 x `apply_to_logits` (Python) | holder | patched: 0.07-0.28 ms per step at 24 x 15-45K tokens (tb_patch_test T3, laptop CPU, thermally noisy); stock: 28-690 ms per step (same test, a full rescan per request per step) |
| H2D of the forced (row, token) pairs + one `index_put_` | `apply_to_logits` | only on steps where a request is inside its end string |

- **Not switched on:** the penalty and bad-words paths (`_combine_outputs_with_spec_tokens` needs penalties).
  Version 7 uses none.
- **Why the waits should be cheap.** Step t's target forward is enqueued before `_sample(t)` runs. The two events
  belong to step t-1 (its sampling and its drafter), and in stream order they precede step t's forward. So the CPU
  waits roughly until step t's forward starts, then does about 0.2 ms of Python while the forward (about 100-150 ms
  per step at C24) runs. The engine keeps at most 2 batches in flight under async scheduling, so the CPU could not
  run further ahead anyway.
- **TP4.** Every rank runs its own sampler and holder on the same inputs, in parallel, so the cost is not
  multiplied.
- **Not measured.** Expected well under 3%, but no GPU number exists. G-TB1's "B pure-decode tok/s >= 0.97 x A" is
  exactly this cost (TP1). G-TB2 sees it inside outputs/h.

## 4. Passing thinking_token_budget on /v1/completions (raw prompt, version 7's client)

Top-level JSON field of the completions body, next to `max_tokens`; no `extra_body` wrapper (`protocol.py`
227-234):

```json
{"model": "qwen38", "prompt": "<templated prompt ending in <think>\n>", "max_tokens": 61440 + 20 + 6144,
 "thinking_token_budget": 61440, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "skip_special_tokens": false,
 "stream": true, "stream_options": {"include_usage": true}, "return_token_ids": true}
```

- **Validation.** `ThinkingTokenBudget` takes a non-negative int, or `-1` = unset. A bool, float or < -1 gives a 400
  (`sampling_params.py` 35-55). It is copied into `SamplingParams` (`protocol.py` 386) and validated again
  (`sampling_params.py` 471).
- **Counting.** The holder counts thinking tokens from the LAST `<think>` id, including any tokens after it that are
  already in the prompt. Version 7's template ends `<|im_start|>assistant\n<think>\n` (ids `..., 248068, 198`), so
  tp = 1. The end string therefore starts at output index `budget - 1` and ends at `budget + 18`.
  - `max_tokens` must cover budget + len(end string) + answer. Here len(end string) = 20 for `TB_PHRASE`, checked
    with the Qwen3.8 tokenizer: ids `271, 40, 1044, ..., 198, 248069`, last = `</think>` 248069.
  - qwen_phase's `length_cap` already reserves `fc = 21` (FORCE_COMMIT) + answer_cap + 128, so cap + 20 + answer_cap
    fits max_model_len.
- **Placement on ids.** `return_token_ids: true` returns `choices[0].token_ids`, and in streaming every chunk carries
  its delta `token_ids` plus `prompt_token_ids` in the first chunk (`protocol.py` 159-167, 611-613). That makes the
  phrase-placement check exact. bench_tb / tb1_bench / the integration use it; re-tokenizing text can be off by one
  at merges.
- **Forced ids.** The server forces `tokenizer.encode(reasoning_end_str, add_special_tokens=False)`. The client gets
  the same ids from the HF tokenizer of the same model dir; the text the model sees is that tokenization, not
  version 7's re-tokenized `trace + FORCE_COMMIT`.

## 5. Is the patched module a drop-in replacement?

Yes for this deployment, with these conditions.

- **Same API, same imports.** The only users in the whole v0.27.1 tree:
  - `gpu_input_batch.py`: `maybe_create_thinking_budget_state_holder`, `sync_batch`, `has_tracked_requests`;
  - `sampler.py` / `rejection_sampler.py`: `has_tracked_requests`, `update_state`, `apply_to_logits`;
  - `metadata.py`: type only.

  All signatures are unchanged. Per-request state gains private keys (`_phrase_pos`, `_force`, `_scan_hi_s/_e`);
  nothing outside the module reads that dict. The imports (`vllm.platforms`, `async_tensor_h2d`,
  `logits_processor.interface`) are unchanged.
- **Untracked requests are untouched.** A request without `thinking_token_budget` never gets a state, so OFF arms,
  version 7's two-stage traffic, sweep commits and the probe behave exactly as on the stock file. The one exception
  is the row-move fix below, which only removes wrong states.
- **Install before the server starts.**
  - Every engine process (TP4: 4 workers) imports the module at start.
  - `install_tb_patch` copies only over the exact v0.27.1 file (sha), keeps `.orig`, clears `__pycache__`
    (copyfile also changes the mtime, so a stale .pyc would not load anyway), and re-checks the copy.
  - `restore_tb_patch` reverses it.
  - The file is CPU logic outside the compiled graph: no compile-cache or CUDA-graph effect.
- **Behaviour that intentionally differs from stock, budgeted requests only** (`make_tb_patch.py` docstring;
  evidence in `tb_patch_test_output.txt`; upstream / patched):
  1. Incremental marker scan: stock rescans each request's whole output every step.
  2. End detected on the last token of `reasoning_end_str`, in the output and in the prompt. A natural `</think>` ends
     thinking with the phrase configured. Stock injects the phrase into answers that run past the budget: T2 3/3;
     T5 60/96 natural traces altered under MTP.
  3. Every end-string position is forced by output position:
     - MTP-safe: T4 96/96 in all 12 m/p cells, against 0-84/96 upstream;
     - preemption resumes mid-phrase: T7 100/100 vs 8/100;
     - a natural `</think>` in the last free draft window gets nothing forced after it: T5 48/48 vs 0/48;
     - a step without any drafts lays out one row per request; stock forces every request's token on row 0: T8
       "steps without drafts only", 69/128 tracked exact upstream.
  4. Row moves pop both states, as vLLM's own `process_dict_updates` does (`builtin.py` 289-327). Stock leaves a
     stale state on an untracked row:
     - after a SWAP: T8 74/128 untracked rows got phrase tokens;
     - after a condense move into a row freed while still thinking: 32/64.

     An all-budgeted batch (the TB bench arms) never hit this; a mixed batch (sweep, guard fallback, probe) would.
- **Upstream paths kept as is.** None is exercised by our prompts:
  - the countdown fast path for a `<think>` that the model emits itself after other tokens (it over-counts by that
    offset);
  - a step that produced no new token but has drafts returns before the transition check (V1 schedules no drafts
    for a prefill step);
  - ROCm branches.
- **The '</think>'-only end (arm C)** behaves exactly like the stock file on single-token streams (T1 24/24
  identical), with the forcing and row fixes on top.
- **Not drop-in:** any vLLM other than 0.27.1 (the sha check refuses and the flag turns itself off), and the V2
  runner (requests rejected).
- **Cross-check in an independent harness.** The skeptic's `forge/verify/tb_skeptic/tb_spec_sim.py`, rerun
  unchanged against the new file, gives 96/96 exact in all 12 cells for "pa" (`tb_spec_sim_v2_output.txt`), against
  0-87/96 upstream.

Not verifiable on CPU:
- the event-wait cost (section 3);
- whether the Kaggle image's vLLM 0.27.1 wheel ships byte-identical `thinking_budget_state.py`. The sha check
  decides at run time; EXP-P's venv comes from the same `eeshsaxena/qwen38-vllm0271-py312` wheels.
- how often a real MTP head drafts the next phrase token (m) and how often the target keeps it (p). With every
  position forced, neither matters.
