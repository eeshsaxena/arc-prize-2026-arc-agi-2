# TB integration: `qwen_phase.py --inline-commit` (design; implemented 2026-10-27, changes in section 12)

## What it does and how it is gated

**Target.** `work_2026-10-07/hybrid/qwen_phase.py`, version 7's direct path (`Runner.solve` / `commit` / `sweep`).
The v8 harness paths are untouched. The code below is keyed to function names, because other agents are editing
that file today.

**Default.** Off. Without the flag the request bodies, server command and env, records and merge are byte-for-byte
version 7, and nothing new runs. With the flag, an engine-death watchdog (section 8b) also runs in the main loop:
on a death it restarts the server once as plain version 7 and requeues the in-flight keys.

**Gates.** Ship it in v7.3 only with G-TB1 and G-TB2 passed and G-C showing "TB: the phrase is at the budget in every
forced record".

**Evidence it rests on:**
- the patched holder: `forge/outside-in/thinking_budget_state_patched.py`, sha256 `3e93158af60ff646...efcdbf0`,
  G-TB0 in `tb_patch_test_output.txt`;
- the engine facts in `tb_engine_notes.md`.

## 0. New module-level pieces (after `FORCE_COMMIT`)

```python
# v7.3 inline commit (TB, FORGE_PLAN row 3): the same commit text, minus its trailing blank line, so it ENDS with
# '</think>' (20 tokens with the Qwen3.8 tokenizer, last id 248069); the server forces it at the thinking budget
TB_PHRASE = FORCE_COMMIT.rstrip("\n")
TB_UPSTREAM_SHA = "f73274268a72988a540e7e58ec5bdfb1515fcb689da4bf2e6b60017d8f28f99c"   # vLLM v0.27.1 holder
TB_PATCHED_SHA = "3e93158af60ff646a5083a68400347e32ac61b4c5f9e3af91386b8077efcdbf0"     # make_tb_patch.py output
```

Also vendor `install_tb_patch` / `restore_tb_patch` / `_clear_pyc` verbatim from `forge/outside-in/bench_tb.py`
(about 35 lines, stdlib only). Add one extra check at the top of `install_tb_patch`: refuse unless
`sha256(patched_src) == TB_PATCHED_SHA`, so a truncated `%%writefile` cell cannot reach the server.

## 1. Arguments (in `main()`)

```python
ap.add_argument("--inline-commit", action="store_true", help="v7.3 TB: commit inside the stage-1 request "
                "(thinking_token_budget + --reasoning-config, patched holder): no re-prefill; off = version 7")
ap.add_argument("--tb-patch", default="/kaggle/working/thinking_budget_state_patched.py")
ap.add_argument("--tb-guard", type=int, default=3, help="v7.3 TB: forced records that must show the phrase at "
                "the budget before TB stays on")
```

`--inline-commit` together with `--prefix-cache` turns inline commit off, with a log line: branch P and branch T are
exclusive (FORGE_PLAN section 5). `--harness R/A` keeps working: its requests carry no budget, so the holder never
tracks them.

## 2. Install the patch before the server starts (`main()`, before the `while True: proc = start_server(args)` loop)

```python
if args.inline_commit:
    try:
        import importlib.util
        sp = os.path.dirname(os.path.dirname(importlib.util.find_spec("vllm").origin))
        args.inline_commit = not args.prefix_cache and install_tb_patch(sp, args.tb_patch)
    except Exception as e:
        log("inline commit: patch install raised", repr(e)[:200])
        args.inline_commit = False
    log(f"inline commit: {'ON' if args.inline_commit else 'OFF (patched holder not installed; version 7 commit)'}")
```

- qwen_phase runs under `/tmp/qenv/bin/python` (build_hybrid cell 10), so `find_spec` sees the server's venv.
- Every engine process imports the holder at start, hence before `start_server`.
- On any failure the venv file stays (or is put back to) v0.27.1's and the run is version 7.

## 3. Server flags (`start_server`)

```python
if getattr(args, "inline_commit", False):
    cmd += ["--reasoning-config", json.dumps({"reasoning_start_str": "<think>", "reasoning_end_str": TB_PHRASE})]
    env["VLLM_USE_V2_MODEL_RUNNER"] = "0"   # thinking_token_budget is V1-only (no-op for Qwen3.8: hybrid -> V1)
```

- Everything else stays version 7's: TP4, fp8 KV, TRITON_ATTN, 81,920, 24 seqs, MTP k=2, async scheduling on, no
  `--enable-prefix-caching`.
- The compile cache is shared: reasoning_config is not in vLLM's compile hash.
- **Plain-restart fallback.** Extend the existing loop condition `if up or not args.prefix_cache: break` to
  `if up or not (args.prefix_cache or args.inline_commit): break`. On the failure branch also run
  `restore_tb_patch(sp)` and set `args.inline_commit = False` (next to `args.prefix_cache, hplan = False, None`),
  then restart plain.

## 4. Runner state (`Runner.__init__`)

```python
self.tb = {"on": bool(getattr(args, "inline_commit", False)), "forced": 0, "exact": 0, "fallback": 0}
self.tb_ids = tok(TB_PHRASE, add_special_tokens=False)["input_ids"]      # what the server forces (same tokenizer)
self.close_id = tok.convert_tokens_to_ids("</think>")
assert not self.tb["on"] or self.tb_ids[-1] == self.close_id
```

`length_cap()` is unchanged. It already reserves `fc` (21 tokens of FORCE_COMMIT) + answer_cap + 128, so
`cap + len(tb_ids) + answer_cap` always fits `max_model_len`.

## 5. The stage-1 request (`Runner.stream` and `Runner.solve`)

**`stream()`** gains `budget=None`. When it is set, the body adds `"thinking_token_budget": budget` and
`"return_token_ids": True`. The chunk loop then also collects ids:

```python
for ch in ev.get("choices", []):
    st["text"] += ch.get("text") or ""
    if budget is not None:
        st.setdefault("ids", []).extend(ch.get("token_ids") or [])
```

Each streamed chunk carries its delta `token_ids` (completion protocol, `return_token_ids`). With `budget=None` the
body is version 7's, byte for byte.

**`solve()`**, replacing `fin = await self.stream(prompt, cap, st, watch)`:

```python
use_tb = self.tb["on"]
rec["tb"] = use_tb
if use_tb:   # the thinking budget is version 7's cap; the request also carries the phrase and the answer
    fin = await self.stream(prompt, cap + len(self.tb_ids) + self.a.answer_cap, st, watch, budget=cap)
else:
    fin = await self.stream(prompt, cap, st, watch)
```

The A1 abort path (`fin == A1_ABORT`) is unchanged: `--abort-at` is below any budget, so the trace is still thinking
there and `commit()` appends FORCE_COMMIT exactly as in version 7.

## 6. Classifying the TB result (forced vs natural, for the A3 merge rule)

Insert in `solve()` right after the A1 block, replacing the `if fin == "length": ... else: rec["mode"] = "natural"`
pair when `use_tb`.

**Definitions** (all on token ids, never on re-tokenized text):
- `tp` is the number of thinking tokens already in the prompt after its last `<think>`. It is 1 for version 7's
  template, which ends `<think>\n`.
- `p0 = cap - tp` is the output index where the server starts the phrase.
- `first` is the index of the first `</think>` in `st["ids"]`.

```python
ids = st.get("ids") or []
p0 = cap - self.tp_of(prompt)          # tp_of: tokens after the last <think> id of tok(prompt), cached per prompt
first = next((i for i, t in enumerate(ids) if t == self.close_id), None)
n_tb = len(self.tb_ids)
if first is not None and first < p0:  # the model closed thinking itself, before the budget
    if fin == "length":               # answer cut by max_tokens: continue it, as version 7 does
        text, n2 = await self.commit(prompt, st, self.a.answer_cap, key)
        rec.update(stage2=n2, mode="continued")
    else:                             # version 7's 'natural' = thinking AND answer inside `cap` tokens
        rec["mode"] = "natural" if len(ids) <= cap else "continued"
elif first is not None and ids[p0:p0 + n_tb] == self.tb_ids and first == p0 + n_tb - 1:
    rec.update(mode="forced", tb_exact=True, tb_p0=p0)   # the in-stream commit; fin 'length' = answer cut, final
    self.tb_check(True)
else:                                 # phrase missing or not at the budget: version 7's two-stage commit
    st["text"] = self.tok.decode(ids[:p0]) if len(ids) >= p0 else st["text"]
    text, n2 = await self.commit(prompt, st, self.a.answer_cap, key)
    rec.update(stage2=n2, mode="forced", tb_exact=False, tb_fallback=True)
    self.tb_check(False)
```

**A3 parity.** Version 7 calls a record `natural` only when stage 1 finished with "stop" inside `cap` tokens.
`continued` means thinking closed but `cap` cut the answer, and `forced` means `cap` cut the thinking. `merge()` lets
only `natural` displace a 3+-vote NVARC attempt_2.

The rule above reproduces that exactly:
- `natural` needs the first `</think>` before `p0` AND the whole output within `cap` tokens;
- a natural close whose answer runs past `cap` (it may run on to `cap + 20 + answer_cap` in TB) is `continued`;
- everything the server forced is `forced`.

Version 7 counts a `forced` commit that hit `answer_cap` as final, and so does this rule. `merge()` and
`apply_answers()` are unchanged.

**Per-request fallback.** When a record is not exact:
- the trace is cut at the budget position (`ids[:p0]`, i.e. exactly version 7's stage-1 text at the cap);
- it is re-committed with version 7's two-stage `commit()`, so that output gets version 7's commit text and
  quality;
- the cost is one re-prefill, the same as version 7.

`no_end` (no `</think>` at all) takes the same branch.

**Rate estimator.** The `el > 60` update must keep version 7's meaning: thinking tokens over the whole request
time. So use `st_tokens = min(st["tokens"], cap) if use_tb else st["tokens"]` in place of `st["tokens"]` there.
That keeps `cap_time`, and with it the late-admission caps and the sweep timing, on version 7's scale. A TB request
is slightly faster per output (no re-prefill wait), which only makes the estimate a little more conservative.

## 7. Runtime guard (`Runner.tb_check`) and HTTP errors

```python
def tb_check(self, exact):
    self.tb["forced"] += 1
    self.tb["exact"] += exact
    self.tb["fallback"] += not exact
    if self.tb["on"] and not exact and self.tb["forced"] <= self.a.tb_guard:
        self.tb["on"] = False
        log(f"inline commit: forced record {self.tb['forced']} has no phrase at the budget -> version 7 two-stage "
            f"commit for every new request")
    elif self.tb["forced"] == self.a.tb_guard and self.tb["on"]:
        log(f"inline commit: guard passed ({self.a.tb_guard}/{self.a.tb_guard} forced records exact)")
```

- The switch is per request: it only changes what new `solve()` calls send. No server restart. Requests already in
  flight with a budget finish, and are classified by position like any other.
- Later non-exact records only fall back individually and are counted. G-TB2 already requires >= 99% exact.
- **A budgeted request that gets HTTP 4xx** (the V2 runner, a validation error): `stream` raises
  `RuntimeError("HTTP 400...")`. In `solve()`, when `use_tb`, catch it before the generic `except`. Set
  `self.tb["on"] = False`, log it, and restart this key once with `use_tb = False` (a fresh version 7 stage 1). Only
  if that also fails does the existing error record apply.
- **Early mechanism check.** At the real 61,440 cap the first forced records arrive only about 60 min in, and the
  40-min commit smoke test may see none. So add `probe_tb(run, key)` next to `probe_stage2`:
  - one request on the shortest routed prompt: `thinking_token_budget` 512, max_tokens 512 + 20 + 256;
  - pass = ids[512 - tp : 532 - tp] == tb_ids;
  - it logs `PROBE_TB OK/FAIL ...`; FAIL sets `self.tb["on"] = False`.

  Run it in both modes (rerun too) before the queue starts, when `self.tb["on"]`. It costs one sequence for about
  20-30 s.

## 8. Deadline and sweep

- **Margins unchanged.** Branch T keeps version 7's `--sweep-margin 720`, `--admit-margin 1200`, cap factor 0.85
  and `qwen_end` (FORGE_PLAN sections 4-5). `cap_time` uses the estimator of section 6.
- **`sweep()` needs no change.** The cancelled TB stream disconnects and vLLM aborts the request, as today. Then
  `commit(prompt, st, sweep_answer_cap)` runs on the text streamed so far:
  - still thinking (no `</think>` in `st["text"]`): FORCE_COMMIT is appended and the trace re-prefilled, as in
    version 7;
  - inside the phrase or the answer: `st["text"]` ends in the forced `</think>` plus a partial answer, so `commit`
    continues the answer. Version 7 restarts the answer from the stage-1 text instead.

  Sweep commits carry no budget (untracked). The patched holder's row-move fix keeps aborted TB rows from leaking a
  state into them; stock 0.27.1 could leak (tb_patch_test T8, cancel + condense, 32/64 upstream). That is one more
  reason never to run `--inline-commit` on the stock file.
- **`probe_stage2` stays.** It tests the two-stage path, which remains both the fallback and the sweep path.

## 8b. Engine-death watchdog (`main_async` loop; active only with `--inline-commit`)

**Why.** Version 7 has no mid-run restart. If the engine dies (an exception in the patched sampler code, the
reasoning-config path, a CUDA fault), every in-flight stream fails and the rest of the Qwen phase is lost, about
10.7 points of score (verify__data, point 5). The watchdog turns that into one plain restart that costs a few
minutes. Off by default with the flag: version 7 never runs this code.

**Plumbing.** `main()` keeps the server in a mutable handle and passes it down:

```python
srv = {"proc": proc, "sp": sp_or_None, "restarts": 0}      # sp: the venv site-packages used by install_tb_patch
asyncio.run(main_async(args, tok, tasks, votes, queue, srv if args.inline_commit else None))
```

The `finally` of `main()` stops `srv["proc"]` instead of `proc`, so a restarted server is the one that is stopped.
`main_async(..., srv=None)` with `srv None` is version 7's loop, unchanged.

**Detection.** Two signals, checked in the existing `while True` loop. With the watchdog on, its
`asyncio.wait(..., timeout=30)` becomes `timeout=10`, so a check runs at least every 10 s:

```python
async def engine_alive(s, url):                     # GET /health with a short timeout; any failure = not alive
    try:
        async with s.get(url + "/health", timeout=aiohttp.ClientTimeout(total=10)) as r:
            return r.status == 200
    except Exception:
        return False

if srv is not None and time.time() - wd_last >= 10:
    wd_last = time.time()
    rc = srv["proc"].poll()
    wd_fails = 0 if (rc is None and await engine_alive(s, args.url)) else wd_fails + (2 if rc is not None else 1)
    if wd_fails >= 2:                               # process exited: at once; /health down: 2 checks in a row
        pending, qi = await run.recover(srv, pending, queue, qi, rc)
```

The stream side must report a death instead of hiding it, and only with the watchdog on (`self.wd`). Version 7's
`stream()` returns `fin = None` when the server closes the connection or sends vLLM's error event (`data:
{"object": "error", ...}` and then `[DONE]`, the EngineDeadError shape). `solve()` then books a truncated trace as
`natural`, which the A3 rule would even let displace an NVARC attempt. With `self.wd`:
- `stream()` raises `EngineLost` (a new `RuntimeError` subclass) on an event with `"error"` or
  `"object": "error"`, and when the loop ends with `fin is None` (no `finish_reason` seen);
- `solve()` catches `EngineLost`, `aiohttp.ClientError`, `ConnectionError` and `asyncio.TimeoutError` before the
  generic `except`. It sets `rec["engine_error"]`, keeps the key in `self.inflight` (as the CancelledError path
  does) and returns without a record. The stage-1 text already streamed stays in `st["text"]`.

**Recovery (`Runner.recover`).**
1. Log `ENGINE_DEATH: rc {rc}, /health down, {len(pending)} tasks, {len(self.inflight)} in flight, +{min} min`.
2. Cancel every pending task and gather them. `solve()` keeps cancelled keys in `self.inflight` (version 7
   behaviour), so every key that was admitted and not finished is now in `self.inflight`.
3. Engine back to version 7: `stop_server(srv["proc"])`, `restore_tb_patch(srv["sp"])` (the stock v0.27.1 holder),
   `args.inline_commit = False`, `self.tb["on"] = False` for the rest of the run. Every later `start_server` call
   then builds version 7's exact command (no `--reasoning-config`). Then wait, up to 120 s, for nvidia-smi to show
   < 1,500 MiB used on every GPU, as `main()` does before the first start.
4. Restart only once, and only if it can pay off: `srv["restarts"] == 0` and `time.time() < args.admit_until -
   RESTART_S` (RESTART_S = 360: EXP-P's warm second start took 1.9 min, the compile cache is shared, plus memory
   release and margin). Start with `start_server(args)` and poll `/health` until `args.admit_until`. If it does not
   come up, or no restart is allowed: log `ENGINE_RESTART skipped/failed`, return an empty `pending` and
   `qi = len(queue)`. The loop then ends, and the final merge keeps every answer so far plus NVARC's. There is no
   sweep, because no server is left to commit with.
5. Requeue every key in `self.inflight` (a snapshot), with its stage-1 text kept:
   - `len(st["text"]) >= 200` (the sweep's threshold): a task `self.recommit(key)` = version 7's two-stage commit
     on the kept text, `commit(prompt, st, self.a.answer_cap, key, "restart")`. It forces FORCE_COMMIT when the
     trace was still thinking, and continues the answer when `</think>` had already been streamed (a TB request
     that died inside its phrase or its answer). The record gets `requeued=True`, `stage1=st["tokens"]`,
     `stage2=n2`, and `mode = "continued" if "</think>" in st["text"] else "forced"`. It is never `natural`, so
     the A3 rule cannot let it displace an NVARC attempt. The rate estimator is not updated from it. The key stays
     registered in `self.inflight` while the recommit runs, so a deadline sweep during the recommit still commits
     it once: a cancelled recommit never reaches `finish()`.
   - shorter traces go back into the admission queue at `qi` (`queue.insert(qi, item)`), so they are solved fresh
     on the plain server, without a budget.
   - The recommit tasks join `pending` and count against `--concurrency`, so admission does not overfill.
6. Log `ENGINE_RESTART ok in {s} s, inline commit OFF; requeued {n} ({c} two-stage commits, {f} fresh)`. Set
   `srv["proc"]`, `srv["restarts"] = 1`, and return `(pending, qi)`.

A second death after the restart takes step 4's "no restart" branch. `--sweep-margin`, `--admit-margin` and
`qwen_end` are unchanged. The lost minutes only shorten the remaining queue, and `cap_time` for later admissions
already uses the time left. `wd_fails` is reset after a restart. The watchdog runs only in the admission loop: a
death during the final `sweep()` costs the swept traces, exactly as in version 7, and NVARC's answers stay.

**Single-request errors on a healthy server.** A connection reset on one stream leaves that key in
`self.inflight` with its task done, while the server stays alive. Each watchdog tick, when the server is alive,
commits such orphans (in `self.inflight`, task finished, `rec` has `engine_error`) with the same `recommit()`, so
they are not held until the sweep. Version 7 would have written an error record for them instead.

## 9. Records and logs (for G-C)

- Each direct record gains `tb` (bool) and, when TB was used and forced: `tb_exact`, `tb_p0`, and
  `tb_fallback` (bool).
- The final log line adds `inline commit: forced F, exact E, fallbacks K, guard on|off`.
- Watchdog: `ENGINE_DEATH ...` and `ENGINE_RESTART ...` lines, and `requeued` / `engine_error` fields on the
  affected records. G-C fails the build if a commit test shows `ENGINE_DEATH` at all: the restart is a safety net
  for the 12 h run, not an operating mode.
- **G-C check.** Every record with `tb and mode == "forced" and not tb_fallback` has `tb_exact`, and `PROBE_TB OK`
  is in the log.
- `note_commit` timing lines are written only for real two-stage commits: fallbacks, sweep, abort. TB commits have
  no re-prefill to time.

## 10. build_hybrid.py side (WP-C owns the file; listed so the flags line up)

- `INLINE_COMMIT=1` adds a `%%writefile /kaggle/working/thinking_budget_state_patched.py` cell before cell 10, like
  the FP8CFG cell, with the 26,200-byte file.
- It also appends `--inline-commit` to both `qwen_extra` strings through the existing `_extra` list.
- Assert `not (INLINE_COMMIT and PREFIX_CACHE)`.
- Unset, the notebook stays byte-identical to the version 7 build.

## 11. Offline tests to add (v8_tests, CPU, mock server like `gold_rental/kit_tb` dry runs)

1. Flag off: request bodies and server command identical to version 7. Use a recorded mock.
2. Forced exact, mode `forced`, guard passes after 3.
3. A phrase shifted by 1: fallback commit, `tb_fallback`, and TB off when it is within the first 3.
4. Natural close before the budget with the answer inside `cap`: `natural`. Answer past `cap`: `continued`.
5. `no_end` with finish "length": fallback.
6. HTTP 400 on a budgeted request: TB off, and the key redone as version 7.
7. Sweep while a TB request is (a) thinking, (b) mid-answer: commit text as section 8.
8. `PROBE_TB` OK / FAIL.
9. `install_tb_patch` refuses a wrong-sha venv file or a wrong-sha patched source, and `restore_tb_patch`
   round-trips.

**Fault injection for the watchdog (section 8b).**

Mock: `v8_tests/mock_vllm_tb.py`, a real subprocess, so `proc.poll()` is exercised. It is an aiohttp app with
`/health` and a streaming `/v1/completions` that returns per-chunk `token_ids`. When `thinking_token_budget` is
set it emits the TB phrase at output index `budget - tp`, like the dry-run mocks in
`gold_rental/kit_tb` / `forge/outside-in` (scratchpad `fake_vllm/mock_vllm.py`). Every request body is logged to a
JSONL file. Fault switches:
- `--die-after-chunks N`: after N SSE chunks summed over all requests, `os._exit(1)` in the middle of a stream (an
  abrupt death: connections reset);
- `--hang-after-chunks N`: the process stays alive, `/health` answers 503 and streams stall;
- `--error-event-after-chunks N`: send vLLM's error event (`data: {"object": "error", ...}`, then `[DONE]`) on every
  open stream, then die.

Harness: as `fake_vllm/dry_tb1.py`.
- A fake site-packages with the real v0.27.1 holder file, so `install_tb_patch` / `restore_tb_patch` run for real.
- `qwen_phase.start_server` monkeypatched to launch the mock and record each command line.
- `--inline-commit`, think cap 64, answer cap 32, concurrency 4, a queue of 12 routed keys, `end_time = now + 600`.
- Margins scaled down, a fake NVARC submission.json, and the watchdog interval at 1 s.

Cases and asserts:
1. **Death halfway** (`--die-after-chunks` = half of a clean run's total). Asserts:
   - `ENGINE_DEATH` is logged within 2 ticks;
   - `start_server` ran twice, and the second command has no `--reasoning-config`;
   - the venv holder sha equals v0.27.1's before the second start;
   - every key in flight at the death has exactly one record, with `requeued`, mode `forced`/`continued` and
     `stage2 > 0`;
   - the mock logged its stage-2 prompt as `prompt + kept stage-1 text (+ FORCE_COMMIT)`, so the text was kept;
   - keys admitted after the restart send no `thinking_token_budget`;
   - the set of record keys equals the queue, with no duplicates;
   - submission.json is valid, and NVARC's attempts are kept for unanswered keys.
2. **Hang** (process alive, `/health` 503): detected after 2 failed checks, then the same asserts.
3. **Error event mid-stream:** no record is `natural` with a truncated trace; those keys are requeued.
4. **Second death after the restart:** no third `start_server`, the final merge is still written, and no exception
   escapes `main()`.
5. **Death inside the last RESTART_S before `admit_until`:** no restart, `ENGINE_RESTART skipped` is logged,
   NVARC's answers are kept, and records/submission are written.
6. **One stream reset, server healthy:** that key is committed by `recommit()` on the next tick, with no restart.
7. **Flag off:** `srv` is None, no `/health` request reaches the mock after start-up, and the request bodies are
   byte-identical to version 7's (compare with a recorded flag-off run).

## 12. As implemented (qwen_phase.py --inline-commit, 2026-10-27)

Implemented as above, with these changes (each because the design was wrong or incomplete there):
- **Natural close, answer cut by max_tokens (`first < p0`, finish "length"):** final `continued`, no extra commit.
  The TB request already gave the answer `cap + 20 + answer_cap - first` tokens, at least version 7's stage-1 rest
  plus its `answer_cap` continuation; a second commit would give more than version 7 did.
- **Any HTTP error on a budgeted request** (not only 4xx) turns TB off and redoes that key as version 7's stage 1.
  TB is the suspect for a 5xx too; on a dead engine the redo fails as well and the watchdog takes the key.
- **`--harness R/A` turns inline commit OFF** (logged): PROBE_TB and the watchdog live in version 7's loop only.
  build_hybrid.py asserts HARNESS off and PREFIX_CACHE unset with INLINE_COMMIT=1.
- **The TB_PHRASE tokenization check in `Runner` is a logged OFF**, not an assert (the phase must never raise).
- **PROBE_TB:** a natural `</think>` before the budget logs `PROBE_TB SKIP` (no verdict; the guard decides).
- **A phrase forced too early (review fix, failure lens, 2026-10-28):** a first `</think>` before `p0` that is the last
  token of `TB_PHRASE` is the server's commit landing >= 20 tokens early, not the model's own close. Section 6's rule
  booked it `natural` (or `continued`), so neither the guard nor the A3 rule saw a forced record, and PROBE_TB logged
  SKIP. Now it is a fallback (a guard miss), cut where the phrase starts, and the probe logs FAIL. Tests: section 2
  classify cases, T7b, T12 (A3 rule on TB records at `--route-votes 4`), plus T13 (every budgeted request refused).
- **Watchdog additions:**
  - after a failed `/health`, `proc.poll()` is read again, so an exit during the check counts as dead at once;
  - no admission while a lost stream waits for its check, else a dead server fails every new request at once and
    the loop drains the queue;
  - a key may be lost at most twice, then it gets version 7's error record;
  - lost streams still waiting at the deadline are swept (version 7: no pending task means nothing in flight);
  - `sweep()` runs with the watchdog off, so a commit lost there behaves as in version 7 (fin None, partial text);
  - the dead server's log is kept as `<server-log>.died` (start_server truncates the log).
- **Before any plain restart (review fix, 2026-10-28):** `stop_server` waits for the API server process only, so
  `kill_group()` then SIGKILLs the rest of the old server's process group (an engine or worker stuck in CUDA/NCCL
  would keep its GPU memory). The startup fallback in `main()` (TB server not up) also waits, up to 120 s, for < 1,500
  MiB on every GPU, as `recover()` does. Without that, a plain server started over a leftover worker fails vLLM's
  free-memory check (`--gpu-memory-utilization 0.94`) and the startup loop ends the whole Qwen phase, where version 7
  would have run.
- **G-C note:** requeued records (`requeued`, after a lost stream or a restart) keep `tb` and can be mode `forced`
  without `tb_exact`; the G-C check must skip them (any ENGINE_DEATH already fails G-C).
- **`tb_trim`:** a trace cut inside the forced phrase (sweep, restart) goes back to `p0` before FORCE_COMMIT.
- **Records:** `tb` only when the run started with TB on; fallbacks also carry `tb_first`; an HTTP redo carries
  `tb_http`; ids re-tokenized from text (no `token_ids` from the server) carry `tb_ids: "retokenized"`. On TB
  records `stage1`/`stage2` split the tokens where version 7's two requests would have.
- **Watchdog scope:** `--inline-commit` only (srv is None otherwise). Version 7's engine never died in a v7 run, the
  failure modes it covers (patched sampler code, reasoning config) exist only with TB, and in default mode it would
  change version 7's observable behaviour even in a healthy run (/health requests, the 10 s loop tick, EngineLost in
  place of a fin-None 'natural').
- **Not automated:** G-C's "every forced TB record has tb_exact, PROBE_TB OK in the log" is not yet a check in
  `v8_tests/v8_commit_readout.py`.

Tests: `v8_tests/test_v73_inline.py` (run_all_v8.py item l): sections 1-9 of section 11 plus the fault-injection cases
F1-F7 against `v8_tests/mock_vllm_tb.py` subprocesses. Added in review: T10 (guard flip with budgeted requests in
flight), T11 (engine death during the sweep), F9 (TB server refused at start -> plain restart, then version 7
exactly), F10 (the restart itself fails), F11 (admit_until arrives while the restarted server is still starting), and a
classify case for a request cut by max_tokens inside the phrase. Identity review: T0 also checks the main loop's tick
(every asyncio.wait 30 s, no watchdog sleep, flag off); F8 kills the engine with the flag off (concurrency 1, a fixed
death point) and requires the version-7 module's records and log lines; section 5 builds the notebook (INLINE_COMMIT
unset / 0 / '' = the version-7 notebook byte for byte, ROUTE_ORDER=r1 + ROWS8=1 carry no TB trace, INLINE_COMMIT=1 adds
only the holder cell, which writes the patched sha, and the two flags).
