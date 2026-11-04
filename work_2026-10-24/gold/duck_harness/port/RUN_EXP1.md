# RUN_EXP1: Mode R harness vs G2c direct CoT on a rented GPU

EXP-1 of `GOLD_TRACK_PLAN_2026-10-24.md` (section 5, corrected by the critic review). It runs the Mode R port on the 43 eval2 tasks behind the 48 NVARC-failed outputs that have G2c traces, then scores it against G2c (15/48 at 3.067M DET) and prints the pre-registered G1 verdict.

Nothing here submits anything or touches Kaggle. Renting, topping up and stopping the instance are done by Eesh.

## 0. At a glance

| Step | What | Wall time (4xL4; H100 about half) | Gate |
|---|---|---|---|
| 1 | Laptop: copy the kit to the box | 2 min | checksums match |
| 2 | Box setup: venv, vLLM 0.27.1, model | 30-60 min (download) | `SETUP_DONE` |
| 3 | CPU checks on the box: selftest, sandbox test, mock dry run | 3 min | all pass |
| 4 | Start the vLLM server (v5 flags) | 8-15 min | `/health` ok |
| 5 | Metrics poller (background, whole session) | - | - |
| 6 | G0 smoke: 3 code tasks, small cap | 5-10 min | exit 0 |
| 7 | Pilot: 10 code tasks, iteration 1, real caps | 30-45 min | exit 0 (C5 step 4) |
| 8 | Phase A: all 43 tasks (pilot work re-used via `--resume`) | 3-3.5 h | - |
| 9 | Phase B: cap replay from the request log | 0.5-0.7 h | - |
| 10 | Score: H@1 / H@2 / H_deploy, rho, bootstrap, G1 verdict | 1 min | the verdict |
| 11 | Copy results back; stop the instance | 5 min | - |

Expected generated tokens: 2.5-3.5M (at most ~4.7M). Rental cost ~$6-7 on 4xL4 at ~$1.2/h.

## 1. Laptop: build and copy the kit

The eval2 copy is the **rehearsal** one, `work_2026-10-07/hybrid/rehearsal/ev2_ch.json` + `ev2_sol.json` (172 outputs). It is the indexing of the NVARC submission and of `route_feats_eval2.json`, and all 48 scored keys are NVARC-failed in it. Do not use `kaggle/combined/arc-agi_evaluation2_*` (167 outputs; 6 tasks have a different test order). The scorer refuses it.

Known pairing caveat: G2c itself ran on the combined copy. So its trace for `b6f77b65_0` saw the input that is `b6f77b65_1` in the rehearsal copy (NVARC-solved, 8 votes). The harness is scored on the intended rehearsal `b6f77b65_0`. G2c got its row wrong either way, and the scorer prints the other pairing as a sensitivity line.

```bash
# on the laptop (Git Bash); BOX / PORT from the Vast instance page
R=/c/Users/eeshs/Downloads/arc-prize-2026
P=$R/work_2026-10-24/gold/duck_harness/port
BOX=root@ssh5.vast.ai ; PORT=12345
ssh -p $PORT $BOX 'mkdir -p /workspace/kit /workspace/bench /workspace/logs /workspace/models'
scp -P $PORT $P/arc_code_harness.py $P/exp1_score.py $P/meas_g2c_tasks.txt $P/meas_g2c_tasks_ordered.txt \
    $P/meas_g2c_tasks_routed_code.txt $P/g2c_baseline_per_output.json \
    $R/work_2026-10-24/gold/port_tests/mock_vllm_server.py \
    $R/work_2026-10-07/hybrid/rehearsal/ev2_ch.json $R/work_2026-10-07/hybrid/rehearsal/ev2_sol.json \
    $R/work_2026-10-07/hybrid/rehearsal/nvarc_submission.json $R/work_2026-10-07/qwen38/route_feats_eval2.json \
    $R/work_2026-10-07/qwen_box/setup.sh \
    $BOX:/workspace/kit/
```

Checksums (sha1) the box must reproduce (`cd /workspace/kit && sha1sum *.json *.txt`):

| File | sha1 |
|---|---|
| ev2_ch.json | 9b89209e9091250f025a0be385dbe9f8f51ea9cc |
| ev2_sol.json | 64d10b60f69580ae8ccceea3faf19da24ee581e8 |
| nvarc_submission.json | 6f12362314260702e6afc9f400c2346fe0938dd2 |
| route_feats_eval2.json | 729363c520f9d8094cc75e6c4eda09ae7f8c49a3 |
| meas_g2c_tasks_ordered.txt | 1e3bec9fee7bee332dcb4c83381512a34d387ec3 |
| meas_g2c_tasks_routed_code.txt | 639aab860b2794a97d3ae7017877413b7d43319d |
| g2c_baseline_per_output.json | bc82247520d2ad66ff87f5005044c46db7a7e9f2 |

For the code files, compare `sha1sum arc_code_harness.py exp1_score.py` on the box with the laptop copy.

## 2. Box setup (fresh instance)

```bash
# on the box
cd /workspace && bash kit/setup.sh 2>&1 | tee logs/setup.log     # uv venv py3.12, vllm==0.27.1, aiohttp, model download
uv pip install --python /workspace/venv/bin/python -q aiohttp jinja2 tokenizers numpy   # harness deps (usually present)
M=/workspace/models/Qwen3.8-27B-FP8
sha1sum $M/chat_template.jinja $M/tokenizer.json
#   expect 08a763ee5e339981deac7c2761751798f063e444  chat_template.jinja
#          0d25c32fb12c8358f680661761004ea59ae8baac  tokenizer.json   (the copies the port was tested with)
```

`setup.sh` downloads `Qwen/Qwen3.8-27B-FP8` at revision `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a` into `$M` and ends with `SETUP_DONE`.

## 3. CPU checks on the box (before the GPU server)

```bash
PY=/workspace/venv/bin/python ; K=/workspace/kit ; B=/workspace/bench ; M=/workspace/models/Qwen3.8-27B-FP8
cd /workspace
$PY -I $K/arc_code_harness.py --selftest                      # "selftest OK"
$PY -I $K/arc_code_harness.py --sandbox-test | tee $B/sandbox_test.txt
```

`--sandbox-test` covers plan 1.10 item 2:
- an infinite loop is killed at about 5 s and the next input still runs;
- a 5 GB allocation fails cleanly with a MemoryError (RLIMIT_AS 4 GB);
- 10 forked children die with the process group;
- 1 MB of stdout is swallowed;
- the socket block works, RLIMIT_FSIZE 1 MB, NOFILE 64, CPU 35 s and nice 10 are seen inside the sandbox;
- the temp dir is removed after each call;
- 32 evaluations run through the 16-worker pool.

It must end with `ALL REQUIRED CHECKS PASS`. A `WARN` on the network namespace is acceptable: unprivileged Docker usually forbids `unshare`, and the rental box is disposable.

Mock dry run (about 1 min; proves the venv has aiohttp, jinja2 and tokenizers and the client works on this box):

```bash
$PY $K/mock_vllm_server.py --port 18000 --challenges $K/ev2_ch.json --tokenizer $M/tokenizer.json --inject-errors &
sleep 3
ARC_SANDBOX_TOTAL_S=4 $PY -I $K/arc_code_harness.py --eval --base-url http://127.0.0.1:18000/v1 \
  --template $M/chat_template.jinja --challenges $K/ev2_ch.json --solutions $K/ev2_sol.json \
  --tasks 981571dc,7b5033c1,1ae2feb7 --concurrency 3 --caps 4096,2048,2048,2048 --out $B/mock.jsonl
#   expect: 1ae2feb7 top2 [True, True, True] (forced), 7b5033c1 [True] (it 2, after one HTTP 500), 981571dc [True] (it 4)
kill %1
```

## 4. Start the vLLM server (E0 = the v5 flags)

Do not add `--enable-prefix-caching` or `--max-num-batched-tokens`. EXP-1 must run on the exact v5 engine configuration.

4xL4 (TP4, TRITON_ATTN):

```bash
export VLLM_ATTENTION_BACKEND=TRITON_ATTN VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_ALLOC_CONF=expandable_segments:True \
       VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
nohup /workspace/venv/bin/vllm serve $M --served-model-name qwen38 \
  --tensor-parallel-size 4 --kv-cache-dtype fp8 --attention-backend TRITON_ATTN \
  --max-model-len 81920 --max-num-seqs 24 --gpu-memory-utilization 0.94 \
  --reasoning-parser qwen3 --port 8000 --language-model-only \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"attention_backend":"TRITON_ATTN"}' \
  > /workspace/logs/serve_exp1.log 2>&1 &
```

1x H100 80GB (TP1, default attention backend; critic C5 step 3). Whether TP1 FP8 with MTP serves on 0.27.1 is unconfirmed, so give it the first 15 minutes; if it fails, fall back to 4xL4.

```bash
unset VLLM_ATTENTION_BACKEND
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_ALLOC_CONF=expandable_segments:True VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
nohup /workspace/venv/bin/vllm serve $M --served-model-name qwen38 \
  --tensor-parallel-size 1 --kv-cache-dtype fp8 \
  --max-model-len 81920 --max-num-seqs 24 --gpu-memory-utilization 0.92 \
  --reasoning-parser qwen3 --port 8000 --language-model-only \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  > /workspace/logs/serve_exp1.log 2>&1 &
```

Wait for it and check the start-up lines:

```bash
until curl -sf localhost:8000/health >/dev/null; do sleep 10; done; echo SERVER_UP
grep -E "KV cache|Maximum concurrency|speculative|attention block|ERROR|Traceback" /workspace/logs/serve_exp1.log | tail -20
#   4xL4 reference (Kaggle v5): KV pool ~1,231,485 tokens, 15.03x concurrency at 81,920
```

`VLLM_USE_FLASHINFER_SAMPLER=0` is kept on the H100 too, so that the sampling path is the same as v5.

## 5. Metrics poller (whole session, every 10 s)

```bash
nohup $PY -I $K/arc_code_harness.py --metrics --base-url http://127.0.0.1:8000/v1 \
  --metrics-out $B/exp1_metrics.jsonl --metrics-interval 10 > $B/metrics.log 2>&1 &
```

Each line holds `{"t", "ok", "m": {vllm:* sample: value}}`: generation and prompt token counters, running and waiting requests, KV use and preemptions. Histogram buckets are dropped.

## 6. G0 smoke (plan section 4, 10-24 row)

This uses a small cap and its own request log, because its requests are not reusable at the real caps.

```bash
COMMON="--base-url http://127.0.0.1:8000/v1 --model qwen38 --template $M/chat_template.jinja \
  --challenges $K/ev2_ch.json --solutions $K/ev2_sol.json --task-list $K/meas_g2c_tasks_ordered.txt"
$PY -I $K/arc_code_harness.py --eval $COMMON --code-tasks $K/meas_g2c_tasks_routed_code.txt \
  --pilot 3 --pilot-iters 1 --gate g0 --caps 8192 --concurrency 3 \
  --out $B/exp1_g0.jsonl --requests-log $B/exp1_g0.requests.jsonl ; echo "G0 exit $?"
```

Exit 0 means G0 passed:
- 3/3 tasks gave a parsed code block;
- the sandbox evaluated them;
- every request has server usage;
- there were no HTTP errors.

Exit 3 means stop and fix. The report is `$B/exp1_g0.g0_gate.json`.

## 7. Pilot gate (critic C5 step 4)

The pilot runs the first 10 code-routed tasks, iteration 1 only, at the real caps. Its completions go into the main request log, so phase A re-uses them through `--resume`.

```bash
$PY -I $K/arc_code_harness.py --eval $COMMON --code-tasks $K/meas_g2c_tasks_routed_code.txt \
  --pilot 10 --pilot-iters 1 --concurrency 24 \
  --out $B/exp1_pilot.jsonl --requests-log $B/exp1_requests.jsonl 2>&1 | tee $B/exp1_pilot.log ; echo "pilot exit ${PIPESTATUS[0]}"
```

It passes (exit 0) only if all four hold:
- code blocks in at least 90% of iterations;
- forced-commit code compiles in at least 80% of cases (n/a if nothing was forced);
- at least 1 verified program;
- 0 sandbox crashes.

Otherwise it exits 3 with the failing checks printed. The full report is `$B/exp1_pilot.pilot_gate.json`.

If the only failing check is `verified programs`, the mechanics may still be fine on 10 hard tasks. Running `--pilot-iters 2` with `--resume` re-uses iteration 1 and tells hardness apart from a broken loop. Whether to go on is Eesh's call.

## 8. Phase A: the full run

```bash
nohup $PY -I $K/arc_code_harness.py --eval $COMMON --concurrency 24 --hours 4 --resume \
  --out $B/exp1_R.jsonl --requests-log $B/exp1_requests.jsonl > $B/exp1_R.log 2>&1 &
tail -f $B/exp1_R.log      # one line per finished task: tokens, DET, top-2 on all its test inputs, last log line
```

The order is the 21 code-routed tasks first, then the 22 others, with up to 24 chains at once and one request in flight per chain.

Each chain runs at most 4 iterations with caps 32768/24576/24576/16384. Each request asks for cap + 6144 tokens, and a forced commit (`FORCE_COMMIT_CODE`) gets 6144 more. The task budget is 110K generated tokens, and a chain stops at its first verified program.

Every request satisfies `prompt + cap + 12288 <= 81904`, counted with the real tokenizer. On a crash or restart, rerun the same command: `--resume` skips every task already finished in `--out` under the same config and serves every completed request from the log for the rest. A server outage makes requests wait for `/health` (up to `--server-wait`, default 1800 s) and re-send, so a vLLM restart inside that window loses nothing. Then score `exp1_R.jsonl`; the scorer uses the last record per task.

Partial read after about 1.5 h (the code-routed tasks finish first):

```bash
SC="--challenges $K/ev2_ch.json --solutions $K/ev2_sol.json --nvarc $K/nvarc_submission.json --votes $K/route_feats_eval2.json"
$PY -I $K/exp1_score.py --results $B/exp1_R.jsonl $SC --allow-partial --out $B/exp1_score_partial.json
```

## 9. Phase B: cap replay (from the request log alone)

```bash
$PY -I $K/arc_code_harness.py --replay $COMMON --requests-log $B/exp1_requests.jsonl \
  --replay-caps 8192,16384,24576 --concurrency 24 --replay-out $B/exp1_replay.jsonl 2>&1 | tee $B/exp1_replay.log
```

Every task's iteration-1 trace is rebuilt from the log. The prompt is re-rendered, and its sha1 must match the logged one. The trace is then truncated at T = 8K/16K/24K tokens, followed by `FORCE_COMMIT_CODE` and 6144 tokens, and evaluated:
- a trace that ended naturally within T keeps its own result;
- a trace whose thinking closed before T is continued instead of forced.

A truncation at T tokens equals a `think_then_code` cap of T - 6144. Replay requests go to `$B/exp1_replay.requests.jsonl`.

## 10. Score and verdict

```bash
$PY -I $K/exp1_score.py --results $B/exp1_R.jsonl $SC --replay $B/exp1_replay.jsonl \
  --metrics $B/exp1_metrics.jsonl --out $B/exp1_score.json | tee $B/exp1_score.txt
```

The scorer prints, per bucket (all / code-routed 21 tasks, 25 outputs / direct-routed 22 tasks, 23 outputs):
- H@1 and H@2: harness alone, over the top-2 `code_ranked` grids;
- **H_deploy**: `merge_attempts` with the real NVARC grids and votes;
- generated tokens and DET_H, where DET_H = generated + 0.17 x prefilled prompt tokens from `usage`;
- the G2c baseline: overall 15/48 at 3.067M DET; code 3/25 at 1.746M DET (1.427M stage-1 tokens); direct 12/23 at 1.321M DET (1.132M stage-1);
- **rho**, with its 80%/90% paired bootstrap lower bounds (task-level, 10,000 draws, seed 20261024);
- **rho_it1**: iteration-1 candidates and tokens only.

Then the G1 verdict from `exp1_score.g1_verdict()`. Its rules are `G1_RULES`, pre-registered on 10-24:

| Outcome | Rule |
|---|---|
| **GOLD-ALIVE** | H_deploy >= 27/48 counting only candidates written within 75K tokens per task, generated tokens (counted to 75K per task) <= 3.2M, precision >= 0.6, 0 lost sandbox results. Run EXP-1b next |
| **HYBRID-GO** | rho >= 1.25, the rho 80% lower bound >= 1.0 (C3.1), H_deploy >= 15, precision >= 0.5, 0 lost sandbox results |
| **KILL** | rho < 1.0, or H_deploy <= 12 |
| **MARGINAL** | Any other case. It ships only the buckets whose bucket rho >= 1.5, and only if the code-routed subset reaches >= 6/25 at <= 1.6M generated (D2); otherwise KILL |
| **v8 code route** (separate, C3.2 + C3.3) | code-bucket rho_it1 >= 1.25, its 80% lower bound >= 1.0, and 0 lost results. If this holds, an overall KILL still leaves the track open for a v8 with code chains on code-routed tasks only |

Also reported:
- verified precision, and its Jeffreys mean for the merge prior;
- H_deploy recomputed with that measured prior;
- the NVARC-displacement estimate per tier (C3.6);
- per-iteration conditional verify rates;
- whether the literal-count rule separates right from wrong verified programs;
- sandbox outcome kinds;
- full-load generation tok/s from `/metrics`, against the 389-400 reference.

## 11. Copy back and stop

```bash
# on the laptop
mkdir -p $R/work_2026-10-24/gold/exp1_results
scp -P $PORT "$BOX:/workspace/bench/exp1_*" "$BOX:/workspace/bench/sandbox_test.txt" "$BOX:/workspace/logs/serve_exp1.log" \
    $R/work_2026-10-24/gold/exp1_results/
```

Then stop the instance: Eesh, or the auto-stop watcher. The request log holds the raw completions, roughly 20-60 MB, which is what makes phase B and any later replay possible.

## 12. Files written

| File | Content |
|---|---|
| `exp1_R.jsonl` | A header line `{"type": "header"}` with the config, file sha1s and sandbox info, then one `{"type": "task"}` line per task. Each task line has tokens, prompt tokens, DET, requests, errors, sandbox crashes, per-iteration records (cap, clamp, feedback level, mode natural/forced/continued, tokens, prefill, has_code, compiles, sandbox kind, score, verified) and candidates (code, test grids, score, verified, iteration, cum_tokens, literal count) |
| `exp1_requests.jsonl` | One line per request attempt (D3). Fields: run, task, iteration, kind (think / force_commit / continue / replay), cap, max_tokens (and the requested value, clamped flag), prompt_sha1, prompt_chars, prompt_tokens_local, usage_prompt_tokens, usage_completion_tokens, usage_source, finish_reason, status (ok / error / cancelled), http_status, error, attempt, ts, t_end, seconds, ttft, cached, text (the raw completion) |
| `exp1_metrics.jsonl` | vLLM `/metrics` samples |
| `exp1_pilot.pilot_gate.json`, `exp1_g0.g0_gate.json` | Gate reports |
| `exp1_replay.jsonl` | Phase B, one line per (task, T): kind, tokens, prompt tokens, DET, has_code, compiles, candidate |
| `exp1_score.json`, `exp1_score.txt` | Everything above plus the verdict |

## 13. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `numpy is not importable in the sandbox` | The sandbox interpreter (`ARC_SANDBOX_PYTHON`, default: the harness's own python) lacks numpy | Use the venv python. Do not switch to `/usr/bin/python3`: it has scipy, and EXP-1 must match Kaggle's numpy-only venv |
| HTTP 400 "maximum context length" in the request log | Should not happen: requests are clamped to 81904. Check that `--max-model-len` matches the server | Pass `--max-model-len` equal to the server's value |
| Iterations with `error: http 4xx` | The request's own fault (not 429); the chain lost that iteration only | Read the error text; a context-length 400 means `--max-model-len` is wrong |
| `stop: server unavailable` / `stop_reason: server` | A 5xx / 429 / dropped stream survived its retries (5 s, 20 s backoff), then `/health` stayed down for `--server-wait` (default 1800 s) or the request kept failing for `--wait-rounds` rounds on a healthy server. The chain stopped; the scorer refuses it | Check the server log, restart it if it died, then rerun the same command: `--resume` skips finished tasks and re-runs only the stopped ones |
| `sandbox_crashes > 0` | A harness-side sandbox failure: spawn error, or the driver could not start | Read `detail` in the iteration record; HYBRID-GO requires 0 |
| Scorer: "eval2 indexing mismatch" | The combined eval2 copy was used | Rerun on `ev2_ch.json` / `ev2_sol.json` |
| Scorer: "results cover n/43 tasks" | The run has not finished, or tasks failed | `--resume`, or `--allow-partial` for a readout |
