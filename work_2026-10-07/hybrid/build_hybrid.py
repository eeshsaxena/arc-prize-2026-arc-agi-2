"""Build the NVARC + Qwen3.8 hybrid notebook (v4h) from the v3 notebook that passed on Kaggle.

Changes vs v3 (everything else byte-identical):
  cell 0  markdown: a hybrid section on top
  cell 1  + T_SWITCH_MIN / nvarc_end_time, + background offline install of the vLLM venv (CPU)
  cell 6  pass B can be switched off with HYBRID_NO_PASSB=1 (Qwen gets that time instead)
  cell 7  starter runs until nvarc_end_time with HYBRID_NO_PASSB=1
  cell 9  new: %%writefile qwen_phase.py
  cell 10 new: run the Qwen phase (rerun: until 12 h - 20 min; commit: 40-min smoke + tok/s + score)
v6: cell 1 starts a background copy of the Qwen weights to /tmp/qwen (8 parallel cp, largest first) once NVARC's
model is on all 4 GPUs, at the latest 15 min in; cell 10 uses it only if it finished with every file size
matching (else kills it), passes --max-num-batched-tokens MAX_BATCHED (env, default 8192, 0 = omit) in both modes,
and in commit mode adds --sweep-margin 480 --abort-at 6144. Judge the v6 commit with
work_2026-10-23/v6_commit_readout.py (A1 changes the commit workload, so the final tok/s line is not comparable).
v8: HARNESS=R inserts `%%writefile arc_code_harness.py` (the Mode R port, byte for byte from HARNESS_SRC, default
work_2026-10-24/gold/duck_harness/port/arc_code_harness.py) before the qwen_phase.py cell and adds `--harness R` to
both modes; commit mode also gets `--min-code-tasks 4 --code-caps 2048,2048,8192 --code-answer-cap 2048`, so the
~25-min smoke test runs >= 4 code chains through forced commits, sandbox evaluations and feedback iterations, the third
one under a binding time-aware cap (the hidden run keeps the EXP-1 settings: caps 32768/24576/24576/16384, code 6144).
HARNESS unset (or off): the version-7 build, cell for cell (cell 9 carries the current qwen_phase.py, which with
--harness off behaves as version 7). Judge the v8 commit with work_2026-10-27/v8_tests/v8_commit_readout.py.
v8-A: HARNESS=A writes the same cell from HARNESS_SRC (must carry the EXP-2b Mode A compaction) and passes
`--harness A --code-min-cells A_MIN_CELLS` (env, default 600; 0 = every routed task gets a Mode A session) in both
modes; commit mode adds `--min-code-tasks 4 --a-final-margin 300` so the 40-min smoke test runs >= 4 sessions on the
prefix-caching server (the hidden run keeps --a-final-margin 600).
v7.3: ROWS8=1 patches cell 5 (arc_solver.py, pass A only): turbo-DFS decodes the two 4-row batches of one output and
one shape class (id/rot180 + T.rot90/T.rot270, rot90/rot270 + T/T.rot180: same prompt length) as one 8-row batch when
that prompt has <= 3600 tokens, with a window of 135 s per view capped at 1740 s since the task started (version 7's
worst case); a CUDA OOM decodes the two 4-row halves instead, and any other failure in a task with merged batches
redoes the rest of that task with version 7's batches (FORGE_PLAN row 1; bench + gate G-R:
work_2026-10-27/forge/nvarc-stage/kaggle_bench/). ROUTE_ORDER=r1 (or v7) appends `--route-order r1` to both
qwen_extra strings (qwen_phase.py's routed-output order, FORGE_PLAN row 5). Both unset (or ROWS8=0): the build above,
cell for cell.
v7.3 TB: INLINE_COMMIT=1 inserts, before the run cell, a cell that writes the patched vLLM thinking-budget holder
(TB_SRC, default work_2026-10-27/forge/outside-in/thinking_budget_state_patched.py, sha256 checked here, embedded as a
string the way FP8CFG embeds its configs, so no IPython cell transform can touch a byte) to
/kaggle/working/thinking_budget_state_patched.py, and appends `--inline-commit --tb-patch <that file>` to both qwen_extra
strings (qwen_phase.py commits inside the stage-1 request, FORGE_PLAN row 3; it re-checks the sha and installs the
file only over vLLM 0.27.1's own, else runs version 7). Needs HARNESS off and PREFIX_CACHE unset. Unset (or 0): the
build above, cell for cell.
v7.4 T (X1-T, GOLD2_PLAN 5.2.1): QWEN_TEMP=<float in [0.0, 2.0]> (plain decimal, e.g. 1.0) replaces version 7's
hard-coded sampling temperature 0.6 in the EMBEDDED qwen_phase.py (cell 9) only: the one request body in Runner.stream,
which every Qwen request goes through (stage 1, the two-stage commit, the TB inline request and its fallback commit,
PROBE_TB, the harness generator), plus one log line after the 'model ...' line: "QWEN_TEMP: temperature <t> on every
request (version 7: 0.6; top_p 0.95, top_k 20 unchanged)". qwen_phase.py on disk is never changed (the rehearsal kit
tests its sha), and a second temperature or request site in it fails the build. Unset (or ''): the build above, cell
for cell.
Writes hybrid_nb/arc-agi2-hybrid-v4.ipynb + kernel-metadata.json.
"""
import copy, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "v3_push")
OUT = os.path.join(HERE, "hybrid_nb")
os.makedirs(OUT, exist_ok=True)
T_SWITCH_MIN = int(os.environ.get("T_SWITCH_MIN", "330"))
MAX_BATCHED = int(os.environ.get("MAX_BATCHED", "8192"))  # v6 A/B: the v6 commit log decides adoption
MBT = f"--max-num-batched-tokens {MAX_BATCHED}" if MAX_BATCHED > 0 else ""
HARNESS = os.environ.get("HARNESS", "off").strip() or "off"  # v8: R = Mode R code harness phase
assert HARNESS in ("off", "R", "A"), f"HARNESS must be off, R or A, not {HARNESS!r}"
HARNESS_SRC = os.environ.get("HARNESS_SRC") or os.path.join(HERE, "..", "..", "work_2026-10-24", "gold", "duck_harness",
                                                            "port", "arc_code_harness.py")
A_MIN_CELLS = int(os.environ.get("A_MIN_CELLS", "600"))
if HARNESS == "A":
    HARNESS_RERUN = f"--harness A --code-min-cells {A_MIN_CELLS}"
    HARNESS_COMMIT = f"--harness A --code-min-cells {A_MIN_CELLS} --min-code-tasks 4 --a-final-margin 300"
    assert "_drop_reasoning" in open(HARNESS_SRC, encoding="utf-8").read(), "HARNESS_SRC lacks Mode A compaction"
else:
    HARNESS_RERUN = "--harness R"
    HARNESS_COMMIT = "--harness R --min-code-tasks 4 --code-caps 2048,2048,8192 --code-answer-cap 2048"

nb = json.load(open(os.path.join(SRC, "arc-agi2-nvarc-v3.ipynb"), encoding="utf-8"))
cells = nb["cells"]
src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])


def setsrc(i, s):
    cells[i]["source"] = s


# cell 0
setsrc(0, f"""# v4h: NVARC + Qwen3.8-27B hybrid

1. **NVARC (unchanged v3 pass A, cheap-first)** runs for the first {T_SWITCH_MIN} min. v3's leftover pass B is off.
2. **Qwen3.8-27B-FP8** (vLLM 0.27.1, TP4, FP8 KV, Triton attention, MTP k=2; installed offline from
   `eeshsaxena/qwen38-vllm0271-py312` (standalone CPython 3.12 + cp312 wheels)) then runs until 12 h - 20 min on the outputs NVARC is least sure of
   (no candidate, or fewer than 4 votes for its top grid). NVARC keeps attempt_1; Qwen's grid goes into attempt_2
   (attempt_1 where NVARC had nothing). Requests: arcprize-style prompt, xhigh effort, 45K-token thinking cap with a
   forced commit, adaptive caps near the deadline, and a final sweep that force-commits every trace still running.
3. Any failure in the Qwen phase leaves NVARC's submission.json in place.

""" + src(cells[0]))

# cell 1
c1 = src(cells[1])
assert c1.strip().endswith("global_end_time = time.time() + 12 * 3600 - 600"), c1
setsrc(1, c1 + f"""

# v4h: NVARC gets the first T_SWITCH_MIN minutes, Qwen3.8-27B the rest (cells 9-10). The offline vLLM
# venv installs in the background now (CPU only) so it is ready when NVARC hands over the GPUs.
import os, glob, subprocess
T_SWITCH_MIN = {T_SWITCH_MIN}
nvarc_end_time = min(global_end_time, time.time() + T_SWITCH_MIN * 60)
_tgz = glob.glob("/kaggle/input/**/python312.tar.gz", recursive=True)
_whl = glob.glob("/kaggle/input/**/wheels312/vllm-0.27.1-*.whl", recursive=True)
if _tgz and _whl:
    _W = os.path.dirname(_whl[0])
    # vLLM 0.27.1 needs Python >= 3.12 at runtime (this image is 3.11), so the venv is built from a bundled
    # standalone CPython 3.12. The system python and pip are never touched (the unsloth utility-script dir
    # is read-only), and PYTHONPATH is dropped so the venv never sees Kaggle's library dirs.
    subprocess.Popen(["env", "-u", "PYTHONPATH", "bash", "-c",
                      f"(mkdir -p /tmp/py312 && tar xzf {{_tgz[0]}} -C /tmp/py312"
                      f" && nice -n 10 $(ls /tmp/py312/cpython-3.12*/bin/python3.12 | head -1) -m venv /tmp/qenv"
                      f" && nice -n 10 /tmp/qenv/bin/pip install --no-index --find-links {{_W}} vllm==0.27.1 aiohttp"
                      f" && touch /tmp/qenv_ok) > /tmp/qenv_install.log 2>&1"], start_new_session=True)
    print("vLLM py3.12 venv install started from", _W)
else:
    print("vLLM py3.12 bundle not found: the Qwen phase will be skipped")""" + r'''

# v6 storage insurance: once NVARC's model is on all 4 GPUs (+60 s), at the latest 15 min in, copy the Qwen weights
# to /tmp/qwen at idle IO and lowest CPU priority, 8 files at a time, largest first (one read stream on
# /kaggle/input is ~10x slower than 16: 10.5 vs 107 MB/s). Cell 10 uses the copy only if it finished and every
# file size matches; otherwise it kills the copy and reads /kaggle/input as before. Nothing here may break the run.
_qsrc, _qcopy, _qt1 = None, None, None
try:
    import shlex
    _qt1 = time.time()
    for _c in sorted(glob.glob("/kaggle/input/**/layers-0.safetensors", recursive=True)):
        if os.path.exists(os.path.join(os.path.dirname(_c), "chat_template.jinja")):  # qwen_phase.find_model's rule
            _qsrc = os.path.dirname(_c)
            break
    if _qsrc:
        _sh = ('set -o pipefail; why=timer; while [ $SECONDS -lt 900 ]; do '
               'if [ "$(timeout 20 nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null'
               ' | awk \'$1 > 6000\' | wc -l)" -ge 4 ]; then why=gpu; sleep 60; break; fi; sleep 10; done; '
               'if ionice -c3 -t true 2>/dev/null; then P="ionice -c3 -t nice -n 19"; else P="nice -n 19"; fi; '
               'rm -rf /tmp/qwen; mkdir -p /tmp/qwen; echo "start $(date +%s.%N) $why $P" > /tmp/qwen_copy.log; '
               '{ cd ' + shlex.quote(_qsrc) + ' && find -L . -type f -printf "%s %p\\n" | sort -rn | cut -d" " -f2-'
               ' | $P xargs -d "\\n" -P 8 -n 1 cp -L --parents -t /tmp/qwen; } 2> /tmp/qwen_copy.err; rc=$?; '
               'echo "end $(date +%s.%N) rc $rc" >> /tmp/qwen_copy.log')
        _qcopy = subprocess.Popen(["bash", "-c", _sh], start_new_session=True,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("storage insurance: copy of", _qsrc, "to /tmp/qwen starts once NVARC is on all 4 GPUs (at the latest in 15 min)")
    else:
        print("storage insurance: no Qwen weights found, no copy")
except Exception as _e:
    print("storage insurance not started:", repr(_e))''')

# cell 5 (v7.3): ROWS8=1 = 8-row turbo-DFS batches for prompts of <= 3600 tokens (pass A); unset / 0 = version 7
_r8 = os.environ.get("ROWS8", "0").strip() or "0"
assert _r8 in ("0", "1"), f"ROWS8 must be 0 or 1, not {_r8!r}"
ROWS8 = _r8 == "1"
ROWS8_SRC = r'''# v7.3 ROWS8 (build_hybrid.py ROWS8=1): a turbo-DFS model call costs about the same with 8 rows as with 4 (fixed
# per-call overhead), and the rows of a batch move in lockstep, so a merged batch never makes more calls than its two
# halves did. Pass A merges the two 4-row batches of one output and one shape class (same prompt length) when the
# prompt has <= ROWS8_MAX_CTX tokens. A merged batch gets ROWS8_WINDOW s per view, capped so that no task runs past
# ROWS8_TASK_CAP s (version 7's worst case: a last batch started at 1200 s plus its 540 s). Other batches: version 7.
ROWS8_MAX_CTX = 3600
ROWS8_WINDOW = 135
ROWS8_TASK_CAP = 1740


def rows8_batches(batches, eval_ds, formatter, tokenizer, max_ctx=ROWS8_MAX_CTX):
    """Merge version 7's 4-row batches pairwise. A batch whose views share one output and one prompt length of
    <= max_ctx tokens takes the LAST later batch with the same output and length: id/rot180 pairs with T.rot90/T.rot270
    and rot90/rot270 with T/T.rot180. The merged batch takes the place of its first half; every other batch is kept as
    it is. Returns (batches, {tuple(merged batch): number of views in its first half})."""
    lane = {}
    for subkeys in batches:
        for subkey in subkeys:
            lane[subkey] = (subkey.split(".")[0], len(tokenizer.encode(eval_ds.get(subkey, formatter)["input"])))

    def lane_of(subkeys):  # (output, prompt length) shared by every view, else None
        lanes = {lane[subkey] for subkey in subkeys}
        return lanes.pop() if len(lanes) == 1 else None

    merged, halves, used = [], {}, set()
    for i, subkeys in enumerate(batches):
        if i in used:
            continue
        key, j = lane_of(subkeys), None
        if key is not None and key[1] <= max_ctx:
            j = next((j for j in range(len(batches) - 1, i, -1) if j not in used and lane_of(batches[j]) == key
                      and len(subkeys) + len(batches[j]) <= 8), None)
        if j is None:
            merged.append(subkeys)
        else:
            used.add(j)
            merged.append(subkeys + batches[j])
            halves[tuple(merged[-1])] = len(subkeys)
    return merged, halves


def rows8_dfs(model, tokens, n_first, max_new_tokens, max_score, end_time, task_start, oom, rank=0):
    """Decode one merged batch with a window of ROWS8_WINDOW s per view, capped at ROWS8_TASK_CAP s after the task
    started. On a CUDA OOM (and for the rest of the task once one happened: oom[0]) the two halves run one after the
    other as 4-row batches. Returns inference_turbo_dfs's [(row, beams)], rows numbered in the merged batch."""
    t0 = time.time()
    if not oom[0]:
        window = min(ROWS8_WINDOW * len(tokens), ROWS8_TASK_CAP - (t0 - task_start))
        try:
            result = inference_turbo_dfs(model, tokens, max_new_tokens, max_score, end_time, window)
            print(f"[Rank {rank}] rows8: {len(tokens)} rows, ctx {len(tokens[0])}, window {window:.0f}s, "
                  f"dfs {time.time() - t0:.1f}s", flush=True)
            return result
        except torch.cuda.OutOfMemoryError:
            oom[0] = True
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[Rank {rank}] rows8: CUDA OOM on {len(tokens)} rows x {len(tokens[0])} tokens, 4-row halves for the "
              f"rest of this task", flush=True)
    result = []
    for lo, hi in ((0, n_first), (n_first, len(tokens))):
        window = min(540, ROWS8_TASK_CAP - (time.time() - task_start))
        result += [(lo + row, beams) for row, beams in
                   inference_turbo_dfs(model, tokens[lo:hi], max_new_tokens, max_score, end_time, window)]
    return result
'''
if ROWS8:
    import textwrap
    c5 = src(cells[5])
    assert c5.startswith("%%writefile arc_solver.py\n"), c5[:80]
    for old, new in (
            ("def turbo_dfs(model, logits, max_new_tokens, max_score, scores, pos, cache, start_time, end_time) -> dict:",
             "def turbo_dfs(model, logits, max_new_tokens, max_score, scores, pos, cache, start_time, end_time, window=540) -> dict:"),
            ("    while time.time() - start_time < 540 and time.time() < end_time:",
             "    while time.time() - start_time < window and time.time() < end_time:"),
            ("            end_time=end_time,\n        )\n\n        for batch_id, beams in next_suffixes.items():",
             "            end_time=end_time,\n            window=window,\n        )\n\n        for batch_id, beams in next_suffixes.items():"),
            ("def inference_turbo_dfs(model, prefix_tokens, max_new_tokens, max_score, end_time):",
             "def inference_turbo_dfs(model, prefix_tokens, max_new_tokens, max_score, end_time, window=540):"),
            ("        start_time=time.time(),\n        end_time=end_time,\n    )",
             "        start_time=time.time(),\n        end_time=end_time,\n        window=window,\n    )"),
            ("    return batches\n\n\ndef worker(rank, queue, end_time, cfg=None):",
             "    return batches\n\n\n" + ROWS8_SRC + "\n\ndef worker(rank, queue, end_time, cfg=None):"),
            ("                dfs_result = inference_turbo_dfs(model, tokens, max_new_tokens, max_score, end_time)\n",
             "                if tuple(subkeys) in rows8_halves:  # ROWS8: a merged batch (window, OOM split)\n"
             "                    dfs_result = rows8_dfs(model, tokens, rows8_halves[tuple(subkeys)], max_new_tokens, max_score,\n"
             "                                           end_time, start_time, rows8_oom, rank)\n"
             "                else:\n"
             "                    dfs_result = inference_turbo_dfs(model, tokens, max_new_tokens, max_score, end_time)\n")):
        assert c5.count(old) == 1, old
        c5 = c5.replace(old, new)
    # the decode loop of a task runs inside a retry: a failure with merged batches redoes the rest on version 7's
    head = "        with torch.inference_mode():\n"
    tail = ('        memory_allocated = torch.cuda.max_memory_allocated() // 1024**2\n'
            '        print(f"[Rank {rank}] allocated {memory_allocated}MB for inference")')
    assert c5.count(head) == 1 and c5.count(tail) == 1
    i, j = c5.index(head), c5.index(tail)
    loop = c5[i:j]
    assert loop.endswith("                            pickle.dump(decoded_result, f)\n\n"), loop[-120:]
    loop = loop.rstrip("\n") + "\n\n                rows8_done.update(subkeys)\n"
    c5 = c5[:i] + '''        # v7.3 ROWS8 (pass A only): pairs of 4-row batches of one output and shape class -> 8-row batches
        rows8_v7, rows8_halves, rows8_done, rows8_oom = batches, {}, set(), [False]
        if not cfg["batch_by_length"]:
            try:
                batches, rows8_halves = rows8_batches(batches, eval_ds, formatter, tokenizer)
            except Exception as e:
                print(f"[Rank {rank}] rows8 batching failed for puzzle {key}, version 7 batches: {e!r}", flush=True)
                batches, rows8_halves = rows8_v7, {}

        for rows8_try in range(2):  # ROWS8: after a failure with merged batches the rest runs on version 7's batches
            try:
''' + textwrap.indent(loop, " " * 8) + '''                break
            except Exception as e:
                if not rows8_halves:
                    raise
                import traceback
                print(f"[Rank {rank}] rows8 failed for puzzle {key}, version 7 batches for the rest: {e!r}", flush=True)
                traceback.print_exc()
                batches = [subkeys for subkeys in rows8_v7 if not set(subkeys) <= rows8_done]
                rows8_halves = {}
            gc.collect()
            torch.cuda.empty_cache()

''' + c5[j:]
    compile(c5.split("\n", 1)[1], "arc_solver.py", "exec")
    setsrc(5, c5)

# cell 6
c6 = src(cells[6])
old = "        if all(not p.is_alive() for p in ctx.processes):\n            run_pass_b(test_path, keys, args.end_time)"
assert c6.count(old) == 1
setsrc(6, c6.replace(old, "        if os.getenv(\"HYBRID_NO_PASSB\"):  # v4h: the Qwen phase gets this time instead\n"
                          "            print(\"[pass-B] off (hybrid)\", flush=True)\n"
                          "        elif all(not p.is_alive() for p in ctx.processes):\n"
                          "            run_pass_b(test_path, keys, args.end_time)"))

# cell 7
c7 = src(cells[7])
assert c7.startswith("!UNSLOTH_DISABLE_STATISTICS=1") and c7.rstrip().endswith("--end-time {global_end_time}")
setsrc(7, "!HYBRID_NO_PASSB=1 " + c7[1:].replace("--end-time {global_end_time}", "--end-time {nvarc_end_time}"))

# cells 9, 10
qp = open(os.path.join(HERE, "qwen_phase.py"), encoding="utf-8").read()
# v7.4 T: QWEN_TEMP = the sampling temperature of every Qwen request, patched into the embedded copy only (the file on
# disk keeps version 7's 0.6); unset / '' = version 7
_qt = os.environ.get("QWEN_TEMP", "").strip()
QWEN_TEMP = None
if _qt:
    import re as _re
    assert _re.fullmatch(r"[0-9]+(\.[0-9]*)?|\.[0-9]+", _qt) and 0.0 <= float(_qt) <= 2.0, \
        f"QWEN_TEMP must be a float in [0.0, 2.0], not {_qt!r}"
    QWEN_TEMP = float(_qt)
    # one request site (Runner.stream's body: stage 1, commits, TB, PROBE_TB, harness) and one temperature in the file
    _body = '"temperature": 0.6, "top_p": 0.95,\n                "top_k": 20,'
    assert qp.count(".post(") == 1 and qp.lower().count("temperature") == 1 and qp.count(_body) == 1, \
        "qwen_phase.py: expected one request body with temperature 0.6 (top_p 0.95, top_k 20) and no other temperature"
    qp = qp.replace(_body, _body.replace('"temperature": 0.6', f'"temperature": {QWEN_TEMP!r}'))
    _at = ('    log(f"model {model_dir}; tasks {tasks_path} ({len(tasks)}); {(args.end_time - time.time()) / 60:.0f} min '
           'left")\n')
    assert qp.count(_at) == 1, "qwen_phase.py: the 'model ...' log line moved"
    qp = qp.replace(_at, _at + f'    log("QWEN_TEMP: temperature {QWEN_TEMP!r} on every request (version 7: 0.6; top_p '
                                '0.95, top_k 20 unchanged)")\n')
c9 = copy.deepcopy(cells[7]); c9["source"] = "%%writefile qwen_phase.py\n" + qp
c10 = copy.deepcopy(cells[7]); c10["source"] = '''# v4h phase 2: Qwen3.8-27B on the outputs NVARC is least sure of (qwen_phase.py). Any failure here
# leaves NVARC's submission.json (written by the cell above) in place.
import os, time, json, shutil
rerun_mode = os.getenv("KAGGLE_IS_COMPETITION_RERUN")
_t = time.time()
while not os.path.exists("/tmp/qenv_ok") and time.time() - _t < 900:
    time.sleep(10)
if os.path.exists("/tmp/qenv_ok") and os.path.exists("submission.json"):
    if rerun_mode:
        qwen_end, qwen_extra = global_end_time - 600, "@MBT@"
    else:  # commit run: 40-min smoke test that also measures Kaggle's tok/s, on 24 outputs (v6: + A1 mechanics)
        shutil.copy("submission.json", "/tmp/submission_nvarc.json")
        qwen_end, qwen_extra = min(global_end_time - 600, time.time() + 40 * 60), "--max-outputs 24 --min-start 600 --admit-margin 300 --probe --sweep-margin 480 --abort-at 6144 @MBT@"
    _mdir = ""
    try:  # v6 storage insurance (cell 1): /tmp/qwen only if the copy finished and every file size matches
        import signal, subprocess
        def _mnt(p):  # filesystem type, device and mount point of p (/proc/mounts, else df -T); never raises
            try:
                best = None
                for l in open("/proc/mounts"):
                    f = l.split()
                    if len(f) >= 3 and (p == f[1] or p.startswith(f[1].rstrip("/") + "/")) and (best is None or len(f[1]) >= len(best[2])):
                        best = (f[2], f[0], f[1])
                if best:
                    return "%s %s on %s" % best
            except Exception:
                pass
            try:
                return " ".join(subprocess.run(["df", "-T", p], capture_output=True, text=True, timeout=30).stdout.split()[-7:])
            except Exception as e:
                return "? (%r)" % e
        _src = globals().get("_qsrc")
        if _src:
            _L = open("/tmp/qwen_copy.log").read().split() if os.path.exists("/tmp/qwen_copy.log") else []
            _t0 = float(_L[1]) if len(_L) > 1 and _L[0] == "start" else None
            _rc = _L[_L.index("rc") + 1] if "rc" in _L and _L.index("rc") + 1 < len(_L) else None
            _qt = globals().get("_qt1")
            _why = (_L[2] + (f", {_t0 - _qt:.0f} s after cell 1" if _qt else "")) if _t0 and len(_L) > 2 else "-"
            _n = _bad = _tot = _got = 0
            for _r, _, _fs in os.walk(_src, followlinks=True):
                for _f in _fs:
                    _s = os.path.join(_r, _f)
                    _d = os.path.join("/tmp/qwen", os.path.relpath(_s, _src))
                    _sz = os.path.getsize(_s)
                    _dz = os.path.getsize(_d) if os.path.isfile(_d) else -1
                    _n, _tot, _got, _bad = _n + 1, _tot + _sz, _got + max(0, _dz), _bad + (_dz != _sz)
            _ok = _rc == "0" and _n > 0 and _bad == 0
            if _rc is not None:
                _state, _sec = f"finished rc {_rc}", float(_L[_L.index("end") + 1]) - _t0
            else:  # still copying or still sleeping: stop it so it cannot slow the model load
                _state, _sec = ("killed while copying" if _t0 else "killed before start"), (time.time() - _t0 if _t0 else 0.0)
                try:
                    _qc = globals().get("_qcopy")
                    if _qc is not None and _qc.poll() is None:
                        os.killpg(_qc.pid, signal.SIGKILL)
                except Exception as _e:
                    print("[storage] kill failed:", repr(_e))
            _bw = globals().get("_W")
            print(f"[storage] copy {_state} (start: {_why}): {_got / 2**30:.2f} of {_tot / 2**30:.2f} GiB, {_n} files, {_bad} size mismatches, "
                  f"{_sec:.0f} s, {_got / 1e6 / max(_sec, 1e-6):.0f} MB/s; source {_src}: {_mnt(_src)}; /tmp: {_mnt('/tmp')}; "
                  f"vLLM bundle: {_mnt(_bw) if _bw else '?'} -> {'/tmp/qwen' if _ok else 'original dir'}", flush=True)
            if _ok:
                _mdir = "--model-dir /tmp/qwen"
        else:
            print("[storage] no copy: no Qwen weights were found in cell 1")
    except Exception as _e:
        _mdir = ""
        print("[storage] check failed, using the original dir:", repr(_e))
        try:
            import signal
            _qc = globals().get("_qcopy")
            if _qc is not None and _qc.poll() is None:
                os.killpg(_qc.pid, signal.SIGKILL)
        except Exception:
            pass
    get_ipython().system(f"env -u PYTHONPATH /tmp/qenv/bin/python qwen_phase.py --end-time {qwen_end} {qwen_extra} {_mdir}")
    if not rerun_mode:
        try:
            _sol = json.load(open("/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_solutions.json"))
            def _score(p):
                s = json.load(open(p))
                return sum(s[t][i]["attempt_1"] == g or s[t][i]["attempt_2"] == g
                           for t, o in _sol.items() if t in s for i, g in enumerate(o))
            print("*** commit eval: NVARC only", _score("/tmp/submission_nvarc.json"), "-> hybrid", _score("submission.json"))
        except Exception as e:
            print("commit scoring failed:", repr(e))
else:
    print("Qwen phase skipped: venv ready =", os.path.exists("/tmp/qenv_ok"))
    get_ipython().system("tail -20 /tmp/qenv_install.log")
'''
c10["source"] = c10["source"].replace("@MBT@", MBT)
assert "@MBT@" not in c10["source"]
new_cells = [c9, c10]
if HARNESS in ("R", "A"):  # v8: harness cell before qwen_phase.py, --harness R/A in both modes
    s10 = c10["source"]
    rr, cc = f'global_end_time - 600, "{MBT}"', f'--abort-at 6144 {MBT}"'
    assert s10.count(rr) == 1 and s10.count(cc) == 1, (rr, cc)
    s10 = s10.replace(rr, 'global_end_time - 600, "%s"' % " ".join(x for x in (HARNESS_RERUN, MBT) if x))
    c10["source"] = s10.replace(cc, '--abort-at 6144 %s"' % " ".join(x for x in (HARNESS_COMMIT, MBT) if x))
    ch = copy.deepcopy(cells[7])
    ch["source"] = "%%writefile arc_code_harness.py\n" + open(HARNESS_SRC, encoding="utf-8").read()
    new_cells = [ch, c9, c10]
    item4 = ("4. **v8 (`--harness R`):** routed tasks whose expected test output has >= 600 "
             "cells get one Mode R code chain each (`arc_code_harness.py`: write `transform()`, "
             "run it on the train pairs in a sandbox, retry with cell-diff feedback); the other "
             "routed outputs keep the direct path above. Chains and direct jobs share the server.\n"
             if HARNESS == "R" else
             "4. **v8-A (`--harness A`):** routed tasks whose expected test output has >= %d cells get one Mode A "
             "session each (`arc_code_harness.py`: a multi-turn Python REPL plus `submit_transform`, checked on the "
             "train pairs in a sandbox; the server runs with prefix caching, and old reasoning is dropped when the "
             "context fills). The other routed outputs keep the direct path above.\n" % A_MIN_CELLS)
    setsrc(0, src(cells[0]).replace("3. Any failure in the Qwen phase leaves NVARC's submission.json in place.\n",
                                    "3. Any failure in the Qwen phase leaves NVARC's submission.json in place.\n"
                                    + item4, 1))
FP8CFG = os.environ.get("FP8CFG", "").strip()  # v7.1: dir of L4-tuned block-FP8 configs (EXP-F); '' = version 7
PREFIX_CACHE = os.environ.get("PREFIX_CACHE", "0").strip() == "1"  # v7.2: --prefix-cache (EXP-P); unset = version 7
ROUTE_ORDER = os.environ.get("ROUTE_ORDER", "").strip()  # v7.3: --route-order (qwen_phase.py); unset = version 7
assert ROUTE_ORDER in ("", "v7", "r1"), f"ROUTE_ORDER must be v7 or r1, not {ROUTE_ORDER!r}"
_ic = os.environ.get("INLINE_COMMIT", "0").strip() or "0"  # v7.3 TB: --inline-commit (qwen_phase.py); unset = version 7
assert _ic in ("0", "1"), f"INLINE_COMMIT must be 0 or 1, not {_ic!r}"
INLINE_COMMIT = _ic == "1"
TB_SRC = os.environ.get("TB_SRC") or os.path.join(HERE, "..", "..", "work_2026-10-27", "forge", "outside-in",
                                                  "thinking_budget_state_patched.py")
TB_DST = "/kaggle/working/thinking_budget_state_patched.py"
if INLINE_COMMIT:
    assert not PREFIX_CACHE, "INLINE_COMMIT and PREFIX_CACHE are exclusive (branch T vs branch P)"
    assert HARNESS == "off", "INLINE_COMMIT needs HARNESS off (the watchdog and PROBE_TB run in the version 7 loop only)"
    import hashlib as _hl
    _tb = open(TB_SRC, "rb").read()
    assert _hl.sha256(_tb).hexdigest() == "3e93158af60ff646a5083a68400347e32ac61b4c5f9e3af91386b8077efcdbf0", \
        f"TB_SRC {TB_SRC} is not the patched holder qwen_phase.py accepts (TB_PATCHED_SHA)"
    _tb = _tb.decode("ascii")
_extra = (["--fp8-configs /kaggle/working/fp8_l4_configs"] if FP8CFG else []) + (["--prefix-cache"] if PREFIX_CACHE else [])
_extra += [f"--route-order {ROUTE_ORDER}"] if ROUTE_ORDER else []
_extra += [f"--inline-commit --tb-patch {TB_DST}"] if INLINE_COMMIT else []
if _extra:  # appended to both qwen_extra strings (rerun, commit smoke test)
    import re as _re
    _x = " ".join(_extra)
    s10 = c10["source"]
    s10, k = _re.subn(r'(qwen_end, qwen_extra = global_end_time - 600, ")([^"]*)(")',
                      lambda m: m.group(1) + (m.group(2) + " " if m.group(2) else "") + _x + m.group(3), s10)
    s10, k2 = _re.subn(r'(qwen_end, qwen_extra = min\(global_end_time - 600, time.time\(\) \+ 40 \* 60\), ")([^"]*)(")',
                       lambda m: m.group(1) + m.group(2).rstrip() + " " + _x + m.group(3), s10)
    assert k == 1 and k2 == 1, (k, k2)
    c10["source"] = s10
if FP8CFG:
    import glob as _glob
    _fp8 = {os.path.basename(p): json.load(open(p)) for p in sorted(_glob.glob(os.path.join(FP8CFG, "*.json")))}
    assert len(_fp8) == 5 and all("device_name=NVIDIA_L4" in n for n in _fp8), sorted(_fp8)
    cf = copy.deepcopy(c10)
    cf["source"] = ("# v7.1: L4-tuned Triton block-FP8 GEMM configs (EXP-F: vLLM 0.27.1 ships none for the L4); "
                    "qwen_phase.py --fp8-configs installs them\n# into the venv's vLLM before the server starts. Only a "
                    "speed-up: any failure leaves vLLM on its default configs.\nimport json, os\n_FP8 = "
                    + json.dumps(_fp8, separators=(",", ":")) + "\ntry:\n"
                    "    os.makedirs(\"/kaggle/working/fp8_l4_configs\", exist_ok=True)\n"
                    "    for _n, _c in _FP8.items():\n"
                    "        json.dump(_c, open(os.path.join(\"/kaggle/working/fp8_l4_configs\", _n), \"w\"))\n"
                    "    print(\"fp8 configs written:\", len(_FP8))\n"
                    "except Exception as _e:\n"
                    "    print(\"fp8 configs not written:\", repr(_e))\n")
    new_cells.insert(new_cells.index(c10), cf)
if INLINE_COMMIT:  # v7.3 TB: the patched holder as a file for qwen_phase.py --inline-commit --tb-patch
    ct = copy.deepcopy(c10)
    ct["source"] = ("# v7.3 inline commit (TB): the patched vllm/v1/sample/thinking_budget_state.py "
                    "(forge/outside-in/make_tb_patch.py, sha256 3e93158af60ff646...).\n# qwen_phase.py --inline-commit "
                    "re-checks the sha and installs it over the venv's file only if that is vLLM 0.27.1's; any failure "
                    "here or\n# there runs version 7's two-stage commit.\nimport hashlib\n_TB = " + json.dumps(_tb)
                    + "\ntry:\n"
                    "    with open(\"" + TB_DST + "\", \"w\", encoding=\"utf-8\", newline=\"\\n\") as _f:\n"
                    "        _f.write(_TB)\n"
                    "    print(\"patched holder written:\", len(_TB), \"bytes, sha256\", "
                    "hashlib.sha256(_TB.encode()).hexdigest()[:16], \"(qwen_phase.py wants 3e93158af60ff646)\")\n"
                    "except Exception as _e:\n"
                    "    print(\"patched holder not written:\", repr(_e))\n")
    new_cells.insert(new_cells.index(c10), ct)
for c in new_cells:
    c["outputs"] = []
    c["execution_count"] = None
cells += new_cells

with open(os.path.join(OUT, "arc-agi2-hybrid-v4.ipynb"), "w", encoding="utf-8", newline="") as f:
    f.write(json.dumps(nb, separators=(",", ":"), ensure_ascii=False))

meta = json.load(open(os.path.join(SRC, "kernel-metadata.json")))
meta.update(id="eeshsaxena/arc-agi2-hybrid-v4", title="arc-agi2-hybrid-v4", code_file="arc-agi2-hybrid-v4.ipynb",
            is_private=True)
# Source ORDER matters on Kaggle (2026-10-07 bisect, l4-start-test v2-v11): with the unsloth utility
# kernel first and the Qwen mirror last the session fails to start (empty log, ERROR) almost every time;
# wheelhouse first + Qwen mirror first starts reliably.
meta["kernel_sources"] = ["eeshsaxena/qwen38-vllm0271-py312"] + meta["kernel_sources"]
meta["model_sources"] = ["mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1"] + meta["model_sources"]
with open(os.path.join(OUT, "kernel-metadata.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(meta, f, indent=2)
    f.write("\n")
print("built", OUT, "T_SWITCH_MIN", T_SWITCH_MIN, "MAX_BATCHED", MAX_BATCHED, "cells", len(cells),
      *((f"HARNESS {HARNESS} from", os.path.normpath(HARNESS_SRC)) if HARNESS in ("R", "A") else ()),
      *(("A_MIN_CELLS", A_MIN_CELLS) if HARNESS == "A" else ()), *(("ROWS8",) if ROWS8 else ()),
      *(("ROUTE_ORDER", ROUTE_ORDER) if ROUTE_ORDER else ()), *(("INLINE_COMMIT",) if INLINE_COMMIT else ()),
      *(("QWEN_TEMP", QWEN_TEMP) if QWEN_TEMP is not None else ()))
