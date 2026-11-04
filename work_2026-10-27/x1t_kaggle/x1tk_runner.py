#!/usr/bin/env python3
"""X1-T-K runner (X1TK_PREREG.md): the 48 G2c keys at temperature 1.0 AND at 0.6 on ONE version-7 vLLM server, on
Kaggle 4x L4. Runs under the venv python (/tmp/qenv/bin/python), like qwen_phase.py, and owns the server.

Version 7, not a copy of it:
  - the server is started by the shipped qwen_phase.py's own start_server() with qwen_phase's own argparse defaults
    (read from its parser, never retyped): TP4, FP8 KV, TRITON_ATTN, max-model-len 81,920, --max-num-seqs 24, MTP k=2,
    gpu-memory-utilization 0.94; no --reasoning-config, no prefix caching, no --max-num-batched-tokens (plain v7);
  - every request goes through qwen_phase's own Runner.stream() (v7's streamed /v1/completions body). The T 0.6 arm
    uses the shipped module untouched; the T 1.0 arm uses a second copy whose ONE hard-coded `"temperature": 0.6,`
    is replaced, exactly what QWEN_TEMP does to the notebook's cell. Both stages of a key use the arm's module, so the
    temperature reaches stage 1 and the forced commit alike, as in v7 (one body for every request);
  - prompt, parser and FORCE_COMMIT are qwen_phase's (build_text, chat template with enable_thinking and xhigh effort,
    parse_grid).
G2c protocol (the 15/48 baseline, g2c.py): think cap = min(61,440, 81,920 - prompt - 4,096 - 64), answer cap 4,096,
two-stage commit on finish 'length' (the trace + FORCE_COMMIT if still thinking, else continued), no clamp.
Experiment only (no request changes): --clients sequences at once (18: the 61K cap overloads the 1.22M-token KV pool
at 24 with a full queue, x1tk_walltime_output.txt), --order (interleave = per key both arms adjacent, which first
alternating), one retry of a request that raised while the server stayed up, the time box (--admit-until: no new
key after it; --stop-at: every in-flight request is cancelled and recorded as cut), an engine-death monitor (the
server process exiting = X1TK_ENGINE_DEATH, everything stops; no restart), and a check of EVERY request body against
its arm's sampling fields (X1TK_BODY lines, body_mismatch in the summary).
Writes into --out: x1tk_T100.jsonl / x1tk_T060.jsonl (one record per key; cut / error records are not scored),
x1tk_runner.log (this log), x1tk_summary.json, vllm_server.log.

  python x1tk_runner.py --kit DIR --out DIR --stop-at EPOCH --admit-until EPOCH [--clients 18] [--order interleave]
"""
import argparse, asyncio, contextvars, hashlib, json, os, signal, subprocess, sys, time, types, urllib.request

ARMS = (("T", 1.0, "x1tk_T100.jsonl"), ("C", 0.6, "x1tk_T060.jsonl"))
TOP_P, TOP_K = 0.95, 20
TEMP_SITE = '"temperature": 0.6,'  # the one hard-coded sampling temperature in qwen_phase.py (Runner.stream)
BODY_KEYS = {"model", "prompt", "max_tokens", "temperature", "top_p", "top_k", "skip_special_tokens", "stream",
             "stream_options"}
ENV_KEYS = ("VLLM_ATTENTION_BACKEND", "VLLM_USE_FLASHINFER_SAMPLER", "PYTORCH_ALLOC_CONF", "VLLM_USE_V2_MODEL_RUNNER",
            "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "VLLM_NO_USAGE_STATS", "LD_LIBRARY_PATH")
STAGE = contextvars.ContextVar("stage", default="1")  # which stage the current task's request is (for the body log)
T0 = time.time()
LOGF = None


def log(*a):
    line = " ".join(str(x) for x in (time.strftime("%H:%M:%S"), "[x1tk +%.1fm]" % ((time.time() - T0) / 60)) + a)
    print(line, flush=True)
    if LOGF:
        LOGF.write(line + "\n")
        LOGF.flush()


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_qp(path, temperature=None):
    """qwen_phase as a module; with `temperature`, a copy whose single TEMP_SITE carries that value (None if the site
    is not there exactly once: the run must not start)"""
    src = open(path, encoding="utf-8").read()
    name = "qwen_phase"
    if temperature is not None:
        if src.count(TEMP_SITE) != 1:
            return None
        src = src.replace(TEMP_SITE, '"temperature": %r,' % float(temperature))
        name = "qwen_phase_t%03d" % round(100 * temperature)
    mod = types.ModuleType(name)
    mod.__file__ = path
    sys.modules[name] = mod
    exec(compile(src, path, "exec"), mod.__dict__)
    return mod


class _Grabbed(Exception):
    pass


def v7_args(qp):
    """qwen_phase's own argparse defaults (main() is entered only up to parse_args; nothing else of it runs)"""
    real, got = argparse.ArgumentParser.parse_args, {}

    def grab(self, args=None, namespace=None):
        got["ns"] = real(self, ["--end-time", "0"])
        raise _Grabbed()
    argparse.ArgumentParser.parse_args = grab
    try:
        qp.main()
    except _Grabbed:
        pass
    finally:
        argparse.ArgumentParser.parse_args = real
    return got["ns"]


class Shim:
    """The aiohttp session one arm's Runner posts through: checks every body against the arm's sampling fields and
    logs the first body of each stage (prompt left out)"""

    def __init__(self, session, arm, temp, summary):
        self.s, self.arm, self.temp, self.sm = session, arm, temp, summary

    def post(self, url, **kw):
        body = kw.get("json") or {}
        stage = STAGE.get()
        ok = (set(body) == BODY_KEYS and body.get("temperature") == self.temp and body.get("top_p") == TOP_P
              and body.get("top_k") == TOP_K and body.get("skip_special_tokens") is False and body.get("stream") is True
              and body.get("stream_options") == {"include_usage": True} and body.get("model") == "qwen38")
        self.sm["body_count"][self.arm] += 1
        if not ok:
            self.sm["body_mismatch"] += 1
        key = "%s%s" % (self.arm, stage)
        if key not in self.sm["bodies"] or not ok:
            b = {k: v for k, v in body.items() if k != "prompt"}
            self.sm["bodies"].setdefault(key, b)
            log("X1TK_BODY arm=%s stage=%s ok=%s %s" % (self.arm, stage, ok, json.dumps(b, sort_keys=True)))
        return self.s.post(url, **kw)


async def run(a, qp, mods, tok, tasks, sols, srv, summary):
    import aiohttp
    keys = json.load(open(os.path.join(a.kit, "g2c_targets.json")))[:a.max_outputs]
    base = json.load(open(os.path.join(a.kit, "g2c_baseline_per_output.json")))["outputs"]
    prompts, n_tok = {}, {}
    for k in keys:
        tid, idx = k.rsplit("_", 1)
        prompts[k] = tok.apply_chat_template([{"role": "user", "content": qp.build_text(tasks[tid], int(idx))}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=True,
                                             reasoning_effort="xhigh")
        n_tok[k] = len(tok(prompts[k])["input_ids"])
    bad = [(k, n_tok[k], base.get(k, {}).get("prompt")) for k in keys if n_tok[k] != base.get(k, {}).get("prompt")]
    summary["prompt_check"] = {"ok": not bad, "mismatch": bad[:8], "n": len(keys), "tokens": sum(n_tok.values())}
    log("X1TK_PROMPT_CHECK %s: %d prompts, %d tokens%s" % ("ok" if not bad else "MISMATCH", len(keys),
        sum(n_tok.values()), "" if not bad else " (%d differ from the baseline's counts: %s)" % (len(bad), bad[:4])))
    per = [[(arm, temp, path, k) for k in keys] for arm, temp, path in a.arms]
    if a.order == "interleave":
        plan = []
        for i, k in enumerate(keys):
            pair = [p[i] for p in per]
            plan += pair if i % 2 == 0 else pair[::-1]
    else:  # t-first: the T arm's 48, then the control's
        plan = [x for p in per for x in p]
    summary.update(order=a.order, clients=a.clients, n_requests=len(plan), think_cap=a.think_cap,
                   answer_cap=a.answer_cap, max_model_len=a.max_model_len)
    log("X1TK_PLAN order=%s clients=%d requests=%d think_cap=%d answer_cap=%d admit_until=%s stop_at=%s" % (
        a.order, a.clients, len(plan), a.think_cap, a.answer_cap, time.strftime("%H:%M:%S", time.gmtime(a.admit_until)),
        time.strftime("%H:%M:%S", time.gmtime(a.stop_at))))
    stats = {arm: {"n": 0, "ok": 0, "err": 0, "cut": 0, "skip": 0} for arm, _, _ in a.arms}
    inflight = {}

    def write(path, rec):
        with open(os.path.join(a.out, path), "a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def alive():
        return srv is None or srv.poll() is None

    async def one(runner, arm, temp, path, k):
        tid, idx = k.rsplit("_", 1)
        prompt, n_p = prompts[k], n_tok[k]
        cap = min(a.think_cap, a.max_model_len - n_p - a.answer_cap - 64)
        t0 = time.time()
        rec = {}
        for attempt in (0, 1):
            rec = {"key": k, "arm": arm, "temperature": temp, "top_p": TOP_P, "top_k": TOP_K, "prompt_tokens": n_p,
                   "cap": cap, "t_start": round(t0, 1)}
            if attempt:
                rec["retried"] = 1
            st = {"text": "", "tokens": 0}
            inflight[(arm, k)] = (rec, st)
            try:
                STAGE.set("1")
                fin = await runner.stream(prompt, cap, st)
                if fin not in ("stop", "length"):
                    raise RuntimeError("finish_reason %r" % (fin,))
                n1 = st["tokens"] if st.get("usage") else len(tok(st["text"], add_special_tokens=False)["input_ids"])
                text = st["text"]
                rec.update(stage1_tokens=n1, finish=fin, closed="</think>" in text)
                full = text
                if fin == "length":  # g2c: continue a closed trace, force-commit one still thinking
                    tail = text if "</think>" in text else text + qp.FORCE_COMMIT
                    st2 = {"text": "", "tokens": 0}
                    inflight[(arm, k)] = (rec, st2)
                    STAGE.set("2")
                    fin2 = await runner.stream(prompt + tail, a.answer_cap, st2)
                    if fin2 not in ("stop", "length"):
                        raise RuntimeError("stage-2 finish_reason %r" % (fin2,))
                    n2 = st2["tokens"] if st2.get("usage") else len(tok(st2["text"], add_special_tokens=False)["input_ids"])
                    full = tail + st2["text"]
                    rec.update(stage2_tokens=n2, mode="continued" if "</think>" in text else "forced",
                               stage2_text=st2["text"])
                else:
                    rec["mode"] = "natural"
                g = qp.parse_grid(full.rsplit("</think>", 1)[-1])
                rec.update(correct=g == sols[tid][int(idx)], parsed=g is not None, stage1_text=text)
                break
            except asyncio.CancelledError:
                raise
            except Exception as e:
                rec.update(error=repr(e)[:300], correct=False)
                log("[x1tk] %s arm %s attempt %d raised %s" % (k, arm, attempt, repr(e)[:200]))
                if not alive():
                    rec["engine_dead"] = 1
                    break
                try:
                    urllib.request.urlopen(runner.a.url + "/health", timeout=10)
                except Exception:
                    rec["engine_dead"] = 1
                    break
        inflight.pop((arm, k), None)
        rec["seconds"] = round(time.time() - t0, 1)
        write(path, rec)
        s = stats[arm]
        s["n"] += 1
        s["ok"] += int(bool(rec.get("correct")))
        s["err"] += int("error" in rec)
        log("[x1tk] %s %s %s %s %s ok=%s (%s: %d done, %d correct)" % (
            arm, k, rec.get("mode"), rec.get("stage1_tokens"), rec.get("stage2_tokens", ""), rec.get("correct"), arm,
            s["n"], s["ok"]))
        if rec.get("engine_dead"):
            summary["engine_death"] = True
            log("X1TK_ENGINE_DEATH: %s arm %s, the server is gone (rc %s)" % (k, arm, None if srv is None else srv.poll()))
            raise _Stop("engine_death")

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=4 * 3600),
                                     connector=aiohttp.TCPConnector(limit=a.clients + 8)) as s:
        runners = {}
        for arm, temp, path in a.arms:
            r = mods[arm].Runner(a.qargs, tok, tasks, {}, Shim(s, arm, temp, summary))
            r.wd = True  # an error event or a stream without finish_reason raises (version 7 would book it 'natural')
            runners[arm] = r
        queue = list(plan)

        async def worker():
            while queue:
                if time.time() > a.admit_until:
                    return
                arm, temp, path, k = queue.pop(0)
                summary["dispatch"].append([arm, k])  # the order requests were sent in (the plan's, per client free)
                await one(runners[arm], arm, temp, path, k)

        async def monitor():
            while True:
                await asyncio.sleep(a.tick)
                if time.time() >= a.stop_at:
                    raise _Stop("timebox")
                if not alive():
                    summary["engine_death"] = True
                    log("X1TK_ENGINE_DEATH: the server process exited (rc %s)" % srv.poll())
                    raise _Stop("engine_death")

        workers = [asyncio.ensure_future(worker()) for _ in range(a.clients)]
        allw, mon = asyncio.ensure_future(asyncio.gather(*workers)), asyncio.ensure_future(monitor())
        reason = "terminated"
        try:  # ends when every worker is done, a worker raises (engine death) or the monitor stops the run
            done, _ = await asyncio.wait([allw, mon], return_when=asyncio.FIRST_COMPLETED)
            e = (mon if mon in done else allw).exception()
            reason = "done" if e is None else e.args[0] if isinstance(e, _Stop) else "error " + repr(e)[:200]
        finally:  # also on SIGTERM: what is in flight is recorded as cut, then the summary fields
            for t in workers + [allw, mon]:
                t.cancel()
            await asyncio.gather(*workers, allw, mon, return_exceptions=True)
            paths = dict((x[0], x[2]) for x in a.arms)
            for (arm, k), (rec, st) in sorted(inflight.items()):
                write(paths[arm], dict(rec, cut=True, reason=reason, partial_chars=len(st.get("text", "")),
                                       seconds=round(time.time() - rec["t_start"], 1)))
                stats[arm]["cut"] += 1
            for arm, temp, path, k in queue:
                stats[arm]["skip"] += 1
            summary["not_admitted"] = [(arm, k) for arm, _, _, k in queue]
            if reason == "done" and (queue or any(x["cut"] for x in stats.values())):
                reason = "admission"
            summary["stop_reason"], summary["stats"] = reason, stats
            log("X1TK_STOP reason=%s %s" % (reason, json.dumps(stats, sort_keys=True)))


class _Stop(Exception):
    pass


def _term(signum, frame):
    raise SystemExit(143)


def main():
    global LOGF
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stop-at", type=float, required=True, help="epoch: cancel every in-flight request, write, exit")
    ap.add_argument("--admit-until", type=float, required=True, help="epoch: no new key after it")
    ap.add_argument("--clients", type=int, default=18)
    ap.add_argument("--order", choices=["interleave", "t-first"], default="interleave")
    ap.add_argument("--max-outputs", type=int, default=48)
    ap.add_argument("--think-cap", type=int, default=61440)
    ap.add_argument("--answer-cap", type=int, default=4096)
    ap.add_argument("--model-dir", default=None, help="default: qwen_phase.find_model(its --model-glob default)")
    ap.add_argument("--server-wait", type=float, default=40 * 60, help="s for the server to come up")
    ap.add_argument("--tick", type=float, default=5.0)
    ap.add_argument("--fake-vllm", default="", help="CPU tests only: run this script in place of the vllm binary")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _term)  # the kernel's backstop timeout: still write the summary and stop the server
    os.makedirs(a.out, exist_ok=True)
    LOGF = open(os.path.join(a.out, "x1tk_runner.log"), "a")
    summary = {"t0": T0, "engine_death": False, "body_mismatch": 0, "body_count": {"T": 0, "C": 0}, "bodies": {},
               "stop_reason": None, "dispatch": []}
    srv, qp = None, None
    try:
        qpath = os.path.join(a.kit, "qwen_phase.py")
        summary["qwen_phase_sha256"] = sha256(qpath)
        log("X1TK_QP sha256 %s" % summary["qwen_phase_sha256"])
        qp = load_qp(qpath)
        mods = {"C": qp}
        a.arms = [x for x in ARMS]
        for arm, temp, _ in a.arms:
            if temp != 0.6:
                mods[arm] = load_qp(qpath, temp)
                if mods[arm] is None:
                    log("X1TK_TEMP_PATCH_FAIL: %r is not in qwen_phase.py exactly once" % TEMP_SITE)
                    summary["stop_reason"] = "temp_patch_fail"
                    return 3
                log("X1TK_TEMP_PATCH arm %s: 1 site, %s -> %r" % (arm, TEMP_SITE, temp))
        qargs = v7_args(qp)
        model = a.model_dir or qp.find_model(qargs.model_glob)
        if model is None:
            log("X1TK_NO_MODEL: nothing matches %s" % qargs.model_glob)
            summary["stop_reason"] = "no_model"
            return 3
        qargs.model_dir, qargs.server_log = model, os.path.join(a.out, "vllm_server.log")
        qargs.url = "http://localhost:%d" % qargs.port
        a.max_model_len, a.qargs = qargs.max_model_len, qargs
        summary.update(model_dir=model, v7_args={k: v for k, v in sorted(vars(qargs).items()) if k != "uptime0"})
        log("X1TK_MODEL %s" % model)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model)
        tasks = json.load(open(os.path.join(a.kit, "arc-agi_evaluation2_challenges.json")))
        sols = json.load(open(os.path.join(a.kit, "arc-agi_evaluation2_solutions.json")))
        real_popen, got = subprocess.Popen, {}

        def rec_popen(cmd, *pa, **kw):  # records the argv and env start_server really passes
            if isinstance(cmd, list) and len(cmd) > 1 and cmd[1] == "serve":
                got.update(cmd=list(cmd), env={k: (kw.get("env") or {}).get(k) for k in ENV_KEYS})
                if a.fake_vllm:  # CPU tests: the same argv and env, a fake server script in place of the vllm binary
                    if os.name == "nt":
                        kw.pop("start_new_session", None)
                    cmd = [sys.executable, a.fake_vllm] + list(cmd[1:])
            return real_popen(cmd, *pa, **kw)
        subprocess.Popen = rec_popen
        try:
            t_srv = time.time()
            srv = qp.start_server(qargs)
        finally:
            subprocess.Popen = real_popen
        summary["server_cmd"], summary["server_env"] = got.get("cmd"), got.get("env")
        log("X1TK_SERVER_CMD %s" % json.dumps(got.get("cmd")))
        log("X1TK_SERVER_ENV %s" % json.dumps(got.get("env"), sort_keys=True))
        up = False
        while time.time() - t_srv < a.server_wait and time.time() < a.admit_until and srv.poll() is None:
            try:
                urllib.request.urlopen(qargs.url + "/health", timeout=5)
                up = True
                break
            except Exception:
                time.sleep(5)
        summary["server_up_s"] = round(time.time() - t_srv, 1) if up else None
        if not up:
            log("X1TK_SERVER_FAILED after %.0f s (rc %s)" % (time.time() - t_srv, srv.poll()))
            summary["stop_reason"] = "server_failed"
            return 2
        log("X1TK_SERVER_UP in %.0f s" % (time.time() - t_srv))
        asyncio.run(run(a, qp, mods, tok, tasks, sols, srv, summary))
        if srv.poll() is not None and not summary["engine_death"]:  # exited between the last tick and the end
            summary["engine_death"] = True
            log("X1TK_ENGINE_DEATH: the server process had exited by the end of the run (rc %s)" % srv.poll())
        return 0
    except Exception as e:
        summary["stop_reason"] = summary.get("stop_reason") or "runner_error " + repr(e)[:300]
        log("X1TK_RUNNER_ERROR %r" % (e,))
        import traceback
        traceback.print_exc()
        return 1
    finally:
        sl = os.path.join(a.out, "vllm_server.log")
        summary["server_log_bytes_at_stop"] = os.path.getsize(sl) if os.path.exists(sl) else None
        summary["server_rc_at_stop"] = None if srv is None else srv.poll()
        summary["t_end"] = time.time()
        with open(os.path.join(a.out, "x1tk_summary.json"), "w") as f:
            json.dump(summary, f, indent=1, default=str)
        if srv is not None:
            log("X1TK_SERVER_STOP")
            try:
                qp.stop_server(srv)
            except Exception:
                pass
            if srv.poll() is None:  # stop_server signals the process group (POSIX); this covers the rest
                srv.kill()
                try:
                    srv.wait(30)
                except Exception:
                    pass
        log("X1TK_RUN_DONE")


if __name__ == "__main__":
    sys.exit(main())
