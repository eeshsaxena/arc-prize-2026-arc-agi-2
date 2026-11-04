#!/usr/bin/env python3
"""Rehearsal runner for the kit's qwen_phase.py (v7.3 real-engine rehearsal on one rented GPU). qwen_phase.py is loaded
from its file UNCHANGED (its sha256 goes to the events file) and its main() runs exactly as `python qwen_phase.py
<args>` would (the same try/except as its __main__), with:

  * TP1, the only server change: start_server's Popen gets qwen_phase's own vLLM argv with --tensor-parallel-size 4
    replaced by 1 (one RTX PRO 6000 instead of 4 L4s). Every other flag and env var is start_server's, i.e. the
    notebook's (both argvs and the VLLM_* env vars are recorded per start). The Popen swap goes through a proxy of the
    subprocess module set as qwen_phase's global `subprocess`; nothing else is redirected outside --dry.
  * --anchor-min Q: when the server is up (main_async entry) the deadline is re-anchored to end = now + Q min, and
    sweep_at / admit_until are recomputed from qwen_phase's own margins (--sweep-margin, --admit-margin), so "Q min
    after server start" holds however long the (cold-compile) start took. --end-time on the qwen_phase argv only
    bounds the start-up wait. 0 = no re-anchor.
  * --start-timeout S: no server up within S s -> log STARTUP_TIMEOUT and exit 97 (run_v73.sh then kills the server).
  * observation hooks, behaviour-neutral, appended as JSON lines to <rehearsal-dir>/rehearsal_events.jsonl:
      start / end, server_start (pid, argvs, holder state stock|patched, VLLM_* env), anchor (deadlines, the latest
      restart time admit_until - RESTART_S), routed (route()'s full queue), solve start|end|cancelled and recommit
      start|end|cancelled per key, tb_check (one per forced TB record, exact or not), tb_p0 (a budgeted stream has
      passed its budget position p0: the forced phrase starts), tb_stream (per budgeted stage-1 request: request,
      first id, p0, phrase-end and end times, ids and id-carrying chunks: the per-chunk token_ids check).
    The ids hook is a list subclass placed as st["ids"] before Runner.stream_tb runs; stream() extends it exactly as
    it extends the plain list (slices, equality and decode see a list), it only notes times.
  * --dry (CPU dry run on the laptop, never on the box): the vLLM server is v8_tests/mock_vllm_tb.py (--dry-mock),
    nvidia-smi answers 0 MiB, the venv holder is a fake site-packages (--dry-sp, created from --dry-holder = vLLM
    v0.27.1's file), stop_server terminates the mock, the watchdog runs on 1 s ticks and RESTART_S = --dry-restart-s.

  python -I rehearse_qp.py --rehearsal-dir D [--anchor-min Q] [--start-timeout S] [--dry ...] -- <qwen_phase args>
  python -I rehearse_qp.py --holder [--dry --dry-sp SP --dry-holder F]   restore + print the venv holder (exit 0 = stock)
  python -I rehearse_qp.py --kill-recorded D                              (--dry clean-up) kill the recorded servers
"""
import argparse, asyncio, hashlib, importlib.util, json, os, shutil, signal, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
EV = None
_LOCK = threading.Lock()
ANCHORED = threading.Event()
PROCS = []


def ev(kind, **kw):
    """one JSON line in the events file; never raises"""
    if not EV:
        return
    try:
        line = json.dumps(dict(ev=kind, t=round(time.time(), 3), **kw))
        with _LOCK, open(EV, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_qp(path):
    spec = importlib.util.spec_from_file_location("qwen_phase", path)
    m = importlib.util.module_from_spec(spec)
    sys.modules["qwen_phase"] = m
    spec.loader.exec_module(m)
    return m


def holder_state(qp, sp):
    try:
        h = qp._sha256(qp._tb_holder(sp))
        return "stock" if h == qp.TB_UPSTREAM_SHA else "patched" if h == qp.TB_PATCHED_SHA else "other:" + h[:16]
    except Exception as e:
        return "unreadable:" + type(e).__name__


def ensure_dry_sp(sp, holder):
    """the dry run's fake venv: site-packages/vllm/v1/sample/thinking_budget_state.py = vLLM v0.27.1's file. Created
    once and then kept, like a real venv, so the holder state carries over between runs."""
    dst = os.path.join(sp, "vllm", "v1", "sample", "thinking_budget_state.py")
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(holder, dst)
    return sp


def tp1(cmd):
    """qwen_phase's vLLM argv -> (the same argv with --tensor-parallel-size 1, the original value)"""
    c = [str(x) for x in cmd]
    i = c.index("--tensor-parallel-size")
    old = c[i + 1]
    c[i + 1] = "1"
    return c, old


def dry_args_line(cmd):
    """A faithful vLLM 'non-default args:' line for the dry run (the mock writes no such line), so the readout's TB7 /
    G6 are exercised off-box too. Reads the values from the TP1 argv; includes ReasoningConfig(...) when
    --reasoning-config is set, exactly as a real vLLM 0.27.1 server logs it."""
    def val(flag, default=None):
        return cmd[cmd.index(flag) + 1] if flag in cmd else default
    d = ["'model': '%s'" % val("serve", cmd[1] if len(cmd) > 1 else "/x"),
         "'max_model_len': %s" % val("--max-model-len", "81920"),
         "'attention_backend': '%s'" % val("--attention-backend", "TRITON_ATTN"),
         "'reasoning_parser': '%s'" % val("--reasoning-parser", "qwen3"),
         "'tensor_parallel_size': %s" % val("--tensor-parallel-size", "1"),
         "'kv_cache_dtype': '%s'" % val("--kv-cache-dtype", "fp8"),
         "'language_model_only': True",
         "'max_num_seqs': %s" % val("--max-num-seqs", "24")]
    if "--reasoning-config" in cmd:
        rc = json.loads(val("--reasoning-config"))
        d.append("'reasoning_config': ReasoningConfig(reasoning_parser='', reasoning_start_str=%r, reasoning_end_str=%r)"
                 % (rc.get("reasoning_start_str", ""), rc.get("reasoning_end_str", "")))
    return "(APIServer pid=1) INFO 00-00 00:00:00 [api_utils.py:273] non-default args: {" + ", ".join(d) + "}\n"


class SubShim:
    """qwen_phase's `subprocess` global: the real module, except Popen of `vllm serve` (TP1 argv, or the mock under --dry)
    and, under --dry only, `nvidia-smi` (0 MiB)"""

    def __init__(self, qp, a, sp_fn):
        self._qp, self._a, self._sp_fn, self._n = qp, a, sp_fn, 0

    def __getattr__(self, name):
        return getattr(subprocess, name)

    def Popen(self, cmd, *pa, **k):
        if not (isinstance(cmd, (list, tuple)) and len(cmd) > 2 and cmd[1] == "serve"):
            return subprocess.Popen(cmd, *pa, **k)
        i, self._n = self._n, self._n + 1
        try:
            new, old = tp1(cmd)
        except ValueError:
            new, old = [str(x) for x in cmd], None
        env = k.get("env") or {}
        try:
            holder = holder_state(self._qp, self._sp_fn())
        except Exception as e:
            holder = "unknown:" + type(e).__name__
        info = dict(i=i, cmd_orig=[str(x) for x in cmd[1:]], cmd=new[1:], tp_orig=old, holder=holder,
                    vllm_env={x: env[x] for x in sorted(env) if x.startswith("VLLM_")})
        if self._a.dry:
            port = new[new.index("--port") + 1]
            knobs = self._a.dry_mock_knobs[i] if i < len(self._a.dry_mock_knobs) else {}
            mc = [sys.executable, self._a.dry_mock, "--port", port, "--log",
                  os.path.join(self._a.rehearsal_dir, f"mock{i}.jsonl")]
            for kk, v in knobs.items():
                mc += [f"--{kk.replace('_', '-')}", str(v)]
            p = subprocess.Popen(mc, stdout=k.get("stdout"), stderr=k.get("stderr"),
                                 env=dict(os.environ, PYTHONIOENCODING="utf-8"))
            if self._a.server_log:  # the mock writes no vLLM args line; add a faithful one so TB7 / G6 are exercised
                try:
                    with open(self._a.server_log, "a", encoding="utf-8") as f:
                        f.write(dry_args_line(new))
                except Exception:
                    pass
        else:
            p = subprocess.Popen(new, *pa, **k)
        PROCS.append(p)
        ev("server_start", pid=p.pid, **info)
        return p

    def run(self, cmd, *pa, **k):
        if self._a.dry and isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "nvidia-smi":
            return subprocess.CompletedProcess(cmd, 0, stdout="0\n", stderr="")
        return subprocess.run(cmd, *pa, **k)


class TimedIds(list):
    """st["ids"] of a budgeted stage-1 request: a plain list for every reader; extend() (stream()'s only write) also
    notes the first id, the budget position p0 (the forced phrase's first id) and the phrase end. Never raises."""

    def __init__(self, key, p0_fn, n_tb):
        super().__init__()
        self.key, self.p0_fn, self.n_tb = key, p0_fn, n_tb
        self.t_first = self.t_p0 = self.t_phrase = None
        self.chunks = 0

    def extend(self, it):
        it = list(it)
        list.extend(self, it)
        if not it:
            return
        try:
            now = time.time()
            self.chunks += 1
            if self.t_first is None:
                self.t_first = now
            p0 = self.p0_fn()
            if p0 is not None:
                if self.t_p0 is None and len(self) > p0:
                    self.t_p0 = now
                    ev("tb_p0", key=self.key, n=len(self), p0=p0)
                if self.t_phrase is None and len(self) >= p0 + self.n_tb:
                    self.t_phrase = now
        except Exception:
            pass


def install_hooks(qp, a):
    sp_dry = ensure_dry_sp(a.dry_sp, a.dry_holder) if a.dry else None
    sp_fn = (lambda: sp_dry) if a.dry else qp.vllm_site_packages
    qp.subprocess = SubShim(qp, a, sp_fn)
    if a.dry:
        qp.vllm_site_packages = lambda: sp_dry

        def dry_stop(proc):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(10)
                except Exception:
                    pass
        qp.stop_server = dry_stop
        qp.kill_group = lambda proc: None
        qp.WD_TICK, qp.WD_HEALTH_S, qp.RESTART_POLL, qp.RESTART_S = 1, 2, 0.5, a.dry_restart_s

    _route = qp.route

    def route(*pa, **k):
        r = _route(*pa, **k)
        ev("routed", keys=[x[0] for x in r], votes=[x[1] for x in r], ntok=[x[2] for x in r])
        return r
    qp.route = route

    _main_async = qp.main_async

    async def main_async(args, *pa, **k):
        if a.anchor_min > 0:
            end = time.time() + a.anchor_min * 60
            args.end_time, args.sweep_at = end, end - args.sweep_margin
            args.admit_until = args.sweep_at - args.admit_margin
            qp.log(f"[rehearsal] deadline re-anchored at server up: end +{a.anchor_min:g} min, sweep "
                   f"+{(args.sweep_at - time.time()) / 60:.1f} min, admission until +{(args.admit_until - time.time()) / 60:.1f}"
                   f" min, restart allowed until +{(args.admit_until - qp.RESTART_S - time.time()) / 60:.1f} min")
        ANCHORED.set()
        ev("anchor", end_time=args.end_time, sweep_at=args.sweep_at, admit_until=args.admit_until,
           restart_deadline=args.admit_until - qp.RESTART_S, q_min=a.anchor_min, restart_s=qp.RESTART_S,
           wd_tick=qp.WD_TICK, inline_commit=bool(getattr(args, "inline_commit", False)))
        try:
            return await _main_async(args, *pa, **k)
        finally:
            ev("main_async_end")
    qp.main_async = main_async

    R = qp.Runner
    _solve, _recommit, _tb_check, _stream_tb = R.solve, R.recommit, R.tb_check, R.stream_tb

    async def solve(self, key, n_prompt):
        ev("solve", phase="start", key=key)
        ph = "end"
        try:
            return await _solve(self, key, n_prompt)
        except asyncio.CancelledError:
            ph = "cancelled"
            raise
        finally:
            ev("solve", phase=ph, key=key)

    async def recommit(self, key, via="restart"):
        ev("recommit", phase="start", key=key, via=via)
        ph = "end"
        try:
            return await _recommit(self, key, via)
        except asyncio.CancelledError:
            ph = "cancelled"
            raise
        finally:
            ev("recommit", phase=ph, key=key, via=via)

    def tb_check(self, exact):
        r = _tb_check(self, exact)
        ev("tb_check", exact=bool(exact), forced=self.tb["forced"], on=self.tb["on"])
        return r

    async def stream_tb(self, prompt, cap, st, watch, rec):
        key, t_req, err = rec.get("key"), time.time(), None
        ids = TimedIds(key, lambda: st.get("p0"), len(self.tb_ids))
        st["ids"] = ids
        try:
            return await _stream_tb(self, prompt, cap, st, watch, rec)
        except BaseException as e:
            err = repr(e)[:160]
            raise
        finally:
            ev("tb_stream", key=key, cap=cap, p0=st.get("p0"), t_req=round(t_req, 3), t_first=ids.t_first,
               t_p0=ids.t_p0, t_phrase=ids.t_phrase, t_end=round(time.time(), 3), n_ids=len(ids), id_chunks=ids.chunks,
               tokens=st.get("tokens"), http_redo=bool(rec.get("tb_http")), error=err)

    R.solve, R.recommit, R.tb_check, R.stream_tb = solve, recommit, tb_check, stream_tb


def startup_guard(qp, limit):
    t0 = time.time()
    while time.time() - t0 < limit:
        if ANCHORED.wait(2):
            return
    qp.log(f"[rehearsal] STARTUP_TIMEOUT: no server up within {limit:.0f} s; exiting (run_v73.sh kills the server)")
    ev("startup_timeout", limit=limit)
    os._exit(97)


def kill_recorded(d):
    """--dry clean-up: terminate every server this run recorded (on the box run_v73.sh uses pkill instead)"""
    n = 0
    p = os.path.join(d, "rehearsal_events.jsonl")
    for l in (open(p, encoding="utf-8") if os.path.exists(p) else []):
        try:
            e = json.loads(l)
        except Exception:
            continue
        if e.get("ev") == "server_start":
            try:
                os.kill(int(e["pid"]), getattr(signal, "SIGKILL", signal.SIGTERM))
                n += 1
            except Exception:
                pass
    print(f"kill-recorded: {n} signalled")


def main():
    argv = sys.argv[1:]
    qargs = argv[argv.index("--") + 1:] if "--" in argv else []
    own = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser()
    ap.add_argument("--qp", default=os.path.join(HERE, "qwen_phase.py"))
    ap.add_argument("--rehearsal-dir", default=None)
    ap.add_argument("--anchor-min", type=float, default=0.0)
    ap.add_argument("--start-timeout", type=float, default=0.0)
    ap.add_argument("--holder", action="store_true")
    ap.add_argument("--kill-recorded", default=None)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--dry-mock", default=None)
    ap.add_argument("--dry-mock-knobs", default="[]", help="JSON list: mock_vllm_tb.py knobs per server start")
    ap.add_argument("--dry-sp", default=None)
    ap.add_argument("--dry-holder", default=None)
    ap.add_argument("--dry-restart-s", type=float, default=5.0)
    a = ap.parse_args(own)
    a.dry_mock_knobs = json.loads(a.dry_mock_knobs)
    a.server_log = qargs[qargs.index("--server-log") + 1] if "--server-log" in qargs else None
    if a.kill_recorded:
        kill_recorded(a.kill_recorded)
        return 0
    qp = load_qp(a.qp)
    if a.holder:
        sp = ensure_dry_sp(a.dry_sp, a.dry_holder) if a.dry else qp.vllm_site_packages()
        before = holder_state(qp, sp)
        qp.restore_tb_patch(sp)
        after = holder_state(qp, sp)
        print(f"HOLDER before {before} after {after} ({qp._tb_holder(sp)})", flush=True)
        return 0 if after == "stock" else 1
    global EV
    os.makedirs(a.rehearsal_dir, exist_ok=True)
    EV = os.path.join(a.rehearsal_dir, "rehearsal_events.jsonl")
    ev("start", qwen_phase=os.path.abspath(a.qp), qwen_phase_sha256=sha256(a.qp), argv=qargs, anchor_min=a.anchor_min,
       start_timeout=a.start_timeout, dry=a.dry, python=sys.version.split()[0], pid=os.getpid())
    install_hooks(qp, a)
    if a.start_timeout > 0:
        threading.Thread(target=startup_guard, args=(qp, a.start_timeout), daemon=True).start()
    sys.argv = ["qwen_phase.py"] + qargs
    try:
        qp.main()
    except Exception as e:  # as qwen_phase's own __main__: the Qwen phase never raises
        qp.log("FAILED, keeping submission.json as is:", repr(e))
    finally:
        ev("end")
        if a.dry:
            for p in PROCS:
                if p.poll() is None:
                    p.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
