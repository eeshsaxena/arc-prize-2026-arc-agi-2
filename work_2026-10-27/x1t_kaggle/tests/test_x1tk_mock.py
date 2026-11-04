"""X1-T-K CPU mock (X1TK_PREREG.md): the BUILT kernel (push/x1tk.py) end to end on the laptop against a fake vLLM.

The kernel runs exactly as on Kaggle except for its X1TK_TEST_* hooks (paths, no venv install, the test's python, the
27B tokenizer from work_2026-10-23/qwen38_tokenizer, small caps and a short time box). Its runner starts the "server"
through the shipped qwen_phase.start_server with v7's own defaults; only argv[0] is swapped for tests/fake_vllm.py,
which prints what vLLM 0.27.1 prints for that argv and serves v8_common.FakeServer on 127.0.0.1:8000.
  M1 full A/B: 48 keys x 2 arms, 6 in flight. Every request carries its arm's temperature (stage 1 AND the forced
     commit), top_p 0.95, top_k 20 and no other sampling key; the order is interleaved; outputs are written; the
     readout's verdict is GO (the fake solves 12 more keys at T 1.0); the server process is gone afterwards.
  M2 time box: every answer is delayed, the runner stop comes first: in-flight requests are cut and recorded, nothing
     new is admitted, the summary and the verdict (INVALID: < 44 scored) are written, the kernel ends on time.
  M3 engine death: the fake engine dies mid-run: X1TK_ENGINE_DEATH, INVALID, outputs written, the kernel ends at once.
  U1 qwen_phase's argparse defaults are v7's server values; the T 1.0 module differs from the shipped file in exactly
     the one temperature line. U2 the readout selftest passes. U3 nothing shipped changed (qwen_phase.py sha, the four
     Saturday notebooks).
  python tests/test_x1tk_mock.py      (CPU only; needs port 8000 free; ~3-5 min)
"""
import difflib, hashlib, json, os, shutil, socket, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
XK = os.path.dirname(HERE)
W27 = os.path.dirname(XK)
ROOT = os.path.dirname(W27)
QP = os.path.join(ROOT, "work_2026-10-07", "hybrid", "qwen_phase.py")
QP_SHA = "2c8e552c3c8febd6511feeab56196a437d0b2fdc308e407ef8a59c3e7ac1ead5"
TOKDIR = os.path.join(ROOT, "work_2026-10-23", "qwen38_tokenizer")
KX = os.path.join(W27, "gold_rental", "kit_x1t")
FAKE = os.path.join(HERE, "fake_vllm.py")
NOTEBOOKS = {"v73_build": "1b27e0a2", "v74_build": "50db52a2", "v73notb_build": "b84bb254", "v74notb_build": "45768f38"}
FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ((": " + str(detail)[:500]) if detail != "" else ""), flush=True)
    if not ok:
        FAILS.append(name)
    return ok


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def port_free(p=8000):
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", p))
            return True
        except OSError:
            return False


def jl(path):
    out = []
    if os.path.exists(path):
        for line in open(path, encoding="utf-8", errors="ignore"):
            if line.strip():
                out.append(json.loads(line))
    return out


def run_kernel(tag, stop_s, admit_s, end_s, extra_env=None, clients=6, timeout=900, grace_s=40):
    d = tempfile.mkdtemp(prefix="x1tk_mock_%s_" % tag)
    reqlog = os.path.join(d, "fake_requests.jsonl")
    env = dict(os.environ, X1TK_TEST="1", X1TK_TEST_ROOT=os.path.join(d, "working"), X1TK_TEST_PY=sys.executable,
               X1TK_TEST_MODEL_DIR=TOKDIR, X1TK_TEST_FAKE_VLLM=FAKE, X1TK_TEST_THINK_CAP="4096",
               X1TK_TEST_ANSWER_CAP="4096", X1TK_TEST_CLIENTS=str(clients), X1TK_TEST_TICK="0.5",
               X1TK_TEST_SERVER_WAIT="120", X1TK_TEST_STOP_S=str(stop_s), X1TK_TEST_ADMIT_S=str(admit_s),
               X1TK_TEST_END_S=str(end_s), X1TK_TEST_GRACE_S=str(grace_s), X1TK_TEST_EXPECT_MODEL="qwen38_tokenizer",
               X1TK_TEST_EXPECT_CAPS="4096,4096,81920", X1TK_FAKE_REQLOG=reqlog, X1TK_FAKE_KIT=KX,
               PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    env.update(extra_env or {})
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.join(XK, "push", "x1tk.py")], env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout)
    o = os.path.join(d, "working", "x1tk")
    res = {"d": d, "rc": r.returncode, "out": r.stdout + r.stderr, "t": time.time() - t0, "o": o,
           "T": jl(os.path.join(o, "x1tk_T100.jsonl")), "C": jl(os.path.join(o, "x1tk_T060.jsonl")),
           "req": jl(reqlog)}
    try:
        res["sm"] = json.load(open(os.path.join(o, "x1tk_summary.json")))
    except Exception:
        res["sm"] = {}
    try:
        res["v"] = json.load(open(os.path.join(o, "x1tk_verdict.json")))
    except Exception:
        res["v"] = {}
    vt = os.path.join(o, "x1tk_verdict.txt")
    res["vline"] = ([l for l in open(vt, encoding="utf-8").read().splitlines() if l.startswith("X1TK VERDICT")] or [""])[-1] \
        if os.path.exists(vt) else ""
    with open(os.path.join(d, "kernel_stdout.txt"), "w", encoding="utf-8") as f:
        f.write(res["out"])
    print("  [%s] kernel rc %s in %.1f s; %s; outputs in %s" % (tag, r.returncode, res["t"], res["vline"][:160], d), flush=True)
    return res


def outputs_written(res, tag):
    need = ["x1tk_summary.json", "x1tk_runner.log", "vllm_server.log", "x1tk_verdict.txt", "x1tk_verdict.json"]
    miss = [f for f in need if not os.path.exists(os.path.join(res["o"], f))]
    check("%s: outputs written (%s) and the kernel printed X1TK_DONE" % (tag, ", ".join(need)),
          not miss and "X1TK_DONE" in res["out"] and res["rc"] == 0, miss or res["out"][-800:])


def server_gone(tag):
    time.sleep(1.0)
    check("%s: the server is gone after the kernel (port 8000 free)" % tag, port_free())


def u_tests():
    sys.path.insert(0, XK)
    sys.dont_write_bytecode = True
    import x1tk_runner as R
    qp = R.load_qp(QP)
    a = R.v7_args(qp)
    want = {"nspec": 2, "gpu_mem": 0.94, "concurrency": 24, "max_model_len": 81920, "max_num_batched_tokens": 0,
            "prefix_cache": False, "inline_commit": False, "fp8_configs": "", "server_env": "{}", "port": 8000,
            "effort": "xhigh", "model_glob": "/kaggle/input/**/layers-0.safetensors"}
    got = {k: getattr(a, k, None) for k in want}
    check("U1 qwen_phase's own argparse defaults are version 7's server values", got == want, got)
    src = open(QP, encoding="utf-8").read().splitlines()
    t = R.load_qp(QP, 1.0)
    tsrc = open(QP, encoding="utf-8").read().replace(R.TEMP_SITE, '"temperature": 1.0,').splitlines()
    diff = [l for l in difflib.unified_diff(src, tsrc, lineterm="", n=0) if l[:1] in "+-" and not l.startswith(("+++", "---"))]
    check("U1 the T 1.0 module = the shipped file with ONE line changed (the stream() body's temperature)",
          len(diff) == 2 and '"temperature": 0.6,' in diff[0] and '"temperature": 1.0,' in diff[1]
          and 1.0 in t.Runner.stream.__code__.co_consts and 0.6 not in t.Runner.stream.__code__.co_consts
          and 0.6 in qp.Runner.stream.__code__.co_consts, diff)
    check("U1 a module without the site exactly once is refused (the run would not start)",
          R.load_qp(os.path.join(KX, "g2c_x1t.py"), 1.0) is None)


def main():
    if not check("port 8000 is free (the fake vLLM serves on v7's port)", port_free()):
        return 1
    r = subprocess.run([sys.executable, os.path.join(XK, "build_kernel.py"), "--check"], capture_output=True, text=True)
    check("push/ is a fresh build (build_kernel.py --check)", r.returncode == 0 and "CHECK OK" in r.stdout, r.stdout + r.stderr)
    u_tests()

    print("M1 full A/B (48 keys x 2 arms, 6 in flight)", flush=True)
    m = run_kernel("full", stop_s=600, admit_s=540, end_s=660)
    outputs_written(m, "M1")
    st1 = [q for q in m["req"] if "body" in q and q.get("kind") == "direct" and q.get("stage") == "think"]
    st2 = [q for q in m["req"] if "body" in q and q.get("kind") == "direct" and q.get("stage") == "commit"]
    keys = json.load(open(os.path.join(KX, "g2c_targets.json")))
    by = {}
    for q in st1:
        by.setdefault(q["id"], []).append(q["body"]["temperature"])
    check("M1 every key got exactly one stage-1 request at T 1.0 and one at T 0.6 (96 in all)",
          len(st1) == 96 and all(sorted(by.get(k, [])) == [0.6, 1.0] for k in keys), (len(st1), len(by)))
    allb = [q["body"] for q in st1 + st2]
    check("M1 every request: top_p 0.95, top_k 20, v7's body keys only, streamed with usage",
          all(set(b) == {"model", "prompt", "max_tokens", "temperature", "top_p", "top_k", "skip_special_tokens", "stream",
                         "stream_options"} and b["top_p"] == 0.95 and b["top_k"] == 20 and b["stream"] is True
              and b["stream_options"] == {"include_usage": True} and b["skip_special_tokens"] is False for b in allb), len(allb))
    pairs = []
    for q in st2:  # a commit's prompt starts with its own stage-1 prompt: the commit must carry that request's temperature
        own = [p for p in st1 if q["body"]["prompt"].startswith(p["body"]["prompt"])
               and p["body"]["temperature"] == q["body"]["temperature"]]
        pairs.append(bool(own))
    nf = sum(1 for i, k in enumerate(keys) if i % 4 in (1, 3))
    check("M1 every forced commit (%d per arm) carries its key's arm temperature" % nf,
          len(st2) == 2 * nf and all(pairs) and sorted(q["body"]["temperature"] for q in st2) == [0.6] * nf + [1.0] * nf,
          (len(st2), sum(pairs)))
    disp = [tuple(x) for x in m["sm"].get("dispatch") or []]
    want = []
    for i, k in enumerate(keys):
        want += [("T", k), ("C", k)] if i % 2 == 0 else [("C", k), ("T", k)]
    check("M1 interleaved: requests were sent per key in both arms, which arm first alternating (T k0, C k0, C k1, ...)",
          disp == want, disp[:6])
    ev = []
    for q in m["req"]:
        if "body" in q and "i" in q:
            ev.append((q["t"], 1, q["i"]))
        elif "done" in q:
            ev.append((q["t"], -1, q["done"]))
    cur = mx = 0
    for _, dlt, _ in sorted(ev):
        cur += dlt
        mx = max(mx, cur)
    check("M1 at most 6 requests in flight (the --clients cap), more than 1 at once", 1 < mx <= 6, mx)
    sm, T, C = m["sm"], m["T"], m["C"]
    check("M1 48 scored records per arm with their arm's sampling fields",
          len(T) == 48 and len(C) == 48 and all(r.get("temperature") == 1.0 and r.get("arm") == "T" and "error" not in r for r in T)
          and all(r.get("temperature") == 0.6 and r.get("arm") == "C" and "error" not in r for r in C), (len(T), len(C)))
    hT, hC = sum(r["correct"] for r in T), sum(r["correct"] for r in C)
    check("M1 the fake's script comes through: T 30 correct, control 18", (hT, hC) == (30, 18), (hT, hC))
    tail = ["--served-model-name", "qwen38", "--tensor-parallel-size", "4", "--kv-cache-dtype", "fp8", "--attention-backend",
            "TRITON_ATTN", "--max-model-len", "81920", "--max-num-seqs", "24", "--gpu-memory-utilization", "0.94",
            "--reasoning-parser", "qwen3", "--port", "8000", "--language-model-only", "--speculative-config",
            json.dumps({"method": "mtp", "num_speculative_tokens": 2, "attention_backend": "TRITON_ATTN"})]
    cmd = sm.get("server_cmd") or []
    check("M1 the server argv is version 7's plain server (start_server, v7 defaults; no --reasoning-config)",
          cmd[1:2] == ["serve"] and cmd[2] == TOKDIR and cmd[3:] == tail, cmd[1:])
    check("M1 the server env is v7's (TRITON_ATTN, no FlashInfer sampler, no V2-runner switch)",
          (sm.get("server_env") or {}).get("VLLM_ATTENTION_BACKEND") == "TRITON_ATTN"
          and sm["server_env"].get("VLLM_USE_FLASHINFER_SAMPLER") == "0" and sm["server_env"].get("VLLM_USE_V2_MODEL_RUNNER") is None,
          sm.get("server_env"))
    check("M1 summary: stop done, no engine death, body_mismatch 0, every body counted",
          sm.get("stop_reason") == "done" and sm.get("engine_death") is False and sm.get("body_mismatch") == 0
          and sm.get("body_count") == {"T": 48 + nf, "C": 48 + nf}, {k: sm.get(k) for k in ("stop_reason", "engine_death",
                                                                                          "body_mismatch", "body_count")})
    check("M1 prompt check: all 48 prompt token counts equal the baseline's (27B tokenizer)",
          (sm.get("prompt_check") or {}).get("ok") is True, sm.get("prompt_check"))
    check("M1 verdict GO from the kernel's own readout (no INVALID reason)", m["v"].get("verdict") == "GO" and not m["v"].get("invalid"),
          (m["vline"], m["v"].get("invalid")))
    server_gone("M1")

    print("M2 time box (every stage-1 answer delayed 6 s, 4 in flight, admission and stop at 75 s)", flush=True)
    m = run_kernel("timebox", stop_s=75, admit_s=75, end_s=200, clients=4, extra_env={"X1TK_FAKE_DELAY": "6"})
    outputs_written(m, "M2")
    sm = m["sm"]
    cut = [r for r in m["T"] + m["C"] if r.get("cut")]
    check("M2 the runner stopped on the time box and recorded its in-flight requests as cut",
          sm.get("stop_reason") == "timebox" and 1 <= len(cut) <= 4 and all(r.get("reason") == "timebox" for r in cut),
          (sm.get("stop_reason"), len(cut)))
    check("M2 keys not admitted are listed, none of them has a record", len(sm.get("not_admitted") or []) > 40
          and not {(r["arm"], r["key"]) for r in m["T"] + m["C"]} & {tuple(x) for x in sm.get("not_admitted") or []},
          len(sm.get("not_admitted") or []))
    check("M2 verdict INVALID (< 44 scored per arm)", m["v"].get("verdict") == "INVALID"
          and any("scored keys" in x for x in m["v"].get("invalid", [])), m["vline"])
    check("M2 the kernel ended right after the stop (< 75 + 30 s, before the 40 s backstop)", 75 < m["t"] < 105,
          round(m["t"], 1))
    check("M2 the backstop was not needed (the runner stopped itself: rc 0)", "TIMEOUT" not in m["out"]
          and "runner rc 0" in m["out"], [l for l in m["out"].splitlines() if "runner rc" in l or "TIMEOUT" in l])
    server_gone("M2")

    print("M3 engine death (the fake engine dies 12 s after it starts)", flush=True)
    m = run_kernel("death", stop_s=300, admit_s=280, end_s=360, clients=4,
                   extra_env={"X1TK_FAKE_DELAY": "1", "X1TK_FAKE_DIE_AFTER_S": "12"})
    outputs_written(m, "M3")
    sm = m["sm"]
    check("M3 X1TK_ENGINE_DEATH logged, the run stopped, the summary says so",
          "X1TK_ENGINE_DEATH" in m["out"] and sm.get("engine_death") is True and sm.get("stop_reason") == "engine_death",
          (sm.get("stop_reason"), sm.get("engine_death")))
    check("M3 verdict INVALID with an engine reason", m["v"].get("verdict") == "INVALID"
          and any(x.startswith("engine") for x in m["v"].get("invalid", [])), m["v"].get("invalid"))
    check("M3 the kernel ended soon after the death (< 90 s)", m["t"] < 90, round(m["t"], 1))
    server_gone("M3")

    print("U2 readout selftest", flush=True)
    r = subprocess.run([sys.executable, "-B", os.path.join(XK, "x1tk_readout.py"), "--selftest", "--boot", "1000"],
                       capture_output=True, text=True, timeout=1800)
    check("U2 x1tk_readout.py --selftest -> SELFTEST PASS", r.returncode == 0 and "SELFTEST PASS" in r.stdout, r.stdout[-600:])
    check("U3 qwen_phase.py on disk keeps sha 2c8e552c (the rehearsal kit tests that file)", sha(QP) == QP_SHA, sha(QP)[:16])
    nb = {d: sha(os.path.join(W27, d, "arc-agi2-hybrid-v4.ipynb"))[:8] for d in NOTEBOOKS}
    check("U3 the four Saturday notebooks are unchanged (%s)" % NOTEBOOKS, nb == NOTEBOOKS, nb)
    print("X1TK MOCK:", "ALL PASS" if not FAILS else "FAIL: " + "; ".join(FAILS), flush=True)
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
