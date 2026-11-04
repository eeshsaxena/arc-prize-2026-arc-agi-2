#!/usr/bin/env python3
"""X1-T-K readout (X1TK_PREREG.md): the verdict of the same-box temperature A/B from a kernel output directory.

  python x1tk_readout.py <output_dir> [--json verdict.json]      last line: "X1TK VERDICT: GO|NO-GO|INVALID ..."
  python x1tk_readout.py --selftest                                synthetic GO / NO-GO / INVALID cases + a parse test
                                                                   on exp_t_kaggle/out/ (the real Kaggle log format)
<output_dir> is what `kaggle kernels output eeshsaxena/arc-x1t-temp -p <dir>` writes (the Kaggle log <slug>.log plus
x1tk/), or the x1tk/ directory itself. Standard library only (it runs inside the kernel too).

INVALID (no decision, v7 keeps T 0.6), any of:
  - either arm has < 44 scored keys (a cut, errored or missing record is not scored);
  - an engine death: X1TK_ENGINE_DEATH, the server process gone before the runner stopped it, a record marked
    engine_dead, or a fatal line in vllm_server.log before the stop (ERROR level, EngineDeadError, a Traceback that is
    not WARNING level);
  - a server or config mismatch: vLLM is not 0.27.1; the server's "non-default args" are not exactly version 7's plain
    server (any extra key such as reasoning_config or enable_prefix_caching, or another value); the logged argv or env
    is not v7's; the model is not the 27B FP8 (qwen3-8-27b-fp8-official); no MTP acceptance line; qwen_phase.py is not
    sha 2c8e552c...; the caps are not 61,440 / 4,096 / 81,920;
  - a sampling mismatch: a request body of arm T without temperature 1.0 or of arm C without 0.6, top_p 0.95 and top_k 20
    in both, any other body key (seed, penalties, ...), a body_mismatch count > 0, or a record whose fields disagree;
  - the runner never ran (no summary, no traces).
Otherwise, on K = the keys scored in BOTH arms (DET, rho and the paired task bootstrap are exp_t_score.py's):
GO only if all of
  1. H_T >= 14;  2. H_T >= H_C - 1;  3. rho (T vs the same-box control) >= 1.25;  4. lb80 >= 1.00;
  5. if a key is scored in one arm only, 1-4 also hold on the union with each missing record imputed as an unsolved
     forced commit at its cap (stage 2 = that arm's median forced stage-2 tokens).
Anything else is NO-GO. Secondary (never gates): both arms against the 15/48 historical baseline (T and the host check),
code / direct lines, modes, stage-1 means, unparsed, tok/s, preemption signs.
"""
import argparse, ast, glob, json, os, random, re, shutil, statistics, sys, tempfile

W = 0.17
H_FLOOR, RHO_GATE, LB_GATE, MIN_SCORED = 14, 1.25, 1.00, 44
# info only (X1TK_PREREG "Speed rule", 10-28): EXP-T's Kaggle server log at T 0.6 (MTP k=2), simple mean of the logged
# acceptance length over its lines with >= 20 running (the fresh-levers reference) and with >= 16 (X1-T-K runs <= 18)
ACC_REF20, ACC_REF16, ACC_R = 2.540, 2.524, 16
QP_SHA = "2c8e552c3c8febd6511feeab56196a437d0b2fdc308e407ef8a59c3e7ac1ead5"
MODEL_SUBSTR = "qwen3-8-27b-fp8-official"
SPEC = {"method": "mtp", "num_speculative_tokens": 2, "attention_backend": "TRITON_ATTN"}
V7_NDA = {"max_model_len": 81920, "served_model_name": ["qwen38"], "attention_backend": "TRITON_ATTN",
          "reasoning_parser": "qwen3", "tensor_parallel_size": 4, "gpu_memory_utilization": 0.94, "kv_cache_dtype": "fp8",
          "language_model_only": True, "max_num_seqs": 24, "speculative_config": SPEC}
V7_ARGV_TAIL = ["--served-model-name", "qwen38", "--tensor-parallel-size", "4", "--kv-cache-dtype", "fp8",
                "--attention-backend", "TRITON_ATTN", "--max-model-len", "81920", "--max-num-seqs", "24",
                "--gpu-memory-utilization", "0.94", "--reasoning-parser", "qwen3", "--port", "8000", "--language-model-only",
                "--speculative-config", json.dumps(SPEC)]
V7_ENV = {"VLLM_ATTENTION_BACKEND": "TRITON_ATTN", "VLLM_USE_FLASHINFER_SAMPLER": "0",
          "PYTORCH_ALLOC_CONF": "expandable_segments:True", "VLLM_USE_V2_MODEL_RUNNER": None}
ARM_T = {"T": 1.0, "C": 0.6}
BODY_KEYS = {"model", "max_tokens", "temperature", "top_p", "top_k", "skip_special_tokens", "stream", "stream_options"}
FATAL = re.compile(r"\bERROR\b|EngineDeadError|Traceback \(most recent call last\)|EngineCore encountered a fatal error|"
                   r"Engine core proc \S+ died")
HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- inputs
def kaggle_log_lines(path):
    """the text lines of a Kaggle kernel log (a JSON list of {stream_name, time, data}); [] if it is not one"""
    try:
        raw = open(path, encoding="utf-8", errors="ignore").read()
    except OSError:
        return []
    try:
        ents = json.loads(raw)
    except ValueError:  # a cut download: parse what is there, entry by entry
        ents = []
        for line in raw.splitlines():
            line = line.strip().lstrip("[,").rstrip("]")
            try:
                ents.append(json.loads(line))
            except ValueError:
                pass
    if not isinstance(ents, list):
        return []
    text = "".join(e.get("data", "") for e in ents if isinstance(e, dict))
    return text.splitlines()


def find_dirs(root):
    """-> (x1tk dir or None, Kaggle log path or None)"""
    xd = None
    for c in (root, os.path.join(root, "x1tk")):
        if any(os.path.exists(os.path.join(c, f)) for f in ("x1tk_summary.json", "x1tk_runner.log", "x1tk_T100.jsonl")):
            xd = c
            break
    if xd is None:
        hits = sorted(glob.glob(os.path.join(root, "**", "x1tk_summary.json"), recursive=True))
        xd = os.path.dirname(hits[0]) if hits else None
    logs = [p for p in sorted(glob.glob(os.path.join(root, "*.log"))) if open(p, "rb").read(1) == b"["]
    return xd, (logs[0] if logs else None)


def load_records(path):
    """{key: record} with the last record of a key winning (a cut copy's last line is skipped), + line count"""
    out, n = {}, 0
    if not path or not os.path.exists(path):
        return out, 0
    lines = [x for x in open(path, encoding="utf-8", errors="ignore") if x.strip()]
    for i, line in enumerate(lines):
        try:
            r = json.loads(line)
        except ValueError:
            if i == len(lines) - 1:
                continue
            raise
        n += 1
        out[r["key"]] = r
    return out, n


def scored(r):
    return (r is not None and not r.get("cut") and "error" not in r and r.get("mode") in ("natural", "forced", "continued")
            and isinstance(r.get("correct"), bool))


def parse_server_log(path, stop_bytes=None):
    s = {"version": None, "nda": None, "nda_raw": None, "genconf": None, "acc": [], "stats": [], "fatal": [],
         "kv_tokens": None, "lines": 0, "acc_r": []}
    if not path or not os.path.exists(path):
        return s
    data = open(path, "rb").read()
    if stop_bytes:
        data = data[:stop_bytes]
    st = re.compile(r"Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) tokens/s, Running: "
                    r"(\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%")
    run_at = {}  # timestamp -> Running of that stat line (the SpecDecoding line follows it in the same second)
    for line in data.decode("utf-8", "ignore").splitlines():
        s["lines"] += 1
        ts = re.search(r"(\d\d-\d\d \d\d:\d\d:\d\d) \[", line)
        m = re.search(r"\bversion (\d+\.\d+\.\d+)", line)
        if m and s["version"] is None:
            s["version"] = m.group(1)
        if "non-default args:" in line and s["nda"] is None:
            raw = line.split("non-default args:", 1)[1].strip()
            s["nda_raw"] = raw
            try:
                s["nda"] = ast.literal_eval(raw)
            except Exception:
                s["nda"] = "unparsable"
        m = re.search(r"overridden by the model's `generation_config.json`: `(\{.*?\})`", line)
        if m:
            try:
                s["genconf"] = ast.literal_eval(m.group(1))
            except Exception:
                s["genconf"] = m.group(1)
        m = re.search(r"Mean acceptance length: ([\d.]+)", line)
        if m:
            s["acc"].append(float(m.group(1)))
            c = re.search(r"Accepted: (\d+) tokens, Drafted: (\d+) tokens", line)
            s["acc_r"].append((float(m.group(1)), int(c.group(1)) if c else None, int(c.group(2)) if c else None,
                               run_at.get(ts.group(1)) if ts else None))
        m = st.search(line)
        if m:
            s["stats"].append([float(x) for x in m.groups()])
            if ts:
                run_at[ts.group(1)] = int(m.group(3))
        m = re.search(r"GPU KV cache size: ([\d,]+) tokens", line)
        if m:
            s["kv_tokens"] = int(m.group(1).replace(",", ""))
        if FATAL.search(line) and " WARNING " not in line:
            s["fatal"].append(line[:240])
    return s


def runner_markers(lines):
    m = {"bodies": [], "cmd": None, "env": None, "death": [], "stop": None, "prompt": None, "plan": None, "done": False,
         "qp": None, "patch": [], "server_up": None, "server_failed": False, "kernel_done": False}
    for line in lines:
        if "X1TK_BODY " in line:
            mm = re.search(r"X1TK_BODY arm=(\w) stage=(\d) ok=(\w+) (\{.*\})", line)
            if mm:
                try:
                    m["bodies"].append((mm.group(1), mm.group(2), mm.group(3) == "True", json.loads(mm.group(4))))
                except ValueError:
                    m["bodies"].append((mm.group(1), mm.group(2), False, {}))
        elif "X1TK_SERVER_CMD " in line:
            try:
                m["cmd"] = json.loads(line.split("X1TK_SERVER_CMD ", 1)[1])
            except ValueError:
                m["cmd"] = "unparsable"
        elif "X1TK_SERVER_ENV " in line:
            try:
                m["env"] = json.loads(line.split("X1TK_SERVER_ENV ", 1)[1])
            except ValueError:
                m["env"] = "unparsable"
        elif "X1TK_ENGINE_DEATH" in line:
            m["death"].append(line.strip()[:200])
        elif "X1TK_STOP " in line:
            m["stop"] = line.split("X1TK_STOP ", 1)[1].strip()
        elif "X1TK_PROMPT_CHECK" in line:
            m["prompt"] = line.split("X1TK_PROMPT_CHECK", 1)[1].strip()
        elif "X1TK_PLAN " in line:
            m["plan"] = line.split("X1TK_PLAN ", 1)[1].strip()
        elif "X1TK_RUN_DONE" in line:
            m["done"] = True
        elif "X1TK_QP sha256 " in line:
            m["qp"] = line.split("X1TK_QP sha256 ", 1)[1].strip()
        elif "X1TK_TEMP_PATCH" in line:
            m["patch"].append(line.strip())
        elif "X1TK_SERVER_UP" in line:
            m["server_up"] = line.strip()
        elif "X1TK_SERVER_FAILED" in line:
            m["server_failed"] = True
        elif "X1TK_DONE" in line:
            m["kernel_done"] = True
    return m


# ---------------------------------------------------------------- metrics (exp_t_score.py's)
def det_of(t):
    gen = (t.get("stage1_tokens") or 0) + (t.get("stage2_tokens") or 0)
    p = t.get("prompt_tokens") or 0
    rp = (p + (t.get("stage1_tokens") or 0)) if t.get("mode") in ("forced", "continued") else 0
    return gen, gen + W * (p + rp)


def row(t, task, bucket):
    gen, det = det_of(t)
    return {"task": task, "bucket": bucket, "h": int(bool(t.get("correct"))), "det": det, "gen": gen,
            "mode": t.get("mode"), "s1": t.get("stage1_tokens") or 0, "parsed": t.get("parsed"),
            "imputed": bool(t.get("imputed"))}


def agg(ks, cand, ref):
    h, d = sum(cand[k]["h"] for k in ks), sum(cand[k]["det"] for k in ks)
    bh, bd = sum(ref[k]["h"] for k in ks), sum(ref[k]["det"] for k in ks)
    rho = (h / d) / (bh / bd) if h and d and bh and bd else (0.0 if not h else float("inf"))
    return h, d, bh, bd, rho


def lb80(ks, cand, ref, boot):
    """20th percentile of rho over `boot` task-level resamples, both arms resampled together (random.Random(7))"""
    tasks = sorted({cand[k]["task"] for k in ks})
    by = {t: [k for k in ks if cand[k]["task"] == t] for t in tasks}
    rng, vals = random.Random(7), []
    for _ in range(boot):
        pick = [k for t in (rng.choice(tasks) for _ in tasks) for k in by[t]]
        vals.append(agg(pick, cand, ref)[4])
    vals.sort()
    return vals[int(0.2 * len(vals))]


def gates_on(ks, cand, ref, boot):
    h, d, bh, bd, rho = agg(ks, cand, ref)
    lb = lb80(ks, cand, ref, boot)
    g = [("H_T >= 14", h >= H_FLOOR, h), ("H_T >= H_C - 1", h >= bh - 1, "%d vs %d" % (h, bh)),
         ("rho >= 1.25", rho >= RHO_GATE, round(rho, 3)), ("lb80 >= 1.00", lb >= LB_GATE, round(lb, 3))]
    return {"outputs": len(ks), "H_T": h, "DET_T": d, "H_C": bh, "DET_C": bd, "rho": rho, "lb80": lb}, g


def impute(rec_like, base_row, s2):
    """an unsolved forced commit at the key's cap, for a key scored in the other arm only"""
    cap = rec_like.get("cap") or min(61440, 81920 - base_row["prompt"] - 4096 - 64)
    return {"key": rec_like["key"], "mode": "forced", "correct": False, "prompt_tokens": base_row["prompt"],
            "stage1_tokens": cap, "stage2_tokens": s2, "imputed": True}


# ---------------------------------------------------------------- the verdict
def readout(root, boot=4000, expect_model=MODEL_SUBSTR, expect_caps=(61440, 4096, 81920), expect_qp=QP_SHA,
            baseline=None):
    out, lines, inval = {"root": root}, [], []
    xd, klog = find_dirs(root)
    klines = kaggle_log_lines(klog) if klog else []
    out["kaggle_log"] = klog
    if xd is None:
        inval.append("no x1tk output directory (the runner never ran)")
        sm, rlines = {}, []
    else:
        try:
            sm = json.load(open(os.path.join(xd, "x1tk_summary.json")))
        except Exception:
            sm = {}
            inval.append("no readable x1tk_summary.json")
        rp = os.path.join(xd, "x1tk_runner.log")
        rlines = open(rp, encoding="utf-8", errors="ignore").read().splitlines() if os.path.exists(rp) else []
    if not rlines:
        rlines = [x for x in klines if "x1tk" in x.lower()]
    mk = runner_markers(rlines)
    mk["kernel_done"] = mk["kernel_done"] or any("X1TK_DONE" in x for x in klines)
    sv = parse_server_log(os.path.join(xd, "vllm_server.log") if xd else None, sm.get("server_log_bytes_at_stop"))
    out["server"] = {k: sv[k] for k in ("version", "nda", "genconf", "kv_tokens", "lines")}
    out["server"]["acc_mean"] = round(statistics.mean(sv["acc"]), 3) if sv["acc"] else None
    out["server"]["fatal"] = sv["fatal"][:5]

    # -- config
    cfg = []
    if sv["version"] != "0.27.1":
        cfg.append("vLLM version %s (want 0.27.1)" % sv["version"])
    nda = sv["nda"]
    if not isinstance(nda, dict):
        cfg.append("server non-default args missing or unparsable")
    else:
        model = str(nda.get("model", ""))
        extra = sorted(set(nda) - set(V7_NDA) - {"model", "model_tag"})
        diff = sorted(k for k in V7_NDA if nda.get(k) != V7_NDA[k])
        if extra:
            cfg.append("server args beyond version 7's: %s" % {k: nda[k] for k in extra})
        if diff:
            cfg.append("server args differ from version 7's: %s" % {k: (nda.get(k), V7_NDA[k]) for k in diff})
        if expect_model not in model.lower() or "thinkingcap" in model.lower():
            cfg.append("model %s is not the 27B FP8 (%s)" % (model, expect_model))
    if not sv["acc"]:
        cfg.append("no MTP acceptance line in the server log")
    elif max(sv["acc"]) > 3.0001:
        cfg.append("MTP acceptance %.2f > 3 (not k=2)" % max(sv["acc"]))
    cmd = mk["cmd"] or sm.get("server_cmd")
    if not isinstance(cmd, list) or len(cmd) < 3 or not re.search(r"[\\/]vllm$", cmd[0]) or cmd[1] != "serve" \
            or cmd[3:] != V7_ARGV_TAIL or expect_model not in cmd[2].lower():
        cfg.append("server argv is not version 7's: %s" % (cmd if not isinstance(cmd, list) else cmd[1:4] + ["..."]))
    env = mk["env"] or sm.get("server_env")
    if not isinstance(env, dict) or any(env.get(k) != v for k, v in V7_ENV.items()):
        cfg.append("server env is not version 7's: %s" % ({k: env.get(k) for k in V7_ENV} if isinstance(env, dict) else env))
    qp = mk["qp"] or sm.get("qwen_phase_sha256")
    if qp != expect_qp:
        cfg.append("qwen_phase.py sha %s (want %s)" % (str(qp)[:16], expect_qp[:16]))
    caps = (sm.get("think_cap"), sm.get("answer_cap"), sm.get("max_model_len"))
    if caps != tuple(expect_caps):
        cfg.append("caps %s (want %s)" % (caps, tuple(expect_caps)))

    # -- sampling
    smp = []
    seen = {}
    for arm, stage, ok, b in mk["bodies"]:
        seen.setdefault((arm, stage), b)
        want = ARM_T.get(arm)
        if (not ok or set(b) != BODY_KEYS or b.get("temperature") != want or b.get("top_p") != 0.95 or b.get("top_k") != 20
                or b.get("stream") is not True or b.get("skip_special_tokens") is not False
                or b.get("stream_options") != {"include_usage": True}):
            smp.append("body arm %s stage %s: %s" % (arm, stage, b))
    for arm in ARM_T:
        if (arm, "1") not in seen:
            smp.append("no logged stage-1 body for arm %s" % arm)
    if sm.get("body_mismatch"):
        smp.append("%d request bodies did not carry their arm's sampling fields" % sm["body_mismatch"])
    out["bodies"] = {"%s%s" % k: v for k, v in sorted(seen.items())}

    # -- records
    T, nT = load_records(os.path.join(xd, "x1tk_T100.jsonl") if xd else None)
    C, nC = load_records(os.path.join(xd, "x1tk_T060.jsonl") if xd else None)
    base_path = baseline or os.path.join(xd or "", "..", "x1tk_kit", "g2c_baseline_per_output.json")
    for cand in (base_path, os.path.join(HERE, "g2c_baseline_per_output.json"),
                 os.path.join(HERE, "..", "gold_rental", "kit_x1t", "g2c_baseline_per_output.json")):
        if cand and os.path.exists(cand):
            base = json.load(open(cand))["outputs"]
            break
    else:
        base = None
        inval.append("no g2c_baseline_per_output.json (keys, tasks, buckets)")
    for arm, R in (("T", T), ("C", C)):
        for k, r in R.items():
            if scored(r) and (r.get("temperature") != ARM_T[arm] or r.get("top_p") != 0.95 or r.get("top_k") != 20
                              or r.get("arm") != arm):
                smp.append("record %s arm %s carries T %s top_p %s top_k %s" % (k, r.get("arm"), r.get("temperature"),
                                                                               r.get("top_p"), r.get("top_k")))
                break
    if base is not None:
        for arm, R in (("T", T), ("C", C)):
            for k, r in R.items():
                if scored(r) and k in base:
                    want = min(expect_caps[0], expect_caps[2] - r.get("prompt_tokens", 0) - expect_caps[1] - 64)
                    if r.get("cap") != want:
                        cfg.append("record %s arm %s cap %s (want %s)" % (k, arm, r.get("cap"), want))
                        break

    # -- engine death
    death = []
    if sm.get("engine_death") or mk["death"]:
        death.append("X1TK_ENGINE_DEATH: %s" % (mk["death"][:1] or "summary flag"))
    if sm.get("server_rc_at_stop") is not None:
        death.append("the server process had exited before the runner stopped it (rc %s)" % sm["server_rc_at_stop"])
    if sv["fatal"]:
        death.append("%d fatal line(s) in vllm_server.log before the stop, first: %s" % (len(sv["fatal"]), sv["fatal"][0]))
    if any(r.get("engine_dead") for R in (T, C) for r in R.values()):
        death.append("a record is marked engine_dead")
    if mk["server_failed"]:
        death.append("X1TK_SERVER_FAILED (the server never came up)")

    keys = list(base) if base else []
    sT = [k for k in keys if scored(T.get(k))]
    sC = [k for k in keys if scored(C.get(k))]
    out["scored"] = {"T": len(sT), "C": len(sC), "records_T": nT, "records_C": nC,
                     "cut": {a: sum(1 for r in R.values() if r.get("cut")) for a, R in (("T", T), ("C", C))},
                     "errors": {a: sum(1 for r in R.values() if "error" in r) for a, R in (("T", T), ("C", C))}}
    lines.append("X1-T-K readout of %s" % root)
    lines.append("  runner: %s | stop %s | plan %s" % ("RUN_DONE" if mk["done"] else "no RUN_DONE", mk["stop"], mk["plan"]))
    lines.append("  server: vLLM %s, KV %s tokens, MTP acceptance %s over %d lines, %d stat lines, generation_config "
                 "defaults %s" % (sv["version"], sv["kv_tokens"], out["server"]["acc_mean"], len(sv["acc"]),
                                  len(sv["stats"]), sv["genconf"]))
    if sv["stats"]:
        gen = [x[1] for x in sv["stats"] if x[2] > 0]
        lines.append("  throughput: mean gen %.0f tok/s over %d busy lines; lines with requests waiting (preemption) %d; "
                     "max KV %.1f %%" % (statistics.mean(gen) if gen else 0, len(gen), sum(1 for x in sv["stats"] if x[3] > 0),
                                         max(x[4] for x in sv["stats"])))
    # speed rule, info only: never changes the verdict (X1TK_PREREG "Speed rule"; the T build's own commit decides)
    busy = [x[0] for x in sv["acc_r"] if x[3] is not None and x[3] >= ACC_R]
    tw = [x for x in sv["acc_r"] if x[1] is not None and x[2]]
    nsp = ((nda.get("speculative_config") or {}).get("num_speculative_tokens") if isinstance(nda, dict) else None) or 2
    am = statistics.mean(busy) if busy else None
    out["server"]["acc_busy_mean"] = round(am, 3) if am else None
    lines.append("  MTP mean acceptance length (info only, never gates; both arms mixed on one server): %s over %d lines "
                 "with >= %d running, token-weighted %s over %d lines; EXP-T at T 0.6: %.3f (>= 20 running), %.3f (>= %d)%s"
                 % ("%.3f" % am if am else "-", len(busy), ACC_R,
                    "%.3f" % (1 + nsp * sum(x[1] for x in tw) / sum(x[2] for x in tw)) if tw else "-", len(tw), ACC_REF20,
                    ACC_REF16, ACC_R, "; equal token shares would put the T 1.0 arm near 2 x %.3f - %.3f = %.3f" % (
                        am, ACC_REF16, 2 * am - ACC_REF16) if am else ""))
    lines.append("  bodies: %s" % "; ".join("%s: T %s top_p %s top_k %s" % (k, v.get("temperature"), v.get("top_p"),
                                                                         v.get("top_k")) for k, v in sorted(out["bodies"].items())))
    lines.append("  scored: T %d/48, control %d/48 (cut T %d / C %d, errors T %d / C %d)" % (
        len(sT), len(sC), out["scored"]["cut"]["T"], out["scored"]["cut"]["C"], out["scored"]["errors"]["T"],
        out["scored"]["errors"]["C"]))
    if mk["prompt"]:
        lines.append("  prompt check: %s" % mk["prompt"][:200])
    if len(sT) < MIN_SCORED or len(sC) < MIN_SCORED:
        inval.append("scored keys T %d / control %d (need >= %d each)" % (len(sT), len(sC), MIN_SCORED))
    inval += ["config: " + x for x in cfg] + ["sampling: " + x for x in smp] + ["engine: " + x for x in death]
    out["invalid"] = inval
    if base is not None and sT and sC:
        RT = {k: row(T[k], base[k]["task"], base[k]["bucket"]) for k in sT}
        RC = {k: row(C[k], base[k]["task"], base[k]["bucket"]) for k in sC}
        RB = {k: {"task": b["task"], "bucket": b["bucket"], "h": int(bool(b["correct"])), "det": b["det"], "gen": b["gen"],
                  "mode": b["mode"], "s1": b["stage1"], "parsed": None, "imputed": False} for k, b in base.items()}
        K = [k for k in keys if k in RT and k in RC]
        for name, R, ks in (("T 1.0 arm", RT, sT), ("T 0.6 ctl", RC, sC), ("baseline", RB, keys)):
            modes = {}
            for k in ks:
                modes[R[k]["mode"]] = modes.get(R[k]["mode"], 0) + 1
            unp = sum(1 for k in ks if R[k]["parsed"] is False)
            lines.append("  %-10s outs %2d  H %2d  DET %9.0f  mean stage-1 %5.0f  modes %s  unparsed %s" % (
                name, len(ks), sum(R[k]["h"] for k in ks), sum(R[k]["det"] for k in ks),
                sum(R[k]["s1"] for k in ks) / max(len(ks), 1), dict(sorted(modes.items())),
                unp if name != "baseline" else "-"))
        lines.append("  readouts (exp_t_score.py's block; rho = (H/DET) / (H_ref/DET_ref)):")
        for name, cand, ref, ks in (("T vs same-box ctl", RT, RC, K), ("T vs 10-07 baseline", RT, RB, sT),
                                    ("ctl vs 10-07 baseline", RC, RB, sC)):
            for part in ("all", "code", "direct"):
                kk = [k for k in ks if part == "all" or cand[k]["bucket"] == part]
                if not kk:
                    continue
                h, d, bh, bd, rho = agg(kk, cand, ref)
                lines.append("    %-22s %-6s outs %2d  H %2d (ref %2d)  DET %9.0f (ref %9.0f)  rho %.2f  lb80 %.2f" % (
                    name, part, len(kk), h, bh, d, bd, rho, lb80(kk, cand, ref, boot)))
        res, gates = gates_on(K, RT, RC, boot)
        out["paired"] = res
        U = [k for k in keys if (k in RT) != (k in RC)]
        ugates = []
        if U:
            med = {}
            for arm, R in (("T", RT), ("C", RC)):
                s2 = [(T if arm == "T" else C)[k].get("stage2_tokens") or 0 for k in R if R[k]["mode"] == "forced"]
                med[arm] = int(statistics.median(s2)) if s2 else 1800
            UT, UC = dict(RT), dict(RC)
            for k in U:
                if k not in UT:
                    UT[k] = row(impute(C[k], base[k], med["T"]), base[k]["task"], base[k]["bucket"])
                if k not in UC:
                    UC[k] = row(impute(T[k], base[k], med["C"]), base[k]["task"], base[k]["bucket"])
            ures, ug = gates_on(K + U, UT, UC, boot)
            out["union_imputed"] = ures
            ugates = [("union-imputed " + n, ok, v) for n, ok, v in ug]
        lines.append("  gates (paired keys K = %d scored in both arms%s):" % (
            len(K), "; %d keys scored in one arm only -> union check" % len(U) if U else ""))
        for n, ok, v in gates + ugates:
            lines.append("    %-3s %s = %s" % ("ok" if ok else "no", n, v))
        out["gates"] = [{"gate": n, "pass": bool(ok), "value": v} for n, ok, v in gates + ugates]
        go = all(ok for _, ok, _ in gates + ugates)
    else:
        go = False
        out["gates"] = []
    if inval:
        out["verdict"] = "INVALID"
        for x in inval:
            lines.append("  INVALID: %s" % x)
        tail = "%s -> no decision, v7 keeps T 0.6" % inval[0]
    else:
        out["verdict"] = "GO" if go else "NO-GO"
        p = out.get("paired", {})
        tail = "T 1.0 %s/%s vs T 0.6 %s/%s on %s paired keys, rho %.2f, lb80 %.2f -> %s" % (
            p.get("H_T"), p.get("outputs"), p.get("H_C"), p.get("outputs"), p.get("outputs"), p.get("rho", 0),
            p.get("lb80", 0), "QWEN_TEMP=1.0 builds (v73t/v74t) become eligible, G-C validates them" if go
            else "v7 keeps T 0.6")
    lines.append("X1TK VERDICT: %s %s" % (out["verdict"], tail))
    return out, lines


# ---------------------------------------------------------------- selftest
def _write_case(d, T, C, base_dir, nda=None, version="0.27.1", fatal=False, summary=None, bodies=None, model=None,
                runner_in_kaggle_log=False, acc=2.53):
    os.makedirs(os.path.join(d, "x1tk"), exist_ok=True)
    x = os.path.join(d, "x1tk")
    model = model or "/kaggle/input/models/mikedan7/qwen3-8-27b-fp8-official/pytorch/hf-fp8/1"
    nd = dict({"model_tag": model, "model": model}, **V7_NDA) if nda is None else nda
    srv = ["(APIServer pid=42) INFO 10-31 00:03:01 [api_utils.py:345]  vLLM banner  version %s" % version,
           "(APIServer pid=42) INFO 10-31 00:03:01 [api_utils.py:273] non-default args: %r" % (nd,),
           "(EngineCore pid=856) WARNING 10-31 00:05:24 [import_utils.py:408] Traceback (most recent call last):",
           "(EngineCore pid=856) INFO 10-31 00:09:35 [kv_cache_utils.py:2235] GPU KV cache size: 1,219,399 tokens",
           "(APIServer pid=42) WARNING 10-31 00:09:53 [model.py:1637] Default vLLM sampling parameters have been overridden "
           "by the model's `generation_config.json`: `{'temperature': 1.0, 'top_k': 20, 'top_p': 0.95}`. If this is not "
           "intended, please relaunch vLLM instance with `--generation-config vllm`."]
    for i in range(5):
        srv.append("(APIServer pid=42) INFO 10-31 00:1%d:00 [loggers.py:310] Engine 000: Avg prompt throughput: 0.0 "
                   "tokens/s, Avg generation throughput: 380.0 tokens/s, Running: 18 reqs, Waiting: 0 reqs, GPU KV cache "
                   "usage: 70.0%%, Prefix cache hit rate: 0.0%%" % i)
        srv.append("(APIServer pid=42) INFO 10-31 00:1%d:00 [metrics.py:120] SpecDecoding metrics: Mean acceptance "
                   "length: %.2f, Accepted throughput: 52.80 tokens/s" % (i, acc))
    if fatal:
        srv.append("(EngineCore pid=856) ERROR 10-31 02:00:00 [core.py:1000] EngineCore encountered a fatal error.")
    body = lambda t: {"max_tokens": 61440, "model": "qwen38", "skip_special_tokens": False, "stream": True,
                      "stream_options": {"include_usage": True}, "temperature": t, "top_k": 20, "top_p": 0.95}
    bl = bodies or [("T", "1", body(1.0)), ("C", "1", body(0.6)), ("T", "2", dict(body(1.0), max_tokens=4096)),
                    ("C", "2", dict(body(0.6), max_tokens=4096))]
    cmd = ["/tmp/qenv/bin/vllm", "serve", model] + V7_ARGV_TAIL
    env = {"VLLM_ATTENTION_BACKEND": "TRITON_ATTN", "VLLM_USE_FLASHINFER_SAMPLER": "0",
           "PYTORCH_ALLOC_CONF": "expandable_segments:True", "VLLM_USE_V2_MODEL_RUNNER": None}
    rl = ["00:00:01 [x1tk +0.0m] X1TK_QP sha256 %s" % QP_SHA, "00:00:02 [x1tk +0.0m] X1TK_SERVER_CMD %s" % json.dumps(cmd),
          "00:00:02 [x1tk +0.0m] X1TK_SERVER_ENV %s" % json.dumps(env, sort_keys=True),
          "00:09:58 [x1tk +9.9m] X1TK_SERVER_UP in 590 s",
          "00:10:01 [x1tk +10.0m] X1TK_PROMPT_CHECK ok: 48 prompts, 394318 tokens"]
    rl += ["00:10:0%d [x1tk +10.0m] X1TK_BODY arm=%s stage=%s ok=%s %s" % (i, a, s, a in ARM_T and b["temperature"] == ARM_T[a],
                                                                        json.dumps(b, sort_keys=True))
           for i, (a, s, b) in enumerate(bl)]
    rl += ["05:40:00 [x1tk +340.0m] X1TK_STOP reason=done {}", "05:40:05 [x1tk +340.1m] X1TK_SERVER_STOP",
           "05:40:06 [x1tk +340.1m] X1TK_RUN_DONE"]
    sm = {"engine_death": False, "body_mismatch": 0, "think_cap": 61440, "answer_cap": 4096, "max_model_len": 81920,
          "qwen_phase_sha256": QP_SHA, "server_rc_at_stop": None, "server_log_bytes_at_stop": None}
    sm.update(summary or {})
    open(os.path.join(x, "vllm_server.log"), "w").write("\n".join(srv) + "\n")
    if runner_in_kaggle_log:
        ents = [{"stream_name": "stdout", "time": float(i), "data": l + "\n"} for i, l in enumerate(rl + ["X1TK_DONE"])]
        open(os.path.join(d, "arc-x1t-temp.log"), "w").write("[" + "\n,".join(json.dumps(e) for e in ents) + "]")
    else:
        open(os.path.join(x, "x1tk_runner.log"), "w").write("\n".join(rl) + "\n")
    json.dump(sm, open(os.path.join(x, "x1tk_summary.json"), "w"))
    for name, R in (("x1tk_T100.jsonl", T), ("x1tk_T060.jsonl", C)):
        with open(os.path.join(x, name), "w") as f:
            for r in R.values():
                f.write(json.dumps(r) + "\n")
    os.makedirs(os.path.join(d, "x1tk_kit"), exist_ok=True)
    shutil.copy(os.path.join(base_dir, "g2c_baseline_per_output.json"), os.path.join(d, "x1tk_kit"))


def selftest(a):
    fails = []

    def check(name, ok, detail=""):
        print("  %-4s %s%s" % ("ok" if ok else "FAIL", name, (": " + str(detail)[:300]) if detail != "" else ""))
        if not ok:
            fails.append(name)

    kit = a.kit_x1t
    base = json.load(open(os.path.join(kit, "g2c_baseline_per_output.json")))["outputs"]
    BT = {}
    for line in open(a.baseline_traces):
        t = json.loads(line)
        BT[t["key"]] = t

    def arm(R, name):
        return {k: dict(t, arm=name, temperature=ARM_T[name], top_p=0.95, top_k=20,
                        cap=min(61440, 81920 - t["prompt_tokens"] - 4096 - 64)) for k, t in R.items()}

    wrong = [k for k in base if not base[k]["correct"]]
    right = [k for k in base if base[k]["correct"]]
    used, flip = set(), []
    for k in wrong:
        if base[k]["task"] not in used:
            flip.append(k)
            used.add(base[k]["task"])
    up = lambda n: {k: dict(t, correct=(t["correct"] or k in flip[:n])) for k, t in BT.items()}
    tmp = tempfile.mkdtemp(prefix="x1tk_selftest_")

    def run_case(name, T, C, **kw):
        d = os.path.join(tmp, name)
        _write_case(d, arm(T, "T"), arm(C, "C"), kit, **kw)
        v, lines = readout(d, boot=a.boot)
        return v, lines

    try:
        print("SELFTEST 1: synthetic verdicts")
        v, lines = run_case("go", up(6), BT)
        print("\n".join("    | " + x for x in lines))
        check("T +6 solves (6 tasks) against a baseline-like control -> GO", v["verdict"] == "GO", lines[-1])
        check("paired 48/48, rho 1.40", v["paired"]["outputs"] == 48 and abs(v["paired"]["rho"] - 1.4) < 1e-9,
              v["paired"])
        v, lines = run_case("null", BT, BT)
        check("T = control -> NO-GO (rho 1.00)", v["verdict"] == "NO-GO" and abs(v["paired"]["rho"] - 1) < 1e-9, lines[-1])
        cheap = {k: dict(t, correct=(t["correct"] and k not in right[:2]), stage1_tokens=t["stage1_tokens"] // 2,
                         stage2_tokens=(t.get("stage2_tokens") or 0) // 2) for k, t in BT.items()}
        v, lines = run_case("cheap", cheap, BT)
        check("T 13/48 at about half the DET: rho >= 1.25 but H < 14 -> NO-GO",
              v["verdict"] == "NO-GO" and v["paired"]["rho"] >= 1.25 and v["paired"]["H_T"] == 13, lines[-1])
        lucky = {k: dict(t, correct=True) if k in flip[:5] else t for k, t in BT.items()}
        v, lines = run_case("lucky", up(6), lucky)
        check("a lucky control (20/48) blocks T +6 -> NO-GO", v["verdict"] == "NO-GO" and v["paired"]["H_C"] == 20, lines[-1])
        dear = {k: dict(t, correct=(t["correct"] or k in flip[:4]), stage1_tokens=int(t["stage1_tokens"] * 1.25))
                for k, t in BT.items()}
        v, lines = run_case("dear", dear, BT)
        check("T +4 solves at +25 %% stage-1 tokens -> NO-GO (rho %.2f)" % v["paired"]["rho"], v["verdict"] == "NO-GO",
              lines[-1])
        v, lines = run_case("acc_low", up(6), BT, acc=2.20)
        info = [x for x in lines if "MTP mean acceptance length (info only" in x]
        check("MTP acceptance 2.20 (T 1.0 slowing the drafts) is info only: still GO, the info line prints 2.200 over 5 "
              "lines vs EXP-T's 2.540", v["verdict"] == "GO" and info and "2.200 over 5 lines with >= 16 running" in info[0]
              and "2.540 (>= 20 running)" in info[0] and v["server"]["acc_busy_mean"] == 2.2, info or lines[-1])

        print("SELFTEST 2: INVALID cases")
        cutC = dict(BT)
        for k in list(cutC)[:5]:
            cutC[k] = {"key": k, "cut": True, "reason": "timebox", "prompt_tokens": BT[k]["prompt_tokens"]}
        v, lines = run_case("cut5", up(6), cutC)
        check("control with 43 scored keys (5 cut) -> INVALID", v["verdict"] == "INVALID" and v["scored"]["C"] == 43, lines[-1])
        errT = dict(up(6))
        for k in list(errT)[:5]:
            errT[k] = dict(errT[k], error="RuntimeError('HTTP 500')", correct=False)
        v, lines = run_case("err5", errT, BT)
        check("T arm with 5 request errors (43 scored) -> INVALID", v["verdict"] == "INVALID" and v["scored"]["T"] == 43,
              lines[-1])
        v, lines = run_case("death", up(6), BT, summary={"engine_death": True})
        check("engine death flag -> INVALID", v["verdict"] == "INVALID" and any("engine" in x for x in v["invalid"]), lines[-1])
        v, lines = run_case("fatal", up(6), BT, fatal=True)
        check("an ERROR-level EngineCore line before the stop -> INVALID", v["verdict"] == "INVALID", lines[-1])
        v, lines = run_case("rc", up(6), BT, summary={"server_rc_at_stop": -9})
        check("the server exited before the runner stopped it -> INVALID", v["verdict"] == "INVALID", lines[-1])
        model = "/kaggle/input/models/mikedan7/qwen3-8-27b-fp8-official/pytorch/hf-fp8/1"
        for tag, nda in (("reasoning_config", dict({"model_tag": model, "model": model, "reasoning_config": {"x": 1}}, **V7_NDA)),
                         ("max_num_seqs 32", dict({"model_tag": model, "model": model}, **dict(V7_NDA, max_num_seqs=32))),
                         ("prefix caching", dict({"model_tag": model, "model": model, "enable_prefix_caching": True}, **V7_NDA))):
            v, lines = run_case("cfg_" + tag.split()[0], up(6), BT, nda=nda)
            check("server args with %s -> INVALID" % tag, v["verdict"] == "INVALID" and any("server args" in x for x in v["invalid"]),
                  lines[-1])
        tc = "/kaggle/input/models/nischaydnk/thinkingcap-qwen38-27b-fp8/pytorch/fp8/1"
        v, lines = run_case("cfg_model", up(6), BT, nda=dict({"model_tag": tc, "model": tc}, **V7_NDA))
        check("the ThinkingCap model -> INVALID", v["verdict"] == "INVALID" and any("model" in x for x in v["invalid"]), lines[-1])
        v, lines = run_case("cfg_ver", up(6), BT, version="0.31.0")
        check("vLLM 0.31.0 -> INVALID", v["verdict"] == "INVALID", lines[-1])
        v, lines = run_case("cfg_k3", up(6), BT, acc=3.6)
        check("MTP acceptance 3.6 (k=3) -> INVALID", v["verdict"] == "INVALID", lines[-1])
        b = lambda t, **kw: dict({"max_tokens": 61440, "model": "qwen38", "skip_special_tokens": False, "stream": True,
                                  "stream_options": {"include_usage": True}, "temperature": t, "top_k": 20, "top_p": 0.95}, **kw)
        v, lines = run_case("smp_temp", up(6), BT, bodies=[("T", "1", b(0.6)), ("C", "1", b(0.6))])
        check("arm T body at temperature 0.6 -> INVALID", v["verdict"] == "INVALID" and any("sampling" in x for x in v["invalid"]),
              lines[-1])
        v, lines = run_case("smp_seed", up(6), BT, bodies=[("T", "1", b(1.0, seed=7)), ("C", "1", b(0.6))])
        check("a body with an extra key (seed) -> INVALID", v["verdict"] == "INVALID", lines[-1])
        v, lines = run_case("smp_count", up(6), BT, summary={"body_mismatch": 2})
        check("body_mismatch 2 in the summary -> INVALID", v["verdict"] == "INVALID", lines[-1])
        d = os.path.join(tmp, "smp_rec")
        Tw = arm(up(6), "T")
        k0 = next(iter(Tw))
        Tw[k0] = dict(Tw[k0], temperature=0.6)
        _write_case(d, Tw, arm(BT, "C"), kit)
        v, lines = readout(d, boot=a.boot)
        check("a T record carrying temperature 0.6 -> INVALID", v["verdict"] == "INVALID", lines[-1])
        v, lines = run_case("caps", up(6), BT, summary={"think_cap": 49152})
        check("think cap 49,152 -> INVALID", v["verdict"] == "INVALID", lines[-1])
        v, lines = run_case("qp", up(6), BT, summary={"qwen_phase_sha256": "0" * 64})
        d = os.path.join(tmp, "qp")
        rl = open(os.path.join(d, "x1tk", "x1tk_runner.log")).read().replace(QP_SHA, "0" * 64)
        open(os.path.join(d, "x1tk", "x1tk_runner.log"), "w").write(rl)
        v, lines = readout(d, boot=a.boot)
        check("another qwen_phase.py -> INVALID", v["verdict"] == "INVALID", lines[-1])
        v, lines = readout(os.path.join(tmp, "nothing_here"), boot=a.boot)
        check("an empty directory -> INVALID", v["verdict"] == "INVALID", lines[-1])

        print("SELFTEST 3: 46/48 paired + the union check, and the Kaggle-log-only path")
        found = None
        cutk = right[:2]
        for n in range(3, 9):
            Tn = up(n)
            for k in cutk:
                Tn[k] = {"key": k, "cut": True, "reason": "timebox", "prompt_tokens": BT[k]["prompt_tokens"]}
            d = os.path.join(tmp, "union%d" % n)
            _write_case(d, arm(Tn, "T"), arm(BT, "C"), kit)
            v, lines = readout(d, boot=a.boot)
            g = {x["gate"]: x["pass"] for x in v["gates"]}
            pair_ok = all(p for n_, p in g.items() if not n_.startswith("union"))
            union_ok = all(p for n_, p in g.items() if n_.startswith("union"))
            if pair_ok and not union_ok:
                found = (n, v, lines)
                break
        check("a T arm missing 2 keys the control solved: paired gates pass, the union check blocks -> NO-GO",
              found is not None and found[1]["verdict"] == "NO-GO", found and found[2][-1])
        if found:
            print("\n".join("    | " + x for x in found[2] if "gates" in x or "union" in x or "VERDICT" in x))
        d = os.path.join(tmp, "klog")
        _write_case(d, arm(up(6), "T"), arm(BT, "C"), kit, runner_in_kaggle_log=True)
        v, lines = readout(d, boot=a.boot)
        check("runner markers read from the Kaggle log alone (no x1tk_runner.log) -> GO", v["verdict"] == "GO", lines[-1])

        print("SELFTEST 4: parity with x1t_score.py (same formulas)")
        xs = os.path.join(kit, "x1t_score.py")
        if os.path.exists(xs):
            sys.path.insert(0, kit)
            sys.dont_write_bytecode = True
            import x1t_score
            ref, _ = x1t_score.score(up(6), base, "ab", ctl_T=BT, boot=a.boot)
            r = ref["T-arm vs same-box ctl"]["all"]
            v, _ = run_case("parity", up(6), BT)
            p = v["paired"]
            check("H, DET, rho, lb80 equal x1t_score's design AB block", (p["H_T"], p["H_C"], round(p["DET_T"], 3),
                  round(p["DET_C"], 3), round(p["rho"], 9), round(p["lb80"], 9)) == (r["H"], r["ref_H"], round(r["DET"], 3),
                  round(r["ref_DET"], 3), round(r["rho"], 9), round(r["lb80"], 9)), (p, r))
        else:
            print("  skip (no x1t_score.py)")

        print("SELFTEST 5: parse test on the real Kaggle output of EXP-T (%s)" % a.expt_out)
        if os.path.isdir(a.expt_out):
            kl = [p for p in glob.glob(os.path.join(a.expt_out, "*.log"))]
            kt = kaggle_log_lines(kl[0]) if kl else []
            check("the Kaggle log (JSON list) parses into text lines with EXPT_DONE and the g2c lines",
                  len(kt) > 100 and any("EXPT_DONE" in x for x in kt) and sum("[g2c]" in x for x in kt) >= 48, len(kt))
            sv = parse_server_log(os.path.join(a.expt_out, "expt", "vllm_server.log"))
            nda = sv["nda"] if isinstance(sv["nda"], dict) else {}
            check("vllm_server.log: version 0.27.1, non-default args parsed (TP 4, 24 seqs, MTP k 2, 81,920)",
                  sv["version"] == "0.27.1" and nda.get("tensor_parallel_size") == 4 and nda.get("max_num_seqs") == 24
                  and (nda.get("speculative_config") or {}).get("num_speculative_tokens") == 2
                  and nda.get("max_model_len") == 81920, {k: nda.get(k) for k in ("tensor_parallel_size", "max_num_seqs",
                                                                                   "max_model_len")})
            check("EXP-T's server args are version 7's apart from the model",
                  {k: v_ for k, v_ in nda.items() if k not in ("model", "model_tag")} == V7_NDA, sorted(nda))
            check("generation_config defaults parsed: T 1.0, top_k 20, top_p 0.95",
                  sv["genconf"] == {"temperature": 1.0, "top_k": 20, "top_p": 0.95}, sv["genconf"])
            check("930 stat lines, MTP acceptance mean ~2.53, KV 1,219,399, no fatal line",
                  len(sv["stats"]) == 930 and abs(statistics.mean(sv["acc"]) - 2.53) < 0.01 and sv["kv_tokens"] == 1219399
                  and not sv["fatal"], (len(sv["stats"]), round(statistics.mean(sv["acc"]), 3), sv["kv_tokens"], sv["fatal"][:2]))
            r20 = [x[0] for x in sv["acc_r"] if x[3] is not None and x[3] >= 20]
            r16 = [x[0] for x in sv["acc_r"] if x[3] is not None and x[3] >= ACC_R]
            check("acceptance lines paired with their stat line's Running: EXP-T's %.3f over 475 lines with >= 20 running "
                  "and %.3f with >= 16 (the info line's references)" % (ACC_REF20, ACC_REF16),
                  len(r20) == 475 and round(statistics.mean(r20), 3) == ACC_REF20 and round(statistics.mean(r16), 3) == ACC_REF16,
                  (len(r20), r20 and round(statistics.mean(r20), 3), r16 and round(statistics.mean(r16), 3)))
            v, lines = readout(a.expt_out, boot=200)
            check("readout of the EXP-T output directory -> INVALID (no X1-T-K run there)", v["verdict"] == "INVALID", lines[-1])
            d = os.path.join(tmp, "expt_server")
            _write_case(d, arm(up(6), "T"), arm(BT, "C"), kit)
            shutil.copy(os.path.join(a.expt_out, "expt", "vllm_server.log"), os.path.join(d, "x1tk", "vllm_server.log"))
            v, lines = readout(d, boot=a.boot)
            check("an otherwise valid run with EXP-T's real server log -> INVALID on the ThinkingCap model only",
                  v["verdict"] == "INVALID" and [x for x in v["invalid"] if "model" in x] and
                  all("model" in x or "argv" in x for x in v["invalid"]), v["invalid"])
        else:
            print("  skip (no %s)" % a.expt_out)
        p1 = os.path.join(a.exp1_out, "exp1", "vllm_server.log")
        print("SELFTEST 6: the real 27B FP8 server log of the EXP-1 pilot (%s)" % p1)
        if os.path.exists(p1):
            sv = parse_server_log(p1)
            nda = sv["nda"] if isinstance(sv["nda"], dict) else {}
            check("EXP-1's server args (27B FP8, v7 flags) equal version 7's plain server exactly",
                  {k: v_ for k, v_ in nda.items() if k not in ("model", "model_tag")} == V7_NDA
                  and MODEL_SUBSTR in str(nda.get("model")) and sv["version"] == "0.27.1", nda.get("model"))
            d = os.path.join(tmp, "exp1_server")
            _write_case(d, arm(up(6), "T"), arm(BT, "C"), kit)
            shutil.copy(p1, os.path.join(d, "x1tk", "vllm_server.log"))
            v, lines = readout(d, boot=a.boot)
            check("a run with that real server log and T +6 -> GO (the readout accepts v7's real log)",
                  v["verdict"] == "GO", v["invalid"] or lines[-1])
        else:
            print("  skip (no %s)" % p1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("SELFTEST", "PASS" if not fails else "FAIL: " + "; ".join(fails))
    return 0 if not fails else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?")
    ap.add_argument("--json", default="")
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--baseline", default="", help="g2c_baseline_per_output.json (default: the kit's)")
    ap.add_argument("--expect-model", default=MODEL_SUBSTR, help="CPU tests only")
    ap.add_argument("--expect-caps", default="61440,4096,81920", help="CPU tests only")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--kit-x1t", default=os.path.join(HERE, "..", "gold_rental", "kit_x1t"))
    ap.add_argument("--baseline-traces", default=os.path.join(HERE, "..", "gold_rental", "kit", "g2c_traces.jsonl"))
    ap.add_argument("--expt-out", default=os.path.join(HERE, "..", "exp_t_kaggle", "out"))
    ap.add_argument("--exp1-out", default=os.path.join(HERE, "..", "exp1_pilot_kaggle", "out"))
    a = ap.parse_args()
    if a.selftest:
        return selftest(a)
    if not a.root:
        ap.error("an output directory is required (or --selftest)")
    v, lines = readout(a.root, boot=a.boot, expect_model=a.expect_model,
                       expect_caps=tuple(int(x) for x in a.expect_caps.split(",")), baseline=a.baseline or None)
    print("\n".join(lines))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(v, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
