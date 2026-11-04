#!/usr/bin/env python3
"""G-TB1 on the rented RTX PRO 6000 Blackwell 96 GB (TP1; FORGE_PLAN section 3): does the in-stream forced commit
(TB) work on the real engine? Server = version 7's flags at TP1 exactly as gold_rental/kit/run_exp1.sh (fp8 KV,
TRITON_ATTN, max-model-len 81920, 24 seqs, MTP k=2, gpu-mem 0.92, reasoning-parser qwen3, language-model-only),
async scheduling on (vLLM's default; nothing here turns it off). Workload: the 48 G2c outputs (g2c_keys.json, made by
make_kit.py from gold_rental/kit/g2c_traces.jsonl; tasks ev2_ch.json), prompts built with qwen_phase.build_text + the
chat template (xhigh), as bench_tb.py; thinking budget 4,096, answer 2,048, 24 concurrent, one fixed order.
Arms, each on its own server start (order A, B, D, C):
  A  two-stage, no budget: version 7's commit (stage 1 to 4,096; on length, prompt + trace + FORCE_COMMIT, 2,048).
     Stock v0.27.1 holder.
  B  TB phrase: thinking_token_budget 4,096, max_tokens 4,096 + 20 + 2,048, --reasoning-config end = TB_PHRASE,
     patched holder.
  D  B with --num-gpu-blocks-override set so the pool holds ~3x 81,920 tokens (about 245K against a ~340K peak
     demand), so the server preempts (and re-adds) running requests.
  C  TB '</think>' only (end = '</think>'), patched holder. Last; skipped when the run is late (--late-min).
A and B first run a decode-only probe (run_probe, --probe-tokens): the gate's B / A pure-decode rate is read there,
because A's workload re-prefills after every 4,096-token stage 1 and leaves almost no pure-decode log row.
The patched holder goes in only after bench_tb.install_tb_patch's sha check (venv file == v0.27.1), and the original
is restored after the TB arms and in a finally. If the venv file is not v0.27.1's at the start, no arm runs (the TB
arms could not be installed, so the gate cannot pass). Every request asks for return_token_ids: placement is checked
on ids.
Out (--out-dir): tb1_records.jsonl (one line per output), tb1_arms.jsonl (one per arm + a '_patch' line),
server_<arm>.log. tb1_score.py prints the gate.
  /workspace/venv/bin/python -I tb1_bench.py --out-dir /workspace/bench_tb1
"""
import argparse, asyncio, importlib.util, json, os, random, re, signal, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # python -I does not add the script's directory
from qwen_phase import build_text, FORCE_COMMIT, parse_grid  # noqa: E402  version 7's prompt, commit text, parser
from bench_tb import (UPSTREAM_SHA, Ids, _holder_path, _sha, classify_tb, complete, install_tb_patch,  # noqa: E402
                      metrics, restore_tb_patch, tb_server_args)
import aiohttp  # noqa: E402

ARMS = {"A": {"tb": False, "end": None, "override": False},
        "B": {"tb": True, "end": "phrase", "override": False},
        "D": {"tb": True, "end": "phrase", "override": True},
        "C": {"tb": True, "end": "think", "override": False}}
ENV = dict(VLLM_ATTENTION_BACKEND="TRITON_ATTN", VLLM_USE_FLASHINFER_SAMPLER="0",
           PYTORCH_ALLOC_CONF="expandable_segments:True", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1",
           VLLM_USE_V2_MODEL_RUNNER="0")  # thinking_token_budget is V1-only; Qwen3.8 (hybrid) is on V1 anyway
CONC = re.compile(r"Maximum concurrency for ([0-9,]+) tokens per request: ([0-9.]+)x")
KVSZ = re.compile(r"GPU KV cache size: ([0-9,]+) tokens")
OVR = re.compile(r"Overriding num_gpu_blocks=(\d+) with num_gpu_blocks_override=(\d+)")
ERR = re.compile(r"Traceback|EngineDeadError|\bERROR\b")
T0 = time.time()


def log(*a):
    print(time.strftime("%H:%M:%S"), f"[tb1 +{(time.time() - T0) / 60:.1f}m]", *a, flush=True)


def server_cmd(a, arm, n_blocks):
    spec = {"method": "mtp", "num_speculative_tokens": 2, "attention_backend": "TRITON_ATTN"}
    cmd = [a.vllm, "serve", a.model_dir, "--served-model-name", "qwen38", "--tensor-parallel-size", "1",
           "--kv-cache-dtype", "fp8", "--attention-backend", "TRITON_ATTN", "--max-model-len", "81920",
           "--max-num-seqs", str(a.concurrency), "--gpu-memory-utilization", str(a.gpu_mem), "--reasoning-parser",
           "qwen3", "--port", str(a.port), "--language-model-only", "--speculative-config", json.dumps(spec)]
    if ARMS[arm]["tb"]:
        cmd += tb_server_args(ARMS[arm]["end"])
    if n_blocks:
        cmd += ["--num-gpu-blocks-override", str(n_blocks)]
    return cmd


def start_server(a, arm, n_blocks, logf):
    env = dict(os.environ, **ENV)
    env.pop("PYTHONPATH", None)
    cmd = server_cmd(a, arm, n_blocks)
    log(f"arm {arm}: serve", " ".join(c if " " not in c else repr(c) for c in cmd[3:])[:400])
    p = subprocess.Popen(cmd, stdout=open(logf, "w"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
    t = time.time()
    while time.time() - t < a.start_timeout and p.poll() is None:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=5)
            return p, round(time.time() - t, 1)
        except Exception:
            time.sleep(5)
    return p, None


def stop_server(p):
    if p is None:
        return
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=90)
    except Exception:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            pass
    time.sleep(10)


def log_facts(logf):
    txt = open(logf, errors="replace").read()
    conc = CONC.findall(txt)
    ovr = OVR.findall(txt)
    kv = KVSZ.findall(txt)
    return {"conc": float(conc[-1][1]) if conc else None, "kv_tokens_line": kv[-1] if kv else None,
            "profiled_blocks": int(ovr[-1][0]) if ovr else None,
            "engine_error_lines": sum(1 for line in txt.splitlines() if ERR.search(line))}


def tail(logf, n=25):
    try:
        L = open(logf, errors="replace").readlines()
        return "".join([x for x in L if ERR.search(x)][:20] + ["....\n"] + L[-n:])
    except Exception:
        return ""


async def run_workload(a, arm, items, I, sols):
    url = f"http://127.0.0.1:{a.port}"
    q = asyncio.Queue()
    for it in items:
        q.put_nowait(it)
    recs = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=1800),
                                     connector=aiohttp.TCPConnector(limit=a.concurrency + 8)) as s:
        m0, t0 = await metrics(s, url), time.time()

        async def worker():
            while True:
                try:
                    key, prompt = q.get_nowait()
                except asyncio.QueueEmpty:
                    return
                rec = {"arm": arm, "key": key, "t0": round(time.time() - t0, 1)}
                try:
                    if not ARMS[arm]["tb"]:  # version 7: stage 1, then the re-prefilled forced commit
                        text, fin, n1, ids1, _ = await complete(s, url, prompt, a.budget)
                        rec.update(finish1=fin, n1=n1, mode="natural")
                        ids2 = []
                        if fin == "length":
                            rec["mode"] = "continued" if "</think>" in text else "forced"
                            tail_ = text if "</think>" in text else text + FORCE_COMMIT
                            text2, _, n2, ids2, _ = await complete(s, url, prompt + tail_, a.answer_cap)
                            rec["n2"] = n2
                            text = tail_ + text2
                        elif "</think>" not in text:
                            rec["mode"] = "no_end"
                        answer = text.rsplit("</think>", 1)[-1] if "</think>" in text else ""
                        rec.update(stray4=I.stray_grams(ids1) + I.stray_grams(ids2), parsed=parse_grid(answer) is not None,
                                   garbage="!" * 32 in text or (rec["mode"] != "natural" and not answer.strip()))
                    else:
                        text, fin, n1, ids, pids = await complete(s, url, prompt, a.budget + len(I.end) + a.answer_cap,
                                                                  budget=a.budget)
                        rec.update(finish1=fin, n1=n1, n_ids=len(ids), tp=I.thinking_in_prompt(pids or []))
                        rec.update(classify_tb(ids, text, a.budget, rec["tp"], I))
                    tid, idx = key.rsplit("_", 1)
                    g = parse_grid(text.rsplit("</think>", 1)[-1]) if "</think>" in text else None
                    sol = (sols.get(tid) or [None] * (int(idx) + 1))[int(idx)] if sols else None
                    rec["correct"] = g is not None and sol is not None and g == sol
                except Exception as e:
                    rec["error"] = repr(e)[:300]
                rec["t1"] = round(time.time() - t0, 1)
                recs.append(rec)

        ws = [asyncio.create_task(worker()) for _ in range(a.concurrency)]
        timed_out = False
        try:
            await asyncio.wait_for(asyncio.gather(*ws), timeout=a.arm_timeout)
        except asyncio.TimeoutError:
            timed_out = True
        wall = time.time() - t0
        m1 = await metrics(s, url)
    c = ["vllm:generation_tokens_total", "vllm:prompt_tokens_total", "vllm:num_preemptions_total"]
    return recs, {"wall_s": round(wall, 1), "timeout": timed_out, "outputs": sum(1 for r in recs if "error" not in r),
                  "errors_client": sum(1 for r in recs if "error" in r), "gen_tokens": m1[c[0]] - m0[c[0]],
                  "prompt_tokens": m1[c[1]] - m0[c[1]], "preemptions": m1[c[2]] - m0[c[2]],
                  "gen_tok_s": round((m1[c[0]] - m0[c[0]]) / max(1.0, wall), 1)}


async def run_probe(a, arm, items):
    """Criterion 4 of the gate (tb1_score.py): the same decode-only load on A and B, right after the server comes up and
    before the workload. The first --concurrency prompts, --probe-tokens each with ignore_eos, so every request decodes
    exactly that many tokens and both arms do the same token work at full concurrency. B's requests carry a
    thinking_token_budget twice that long: B pays the output-token tracking on every step and nothing is forced. The
    workload cannot give A's rate: its re-prefill after every 4,096-token stage 1 books prompt tokens in nearly every
    10 s row (0-1 pure-decode rows per arm in a timeline model at the rental's rates; 7-14 in this probe)."""
    url = f"http://127.0.0.1:{a.port}"
    out = {"probe_t0": time.strftime("%H:%M:%S"), "probe_tokens": a.probe_tokens, "probe_timeout": False}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=1800),
                                     connector=aiohttp.TCPConnector(limit=a.concurrency + 8)) as s:
        m0, t0 = await metrics(s, url), time.time()

        async def one(prompt):
            body = {"model": "qwen38", "prompt": prompt, "max_tokens": a.probe_tokens, "temperature": 0.6, "top_p": 0.95,
                    "top_k": 20, "skip_special_tokens": False, "ignore_eos": True}
            if ARMS[arm]["tb"]:
                body["thinking_token_budget"] = 2 * a.probe_tokens
            async with s.post(url + "/v1/completions", json=body) as r:
                js = await r.json()
            if "choices" not in js:
                raise RuntimeError(str(js)[:300])
            return (js.get("usage") or {}).get("completion_tokens", 0)

        try:
            res = await asyncio.wait_for(asyncio.gather(*[one(p) for _, p in items[:a.concurrency]],
                                                        return_exceptions=True), timeout=a.arm_timeout)
        except asyncio.TimeoutError:
            res, out["probe_timeout"] = [], True
        wall = time.time() - t0
        m1 = await metrics(s, url)
    out["probe_t1"] = time.strftime("%H:%M:%S")
    errs = [r for r in res if isinstance(r, BaseException)]
    g = "vllm:generation_tokens_total"
    out.update(probe_wall_s=round(wall, 1), probe_outputs=len(res) - len(errs), probe_errors=len(errs),
               probe_gen_tok_s=round((m1[g] - m0[g]) / max(1.0, wall), 1))
    if errs:
        out["probe_error"] = repr(errs[0])[:300]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/workspace/bench_tb1")
    ap.add_argument("--model-dir", default="/workspace/models/Qwen3.8-27B-FP8")
    ap.add_argument("--vllm", default="/workspace/venv/bin/vllm")
    ap.add_argument("--keys", default=os.path.join(HERE, "g2c_keys.json"))
    ap.add_argument("--tasks", default=os.path.join(HERE, "ev2_ch.json"))
    ap.add_argument("--solutions", default=os.path.join(HERE, "ev2_sol.json"))
    ap.add_argument("--patched", default=os.path.join(HERE, "thinking_budget_state_patched.py"))
    ap.add_argument("--arms", default="A,B,D,C")
    ap.add_argument("--budget", type=int, default=4096)
    ap.add_argument("--answer-cap", type=int, default=2048)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--d-blocks", type=int, default=180, help="first --num-gpu-blocks-override for D (~3x at ~60 "
                    "blocks per 81,920-token request); one retry rescales it from the logged concurrency")
    ap.add_argument("--d-conc", default="1.8,4.2", help="accepted 'Maximum concurrency' range for D")
    ap.add_argument("--start-timeout", type=float, default=900)
    ap.add_argument("--arm-timeout", type=float, default=1200)
    ap.add_argument("--probe-tokens", type=int, default=10240, help="decode-only probe length (arms in --probe-arms)")
    ap.add_argument("--probe-arms", default="A,B")
    ap.add_argument("--late-min", type=float, default=45, help="skip C if this many minutes have passed before it "
                    "(36 before the A/B probes added about 9 min)")
    ap.add_argument("--hard-min", type=float, default=50, help="skip any arm not started by then")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rec_path, arm_path = os.path.join(a.out_dir, "tb1_records.jsonl"), os.path.join(a.out_dir, "tb1_arms.jsonl")
    for pth in (rec_path, arm_path):
        if os.path.exists(pth):
            os.replace(pth, pth + f".prev{int(time.time())}")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    tasks = json.load(open(a.tasks))
    sols = json.load(open(a.solutions)) if os.path.exists(a.solutions) else {}
    keys = json.load(open(a.keys))
    assert len(keys) == 48 and all(k.rsplit("_", 1)[0] in tasks for k in keys), "g2c_keys.json / ev2_ch.json mismatch"
    keys = sorted(keys)
    random.Random(2026).shuffle(keys)  # one fixed order for every arm, prompt lengths mixed across the 24 slots
    items = []
    for k in keys:
        tid, idx = k.rsplit("_", 1)
        items.append((k, tok.apply_chat_template([{"role": "user", "content": build_text(tasks[tid], int(idx))}],
                                                 tokenize=False, add_generation_prompt=True, enable_thinking=True,
                                                 reasoning_effort="xhigh")))
    sp = os.path.dirname(os.path.dirname(importlib.util.find_spec("vllm").origin))
    holder = _holder_path(sp)
    patch = {"arm": "_patch", "site_packages": sp, "patched_src_sha": _sha(a.patched), "start_sha": _sha(holder)}
    restore_tb_patch(sp)  # a crashed earlier run may have left the patched file in place
    patch["stock_at_start"] = _sha(holder) == UPSTREAM_SHA
    log(f"holder {holder}: sha {_sha(holder)[:16]}... stock={patch['stock_at_start']}; patched src "
        f"{patch['patched_src_sha'][:16]}...")
    arms = [x for x in a.arms.split(",") if x]
    if not patch["stock_at_start"] and any(ARMS[x]["tb"] for x in arms):
        # install_tb_patch would refuse, so every TB arm would be skipped and the gate cannot pass: spend nothing
        log("HOLDER_NOT_V0271: the venv's thinking_budget_state.py is not v0.27.1's; no arm run")
        arms = []
    installed = False
    try:
        for arm in arms:
            el = (time.time() - T0) / 60
            if el > a.hard_min or (arm == "C" and el > a.late_min):
                log(f"arm {arm}: SKIPPED (late, {el:.0f} min)")
                with open(arm_path, "a") as f:
                    f.write(json.dumps({"arm": arm, "skipped": True, "elapsed_min": round(el, 1)}) + "\n")
                continue
            if ARMS[arm]["tb"] and not installed:
                installed = install_tb_patch(sp, a.patched)
                patch.update(installed=installed, installed_sha=_sha(holder))
                log(f"install_tb_patch: {installed}; holder sha now {_sha(holder)[:16]}...")
                if not installed:
                    log("TB_PATCH_NOT_INSTALLED: venv holder is not v0.27.1's; TB arms skipped")
            if ARMS[arm]["tb"] and not installed:
                with open(arm_path, "a") as f:
                    f.write(json.dumps({"arm": arm, "skipped": True, "reason": "patch not installed"}) + "\n")
                continue
            if not ARMS[arm]["tb"] and _sha(holder) != UPSTREAM_SHA:
                restore_tb_patch(sp)
            I = Ids(tok, ARMS[arm]["end"])
            n_blocks = a.d_blocks if ARMS[arm]["override"] else 0
            logf = os.path.join(a.out_dir, f"server_{arm}.log")
            summ = {"arm": arm, "holder_sha": _sha(holder)[:16], "n_end": len(I.end), "n_blocks": n_blocks}
            for attempt in range(2):
                p, up_s = start_server(a, arm, n_blocks, logf)
                facts = log_facts(logf)
                if ARMS[arm]["override"]:
                    lo, hi = map(float, a.d_conc.split(","))
                    if up_s is None and attempt == 0:
                        log(f"arm D: server not up with {n_blocks} blocks; retrying with {2 * n_blocks}", tail(logf, 8))
                        stop_server(p)
                        n_blocks *= 2
                        continue
                    if up_s is not None and facts["conc"] and not lo <= facts["conc"] <= hi and attempt == 0:
                        nb = max(1, round(n_blocks * 3.0 / facts["conc"]))
                        log(f"arm D: concurrency {facts['conc']}x with {n_blocks} blocks; restarting with {nb}")
                        stop_server(p)
                        n_blocks = nb
                        continue
                break
            summ.update(server_up_s=up_s, n_blocks=n_blocks, **facts)
            if up_s is None:
                log(f"arm {arm}: SERVER_FAILED", tail(logf))
                summ.update(server_failed=True, alive=False)
            else:
                log(f"arm {arm}: server up in {up_s:.0f} s; KV {facts['kv_tokens_line']} tokens / max concurrency "
                    f"{facts['conc']}x" + (f"; profiled blocks {facts['profiled_blocks']} -> {n_blocks}"
                                           if ARMS[arm]["override"] else ""))
                if arm in a.probe_arms.split(","):
                    pr = asyncio.run(run_probe(a, arm, items))
                    summ.update(pr)
                    log(f"arm {arm}: probe {pr['probe_outputs']}/{a.concurrency} x {a.probe_tokens} tokens "
                        f"{pr['probe_t0']}-{pr['probe_t1']} ({pr['probe_wall_s']:.0f} s), gen {pr['probe_gen_tok_s']} "
                        f"tok/s, errors {pr['probe_errors']}, timeout {pr['probe_timeout']}")
                recs, w = asyncio.run(run_workload(a, arm, items, I, sols))
                with open(rec_path, "a") as f:
                    for r in recs:
                        f.write(json.dumps(r) + "\n")
                summ.update(w, alive=p.poll() is None, **{"engine_error_lines": log_facts(logf)["engine_error_lines"]})
                forced = [r for r in recs if r.get("mode") == "forced"]
                log(f"arm {arm}: {w['outputs']}/48 outputs in {w['wall_s']:.0f} s, gen {w['gen_tok_s']} tok/s, "
                    f"preemptions {w['preemptions']:.0f}, client errors {w['errors_client']}, forced {len(forced)}"
                    + (f", exact {sum(1 for r in forced if r.get('exact'))}" if ARMS[arm]["tb"] else "")
                    + f", parsed {sum(1 for r in recs if r.get('parsed'))}, engine error lines "
                    f"{summ['engine_error_lines']}, alive {summ['alive']}")
            stop_server(p)
            with open(arm_path, "a") as f:
                f.write(json.dumps(summ) + "\n")
    finally:
        patch["restored"] = restore_tb_patch(sp)
        patch["end_sha"] = _sha(holder)
        with open(arm_path, "a") as f:
            f.write(json.dumps(patch) + "\n")
        log(f"holder restored: {patch['restored']} (sha {patch['end_sha'][:16]}..., v0.27.1 = {UPSTREAM_SHA[:16]}...)")
    log("TB1_BENCH_DONE")


if __name__ == "__main__":
    main()
