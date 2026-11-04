#!/usr/bin/env python3
"""EXP-P: version 7's Qwen workload (stage 1 thinking to a cap, then a forced commit = prompt + trace + FORCE_COMMIT)
at full load, to measure what prefix caching saves on the forced commit's re-prefill.

Every one of --concurrency workers loops over eval2 test outputs (one fixed shuffled order, shared, so every arm sees
the same prompts in the same order). A stage-1 request runs to --cap tokens; if it ends on length, a stage-2 request
sends prompt + text + FORCE_COMMIT with --answer-cap tokens, exactly as qwen_phase.Runner.commit. After --warmup s,
the server's Prometheus counters are read at the start and end of a --window s window.

  python bench_pc.py --model-dir M --tasks eval2.json --tag ON --out bench_pc.jsonl
"""
import argparse, asyncio, json, random, re, sys, time
import aiohttp

sys.path.insert(0, "/kaggle/working/kit")
from qwen_phase import build_text, FORCE_COMMIT  # noqa: E402  version 7's prompt and commit text

COUNTERS = ["vllm:generation_tokens_total", "vllm:prompt_tokens_total", "vllm:prefix_cache_hits_total",
            "vllm:prefix_cache_queries_total", "vllm:num_preemptions_total"]


async def metrics(s, url):
    async with s.get(url + "/metrics") as r:
        txt = await r.text()
    out = {}
    for c in COUNTERS:
        out[c] = sum(float(m.group(1)) for m in re.finditer(r"^" + re.escape(c) + r"\{[^}]*\} ([0-9.e+]+)$", txt, re.M))
    for g in ("vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc"):
        m = re.search(r"^" + re.escape(g) + r"\{[^}]*\} ([0-9.e+]+)$", txt, re.M)
        out[g] = float(m.group(1)) if m else None
    return out


async def complete(s, url, prompt, max_tokens):
    body = {"model": "qwen38", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.6, "top_p": 0.95,
            "top_k": 20, "skip_special_tokens": False}
    async with s.post(url + "/v1/completions", json=body) as r:
        js = await r.json()
    if "choices" not in js:
        raise RuntimeError(str(js)[:300])
    u = js.get("usage") or {}
    return (js["choices"][0]["text"], js["choices"][0].get("finish_reason"), u.get("completion_tokens", 0),
            u.get("prompt_tokens", 0), (u.get("prompt_tokens_details") or {}).get("cached_tokens"))


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--cap", type=int, default=12288)
    ap.add_argument("--answer-cap", type=int, default=2048)
    ap.add_argument("--warmup", type=float, default=600)
    ap.add_argument("--window", type=float, default=1500)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="bench_pc.jsonl")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    tasks = json.load(open(a.tasks))
    keys = [(t, i) for t in sorted(tasks) for i in range(len(tasks[t]["test"]))]
    random.Random(2026).shuffle(keys)
    nxt = iter(keys * 10)
    done = []  # (t_end, kind, gen, prompt, cached)
    t0 = time.time()
    t_end = t0 + a.warmup + a.window

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=3600),
                                     connector=aiohttp.TCPConnector(limit=a.concurrency + 8)) as s:
        async def worker():
            while time.time() < t_end:
                tid, idx = next(nxt)
                prompt = tok.apply_chat_template([{"role": "user", "content": build_text(tasks[tid], idx)}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=True, reasoning_effort="xhigh")
                try:
                    text, fin, n1, p1, c1 = await complete(s, a.url, prompt, a.cap)
                    done.append((time.time(), "stage1", n1, p1, c1 or 0))
                    if fin == "length":
                        tail = text if "</think>" in text else text + FORCE_COMMIT
                        _, _, n2, p2, c2 = await complete(s, a.url, prompt + tail, a.answer_cap)
                        done.append((time.time(), "stage2", n2, p2, c2 or 0))
                    done.append((time.time(), "output", 0, 0, 0))
                except Exception as e:
                    done.append((time.time(), "error", 0, 0, 0))
                    print("[bench_pc] error", repr(e)[:200], flush=True)

        tasks_ = [asyncio.create_task(worker()) for _ in range(a.concurrency)]
        await asyncio.sleep(a.warmup)
        m0, w0 = await metrics(s, a.url), time.time()
        samples = []
        while time.time() < t_end:
            await asyncio.sleep(30)
            samples.append(await metrics(s, a.url))
        m1, w1 = await metrics(s, a.url), time.time()
        for t in tasks_:
            t.cancel()
        await asyncio.gather(*tasks_, return_exceptions=True)

    dt = w1 - w0
    win = [d for d in done if w0 <= d[0] <= w1]
    st2 = [d for d in win if d[1] == "stage2"]
    rec = {"tag": a.tag, "cap": a.cap, "answer_cap": a.answer_cap, "concurrency": a.concurrency, "window_s": round(dt, 1),
           "gen_tok_s": round((m1[COUNTERS[0]] - m0[COUNTERS[0]]) / dt, 1),
           "prompt_tok_s": round((m1[COUNTERS[1]] - m0[COUNTERS[1]]) / dt, 1),
           "prefix_hit": round((m1[COUNTERS[2]] - m0[COUNTERS[2]]) / max(1.0, m1[COUNTERS[3]] - m0[COUNTERS[3]]), 3),
           "preemptions": m1[COUNTERS[4]] - m0[COUNTERS[4]],
           "outputs_per_h": round(3600 * sum(d[1] == "output" for d in win) / dt, 1),
           "stage1_done": sum(d[1] == "stage1" for d in win), "stage2_done": len(st2),
           "stage2_cached_frac": round(sum(d[4] for d in st2) / max(1, sum(d[3] for d in st2)), 3),
           "errors": sum(d[1] == "error" for d in done),
           "running_mean": round(sum(x["vllm:num_requests_running"] or 0 for x in samples) / max(1, len(samples)), 1),
           "waiting_mean": round(sum(x["vllm:num_requests_waiting"] or 0 for x in samples) / max(1, len(samples)), 1)}
    print("[bench_pc]", json.dumps(rec), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
