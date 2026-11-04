#!/usr/bin/env python3
"""EXP-Q steady-state throughput benchmark (bench.py + multi-server + llama.cpp + preemption counter).

Same workload as qwen_box/bench.py (real ARC eval2 prompts, xhigh thinking, optional padding to a long
context), but:
  * --urls takes a comma list; worker i talks to urls[i % len(urls)] (4 llama.cpp replicas = 4 urls);
  * --kind vllm | llamacpp picks the Prometheus counters (summed over all urls);
  * records vLLM preemptions, prompt tok/s, mean running streams and per-stream tok/s;
  * llama.cpp requests also send min_p=0 / repeat_penalty=1 so sampling matches vLLM's defaults.

  python bench_multi.py --kind vllm --urls http://localhost:8000 --tasks eval2.json \
      --concurrency 24 --pad-tokens 32000 --max-tokens 8192 --tag B_int4_P1 --out expq_bench.jsonl
"""
import argparse, asyncio, json, random, re, time
import aiohttp


def grid_str(g):
    return "\n".join("".join(str(c) for c in row) for row in g)


def build_prompt(task, pad_chars=0):
    parts = []
    if pad_chars > 0:
        filler, k = [], 0
        while sum(len(x) for x in filler) < pad_chars:
            p = task["train"][k % len(task["train"])]
            filler.append("Reference grid:\n" + grid_str(p["input"]) + "\n")
            k += 1
        parts += ["Background notes (ignore):"] + filler + [""]
    parts += ["Solve this ARC-AGI puzzle. Each grid is rows of digits 0-9.", ""]
    for i, p in enumerate(task["train"]):
        parts += [f"Example {i + 1} input:", grid_str(p["input"]), f"Example {i + 1} output:", grid_str(p["output"]), ""]
    parts += ["Test input:", grid_str(task["test"][0]["input"]), "",
              "Infer the transformation and give the test output grid as rows of digits, inside <grid></grid>."]
    return "\n".join(parts)


LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([0-9.eE+-]+|NaN|\+Inf|-Inf)$")


def parse_prom(txt, out):
    for line in txt.splitlines():
        if not line or line.startswith("#"):
            continue
        m = LINE.match(line.strip())
        if m:
            try:
                v = float(m.group(3))
            except ValueError:
                continue
            if v != v:  # NaN
                continue
            out[m.group(1)] = out.get(m.group(1), 0.0) + v
    return out


async def metrics(session, urls):
    out = {}
    for u in urls:
        try:
            async with session.get(u + "/metrics") as r:
                parse_prom(await r.text(), out)
        except Exception:
            pass
    return out


def pick(m, *names):
    for n in names:
        if n in m:
            return m[n]
    return None


KEYS = {
    "vllm": dict(gen=("vllm:generation_tokens_total",), prompt=("vllm:prompt_tokens_total",),
                 acc=("vllm:spec_decode_num_accepted_tokens_total",), drf=("vllm:spec_decode_num_draft_tokens_total",),
                 kv=("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"), run=("vllm:num_requests_running",),
                 wait=("vllm:num_requests_waiting",), pre=("vllm:num_preemptions_total", "vllm:num_preemptions")),
    "llamacpp": dict(gen=("llamacpp:tokens_predicted_total",), prompt=("llamacpp:prompt_tokens_total",),
                     acc=("llamacpp:spec_decode_num_accepted_tokens_total",),
                     drf=("llamacpp:spec_decode_num_draft_tokens_total",), kv=(), run=("llamacpp:requests_processing",),
                     wait=("llamacpp:requests_deferred",), pre=()),
}


async def one_request(session, args, url, prompt, samples, stats):
    body = {"model": args.model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": args.max_tokens, "temperature": args.temperature, "top_p": 0.95, "top_k": 20,
            "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": args.effort}}
    if args.kind == "llamacpp":
        body.update({"min_p": 0.0, "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0})
    text, reason, usage, finish = [], [], None, None
    try:
        async with session.post(url + "/v1/chat/completions", json=body) as r:
            if r.status != 200:
                raise RuntimeError(f"HTTP {r.status}: {(await r.text())[:200]}")
            async for raw in r.content:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices", []):
                    d = ch.get("delta") or {}
                    if d.get("content"):
                        text.append(d["content"])
                    rc = d.get("reasoning_content") or d.get("reasoning")
                    if rc:
                        reason.append(rc)
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
    except Exception as e:
        stats["errors"] += 1
        stats["last_error"] = repr(e)[:300]
        await asyncio.sleep(2)
        return
    stats["finished"] += 1
    if usage:
        stats["completion_tokens"].append(usage.get("completion_tokens", 0))
        stats["prompt_tokens"].append(usage.get("prompt_tokens", 0))
    allr = "".join(reason) + "".join(text)
    if re.search(r"!{32,}", allr):
        stats["garbage"] += 1
    if len(samples) < 6:
        samples.append({"url": url, "finish": finish, "completion_tokens": (usage or {}).get("completion_tokens"),
                        "reasoning_head": "".join(reason)[:400], "content_tail": "".join(text)[-400:]})


def delta(m0, m1, names):
    a, b = pick(m0, *names), pick(m1, *names)
    return None if a is None or b is None else b - a


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urls", default="http://localhost:8000")
    ap.add_argument("--kind", choices=["vllm", "llamacpp"], default="vllm")
    ap.add_argument("--model", default="qwen38")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--concurrency", type=int, default=24, help="total streams over all urls")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--window", type=int, default=300)
    ap.add_argument("--poll", type=int, default=15)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--pad-tokens", type=int, default=0)
    ap.add_argument("--out", default="expq_bench.jsonl")
    args = ap.parse_args()
    urls = [u.strip().rstrip("/") for u in args.urls.split(",") if u.strip()]
    K = KEYS[args.kind]

    tasks = list(json.load(open(args.tasks)).values())
    random.Random(0).shuffle(tasks)
    prompts = [build_prompt(t, args.pad_tokens) for t in tasks]
    samples = []
    stats = {"finished": 0, "errors": 0, "garbage": 0, "completion_tokens": [], "prompt_tokens": [], "last_error": None}
    timeout = aiohttp.ClientTimeout(total=None, sock_read=3600)
    conn = aiohttp.TCPConnector(limit=args.concurrency + 8 * len(urls))
    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as session:
        stop = asyncio.Event()
        idx = [0]

        async def worker(w):
            url = urls[w % len(urls)]
            while not stop.is_set():
                p = prompts[idx[0] % len(prompts)]
                idx[0] += 1
                await one_request(session, args, url, p, samples, stats)

        workers = [asyncio.create_task(worker(w)) for w in range(args.concurrency)]
        await asyncio.sleep(args.warmup)
        m0, t0 = await metrics(session, urls), time.time()
        kv_s, run_s, wait_s = [], [], []
        while time.time() - t0 < args.window:
            await asyncio.sleep(args.poll)
            m = await metrics(session, urls)
            for names, acc in ((K["kv"], kv_s), (K["run"], run_s), (K["wait"], wait_s)):
                v = pick(m, *names) if names else None
                if v is not None:
                    acc.append(v)
        m1, t1 = await metrics(session, urls), time.time()
        stop.set()
        for w in workers:
            w.cancel()

    dt = t1 - t0
    gen, prm = delta(m0, m1, K["gen"]), delta(m0, m1, K["prompt"])
    acc, drf = delta(m0, m1, K["acc"]) or 0, delta(m0, m1, K["drf"]) or 0
    pre = delta(m0, m1, K["pre"]) if K["pre"] else None
    run_mean = sum(run_s) / len(run_s) if run_s else None
    kv_div = len(urls) if args.kind == "vllm" and len(urls) > 1 else 1  # gauges are summed over urls
    res = {"tag": args.tag, "kind": args.kind, "n_urls": len(urls), "concurrency": args.concurrency,
           "max_tokens": args.max_tokens, "pad_tokens": args.pad_tokens, "effort": args.effort, "window_s": round(dt, 1),
           "gen_tok_per_s": round(gen / dt, 1) if gen is not None else None,
           "prompt_tok_per_s": round(prm / dt, 1) if prm is not None else None,
           "per_stream_tok_per_s": round(gen / dt / run_mean, 2) if gen is not None and run_mean else None,
           "spec_acceptance": round(acc / drf, 3) if drf else None,
           "kv_usage_mean": round(sum(kv_s) / len(kv_s) / kv_div, 3) if kv_s else None,
           "kv_usage_max": round(max(kv_s) / kv_div, 3) if kv_s else None,
           "running_mean": round(run_mean, 1) if run_mean is not None else None,
           "waiting_mean": round(sum(wait_s) / len(wait_s), 1) if wait_s else None,
           "preemptions": pre, "finished_requests": stats["finished"], "errors": stats["errors"],
           "garbage_requests": stats["garbage"], "last_error": stats["last_error"],
           "mean_prompt_tokens": round(sum(stats["prompt_tokens"]) / len(stats["prompt_tokens"])) if stats["prompt_tokens"] else None,
           "mean_completion_tokens": round(sum(stats["completion_tokens"]) / len(stats["completion_tokens"])) if stats["completion_tokens"] else None,
           "samples": samples}
    print(json.dumps({k: v for k, v in res.items() if k != "samples"}, indent=1))
    with open(args.out, "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
