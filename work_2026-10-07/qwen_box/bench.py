#!/usr/bin/env python3
"""Steady-state throughput benchmark for Qwen3.8-27B on the vLLM OpenAI server.

Keeps --concurrency long reasoning requests (real ARC eval2 prompts, xhigh effort)
in flight, then measures aggregate generated tokens/s from vLLM's own Prometheus
counters over a fixed window after warmup. Also reports MTP acceptance and KV
cache usage, and keeps a few output samples to catch garbled speculative output.
"""
import argparse, asyncio, json, random, re, time
import aiohttp


def grid_str(g):
    return "\n".join("".join(str(c) for c in row) for row in g)


def build_prompt(task, pad_chars=0):
    parts = []
    if pad_chars > 0:
        # Long-context mode: prepend realistic grid text so decode runs at ~pad_chars
        # tokens of context (grid digits tokenize ~1 char per token).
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


async def metrics(session, base):
    async with session.get(base + "/metrics") as r:
        txt = await r.text()
    out = {}
    for line in txt.splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([0-9.eE+-]+)$", line)
        if m:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
    return out


def pick(m, *names):
    for n in names:
        if n in m:
            return m[n]
    return None


async def one_request(session, args, prompt, samples, stats):
    body = {"model": args.model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": args.max_tokens, "temperature": 0.6, "top_p": 0.95, "top_k": 20,
            "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": args.effort}}
    text, reason, usage, finish = [], [], None, None
    try:
        async with session.post(args.url + "/v1/chat/completions", json=body) as r:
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
        return
    stats["finished"] += 1
    if usage:
        stats["completion_tokens"].append(usage.get("completion_tokens", 0))
        stats["prompt_tokens"].append(usage.get("prompt_tokens", 0))
    if len(samples) < 6:
        samples.append({"finish": finish, "completion_tokens": (usage or {}).get("completion_tokens"),
                        "reasoning_head": "".join(reason)[:400], "content_tail": "".join(text)[-400:]})


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", default="qwen38")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--window", type=int, default=480)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--pad-tokens", type=int, default=0)
    ap.add_argument("--out", default="bench_results.jsonl")
    args = ap.parse_args()

    tasks = list(json.load(open(args.tasks)).values())
    random.Random(0).shuffle(tasks)
    prompts = [build_prompt(t, args.pad_tokens) for t in tasks]
    samples, stats = [], {"finished": 0, "errors": 0, "completion_tokens": [], "prompt_tokens": [], "last_error": None}
    timeout = aiohttp.ClientTimeout(total=None, sock_read=3600)
    conn = aiohttp.TCPConnector(limit=args.concurrency + 8)
    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as session:
        stop = asyncio.Event()
        idx = [0]

        async def worker():
            while not stop.is_set():
                p = prompts[idx[0] % len(prompts)]
                idx[0] += 1
                await one_request(session, args, p, samples, stats)

        workers = [asyncio.create_task(worker()) for _ in range(args.concurrency)]
        await asyncio.sleep(args.warmup)
        m0, t0 = await metrics(session, args.url), time.time()
        kv_samples, run_samples = [], []
        while time.time() - t0 < args.window:
            await asyncio.sleep(30)
            m = await metrics(session, args.url)
            kv = pick(m, "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")
            rn = pick(m, "vllm:num_requests_running")
            if kv is not None:
                kv_samples.append(kv)
            if rn is not None:
                run_samples.append(rn)
        m1, t1 = await metrics(session, args.url), time.time()
        stop.set()
        for w in workers:
            w.cancel()

    gen0 = pick(m0, "vllm:generation_tokens_total")
    gen1 = pick(m1, "vllm:generation_tokens_total")
    acc = (pick(m1, "vllm:spec_decode_num_accepted_tokens_total") or 0) - (pick(m0, "vllm:spec_decode_num_accepted_tokens_total") or 0)
    drf = (pick(m1, "vllm:spec_decode_num_draft_tokens_total") or 0) - (pick(m0, "vllm:spec_decode_num_draft_tokens_total") or 0)
    res = {"tag": args.tag, "concurrency": args.concurrency, "max_tokens": args.max_tokens, "effort": args.effort,
           "window_s": round(t1 - t0, 1),
           "gen_tok_per_s": round((gen1 - gen0) / (t1 - t0), 1) if gen0 is not None and gen1 is not None else None,
           "spec_acceptance": round(acc / drf, 3) if drf else None,
           "kv_usage_mean": round(sum(kv_samples) / len(kv_samples), 3) if kv_samples else None,
           "running_mean": round(sum(run_samples) / len(run_samples), 1) if run_samples else None,
           "finished_requests": stats["finished"], "errors": stats["errors"], "last_error": stats["last_error"],
           "pad_tokens": args.pad_tokens,
           "mean_prompt_tokens": round(sum(stats["prompt_tokens"]) / len(stats["prompt_tokens"])) if stats["prompt_tokens"] else None,
           "mean_completion_tokens": round(sum(stats["completion_tokens"]) / len(stats["completion_tokens"])) if stats["completion_tokens"] else None,
           "samples": samples}
    print(json.dumps({k: v for k, v in res.items() if k != "samples"}, indent=1))
    with open(args.out, "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
