#!/usr/bin/env python3
"""EXP-Q teacher-forced fidelity: how closely does a quantized server track the FP8 model on our own traces?

score:   for the first N G2c traces (FP8-generated reasoning on NVARC-failed eval2 outputs), send
         prompt_ids + the first R reasoning tokens to vLLM /v1/completions with prompt_logprobs=1 and
         max_tokens=1, and keep, for every reasoning position, the logprob of the trace token and the
         argmax token id. Token ids are built client-side with ONE tokenizer (the official FP8 one), so
         every arm scores exactly the same ids.
compare: per arm vs the reference arm (FP8): mean NLL of the trace tokens (and its delta), argmax agreement,
         and a bootstrap 90% interval over traces.

  python fidelity.py score --url http://localhost:8000 --tok /workspace/models/Qwen3.8-27B-FP8 \
      --kit /workspace/kit --traces /workspace/kit/g2c_traces.jsonl --n 16 --reason-tokens 12288 \
      --out /workspace/bench/fid_A_fp8.jsonl
  python fidelity.py compare --ref /workspace/bench/fid_A0.jsonl /workspace/bench/fid_A.jsonl /workspace/bench/fid_B.jsonl ...
(--ref = the BF16 arm if it was scored, else the FP8 arm.)

Run the scoring server WITHOUT speculative decoding and with a small token budget, because prompt logprobs
materialise [chunk, vocab] fp32 logits: e.g. --max-num-batched-tokens 2048 --max-num-seqs 4
--gpu-memory-utilization 0.88 --max-model-len 49152 --enforce-eager (kit/serve_arm.sh <ARM> fid; see QUANT_PLAN.md).
"""
import argparse, asyncio, json, math, random, sys, time


def pick_traces(path, n):
    T = [json.loads(l) for l in open(path, encoding="utf-8")]
    T = [t for t in T if t.get("stage1_text")]
    T.sort(key=lambda t: t["key"])  # deterministic, independent of file order
    return T[:n]


def build_ids(tok, build_text, tasks, trace, reason_tokens):
    tid, idx = trace["key"].rsplit("_", 1)
    prompt = tok.apply_chat_template([{"role": "user", "content": build_text(tasks[tid], int(idx))}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=True, reasoning_effort="xhigh")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    r_ids = tok(trace["stage1_text"], add_special_tokens=False)["input_ids"][:reason_tokens]
    return p_ids, r_ids


def parse_prompt_logprobs(plp, ids, start):
    """plp: vLLM prompt_logprobs list aligned with ids (entry 0 is None). Returns (lp_of_actual, argmax_id) lists
    for positions start..len(ids)-1."""
    lps, arg = [], []
    for j in range(start, len(ids)):
        e = plp[j] or {}
        act = e.get(str(ids[j])) or e.get(ids[j])
        lps.append(float(act["logprob"]) if act else float("nan"))
        best, best_lp = None, -1e30
        for k, v in e.items():
            r = v.get("rank")
            if r == 1:
                best = int(k)
                break
            if v.get("logprob", -1e30) > best_lp:
                best, best_lp = int(k), v["logprob"]
        arg.append(best if best is not None else -1)
    return lps, arg


async def score(a):
    import aiohttp
    from transformers import AutoTokenizer
    sys.path.insert(0, a.kit)
    from qwen_phase import build_text  # same prompt as the hybrid / G2c
    tok = AutoTokenizer.from_pretrained(a.tok)
    tasks = json.load(open(a.tasks))
    traces = pick_traces(a.traces, a.n)
    jobs = [(t, *build_ids(tok, build_text, tasks, t, a.reason_tokens)) for t in traces]
    print(f"[fid] {len(jobs)} traces, {sum(len(r) for _, _, r in jobs):,} scored positions", flush=True)
    sem = asyncio.Semaphore(a.concurrency)
    t_start = time.time()

    async def one(s, t, p_ids, r_ids):
        async with sem:
            ids = p_ids + r_ids
            body = {"model": a.model, "prompt": ids, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 1}
            for attempt in range(3):
                try:
                    async with s.post(a.url + "/v1/completions", json=body) as r:
                        js = await r.json(content_type=None)
                    if "choices" not in js:
                        raise RuntimeError(str(js)[:300])
                    plp = js["choices"][0].get("prompt_logprobs")
                    if not plp or len(plp) != len(ids):
                        raise RuntimeError(f"prompt_logprobs length {len(plp or [])} != {len(ids)}")
                    lps, arg = parse_prompt_logprobs(plp, ids, len(p_ids))
                    rec = {"key": t["key"], "n_prompt": len(p_ids), "n": len(r_ids), "ids": r_ids, "lp": lps, "arg": arg}
                    with open(a.out, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    nll = -sum(x for x in lps if x == x) / max(1, sum(1 for x in lps if x == x))
                    print(f"[fid] {time.time() - t_start:6.0f}s {t['key']} n={len(r_ids)} nll={nll:.4f}", flush=True)
                    return
                except Exception as e:
                    print(f"[fid] {t['key']} attempt {attempt}: {repr(e)[:200]}", flush=True)
                    await asyncio.sleep(10)

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=3600)) as s:
        await asyncio.gather(*[one(s, *j) for j in jobs])
    print("FID_SCORE_DONE", flush=True)


def load(path):
    return {r["key"]: r for r in map(json.loads, open(path, encoding="utf-8"))}


def compare(a):
    ref = load(a.ref)
    rng = random.Random(0)
    print(f"{'arm':40s} {'traces':>6} {'positions':>10} {'NLL':>8} {'dNLL':>8} {'90% CI dNLL':>18} {'argmax agree':>12} {'90% CI':>16}")
    for path in [a.ref] + a.arms:
        arm = load(path)
        keys = sorted(k for k in arm if k in ref)
        per = []  # (sum_dnll, sum_nll, n_valid, n_agree, n_pos)
        for k in keys:
            x, r = arm[k], ref[k]
            if x["ids"] != r["ids"]:
                raise SystemExit(f"{path}: token ids differ from the reference for {k} (tokenizer mismatch)")
            sd = sn = nv = ag = 0
            for lx, lr, gx, gr in zip(x["lp"], r["lp"], x["arg"], r["arg"]):
                if lx == lx and lr == lr:
                    sd += (-lx) - (-lr); sn += -lx; nv += 1
                ag += gx == gr
            per.append((sd, sn, nv, ag, len(x["arg"])))
        if not per:
            continue

        def stat(rows):
            nv = sum(p[2] for p in rows); npos = sum(p[4] for p in rows)
            return sum(p[1] for p in rows) / max(1, nv), sum(p[0] for p in rows) / max(1, nv), sum(p[3] for p in rows) / max(1, npos)
        nll, dnll, agree = stat(per)
        boots = sorted(stat([per[rng.randrange(len(per))] for _ in per]) for _ in range(1000))
        d_lo, d_hi = sorted(b[1] for b in boots)[50], sorted(b[1] for b in boots)[949]
        g_lo, g_hi = sorted(b[2] for b in boots)[50], sorted(b[2] for b in boots)[949]
        print(f"{path[-40:]:40s} {len(per):>6} {sum(p[4] for p in per):>10,} {nll:>8.4f} {dnll:>+8.4f} "
              f"[{d_lo:+.4f},{d_hi:+.4f}] {100 * agree:>11.2f}% [{100 * g_lo:.2f},{100 * g_hi:.2f}]")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--url", default="http://localhost:8000")
    s.add_argument("--model", default="qwen38")
    s.add_argument("--tok", required=True, help="tokenizer dir (use the official FP8 dir for every arm)")
    s.add_argument("--kit", default="/workspace/kit", help="dir with qwen_phase.py")
    s.add_argument("--tasks", default="/workspace/kit/arc-agi_evaluation2_challenges.json")
    s.add_argument("--traces", default="/workspace/kit/g2c_traces.jsonl")
    s.add_argument("--n", type=int, default=16)
    s.add_argument("--reason-tokens", type=int, default=12288)
    s.add_argument("--concurrency", type=int, default=2)
    s.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--ref", required=True)
    c.add_argument("arms", nargs="*")
    a = ap.parse_args()
    if a.cmd == "score":
        asyncio.run(score(a))
    else:
        compare(a)


if __name__ == "__main__":
    main()
