"""A fake `vllm serve` for the X1-T-K CPU mock (test_x1tk_mock.py): the runner starts it with version 7's exact argv
and env (qwen_phase.start_server, only argv[0] swapped), so the server log carries what a real vLLM 0.27.1 prints for
those flags: the version banner, the "non-default args" dict built from the argv, the generation_config override
line, the KV size, then stat and SpecDecoding lines every 0.5 s. Requests are served by v8_common.FakeServer (real
aiohttp SSE /v1/completions with exact Qwen3.8 token counts, every request + body appended to X1TK_FAKE_REQLOG).

Scripted outcome per key (index i in g2c_targets.json) and request temperature, so that the A/B has a known answer:
  i % 4 == 0  natural, correct in both arms
  i % 4 == 1  thinks to the cap (finish 'length'); the forced commit is correct when i % 8 == 1, wrong otherwise
  i % 4 == 2  natural, correct only at temperature 1.0 (the T arm wins these 12)
  i % 4 == 3  thinks to the cap; the commit is wrong
Knobs (env): X1TK_FAKE_DELAY s before every stage-1 answer (the time-box test), X1TK_FAKE_DIE_AFTER_S (print vLLM's
fatal EngineCore line, then os._exit(1): the engine-death test). CPU only, 127.0.0.1 only.
"""
import json, os, sys, threading, time

V8 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "v8_tests")
sys.path.insert(0, V8)
import v8_common as C  # noqa: E402

KIT = os.environ.get("X1TK_FAKE_KIT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gold_rental",
                                                      "kit_x1t")
FLAGS = {"--served-model-name": ("served_model_name", lambda v: [v]), "--tensor-parallel-size": ("tensor_parallel_size", int),
         "--kv-cache-dtype": ("kv_cache_dtype", str), "--attention-backend": ("attention_backend", str),
         "--max-model-len": ("max_model_len", int), "--max-num-seqs": ("max_num_seqs", int),
         "--gpu-memory-utilization": ("gpu_memory_utilization", float), "--reasoning-parser": ("reasoning_parser", str),
         "--port": ("port", int), "--speculative-config": ("speculative_config", json.loads),
         "--reasoning-config": ("reasoning_config", json.loads), "--max-num-batched-tokens": ("max_num_batched_tokens", int),
         "--mamba-cache-mode": ("mamba_cache_mode", str)}
SWITCHES = {"--language-model-only": "language_model_only", "--enable-prefix-caching": "enable_prefix_caching",
            "--no-async-scheduling": "async_scheduling"}


def parse_argv(argv):
    assert argv[0] == "serve", argv
    nda = {"model_tag": argv[1], "model": argv[1]}
    i = 2
    while i < len(argv):
        f = argv[i]
        if f in SWITCHES:
            nda[SWITCHES[f]] = f != "--no-async-scheduling"
            i += 1
        else:
            k, conv = FLAGS[f]
            nda[k] = conv(argv[i + 1])
            i += 2
    port = nda.pop("port", 8000)
    if port != 8000:  # vLLM lists only non-default values
        nda["port"] = port
    return nda, port


def say(level, where, msg, who="APIServer pid=4242"):
    print("(%s) %s %s [%s] %s" % (who, level, time.strftime("%m-%d %H:%M:%S"), where, msg), flush=True)


def main():
    nda, port = parse_argv(sys.argv[1:])
    say("INFO", "api_utils.py:345", " fake vLLM banner  version 0.27.1")
    say("INFO", "api_utils.py:273", "non-default args: %r" % (nda,))
    say("WARNING", "import_utils.py:408", "Traceback (most recent call last):", "EngineCore pid=4243")
    say("INFO", "kv_cache_utils.py:2235", "GPU KV cache size: 1,219,399 tokens", "EngineCore pid=4243")
    say("WARNING", "model.py:1637", "Default vLLM sampling parameters have been overridden by the model's "
        "`generation_config.json`: `{'temperature': 1.0, 'top_k': 20, 'top_p': 0.95}`. If this is not intended, please "
        "relaunch vLLM instance with `--generation-config vllm`.")
    ch = json.load(open(os.path.join(KIT, "arc-agi_evaluation2_challenges.json")))
    sol = json.load(open(os.path.join(KIT, "arc-agi_evaluation2_solutions.json")))
    keys = json.load(open(os.path.join(KIT, "g2c_targets.json")))
    idx = {k: i for i, k in enumerate(keys)}
    delay = float(os.environ.get("X1TK_FAKE_DELAY") or 0)
    die = float(os.environ.get("X1TK_FAKE_DIE_AFTER_S") or 0)
    C.tokenizer()

    def answer(key, good):
        t, i = key.rsplit("_", 1)
        return C.jgrid(sol[t][int(i)]) if good else "[[1, 2], [3, 4]]"

    def script(server, ent):
        if ent["kind"] != "direct" or ent["id"] not in idx:
            return None
        i, temp = idx[ent["id"]], ent["body"].get("temperature")
        if ent["stage"] == "commit":
            return {"text": answer(ent["id"], i % 8 == 1), "finish": "stop"}
        item = {}
        if i % 4 == 0:
            item = {"text": "Compared the examples.\n</think>\n\n" + answer(ent["id"], True), "finish": "stop"}
        elif i % 4 == 2:
            item = {"text": "Compared the examples.\n</think>\n\n" + answer(ent["id"], temp == 1.0), "finish": "stop"}
        else:
            item = {"length": True}
        if delay:
            item["delay"] = delay
        return item

    srv = C.FakeServer(ch, port=port, req_log=os.environ.get("X1TK_FAKE_REQLOG"))
    srv.script = script
    t0 = time.time()

    def stats():
        while True:
            time.sleep(0.5)
            if die and time.time() - t0 > die:
                say("ERROR", "core.py:1000", "EngineCore encountered a fatal error.", "EngineCore pid=4243")
                os._exit(1)
            say("INFO", "loggers.py:310", "Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: "
                "380.0 tokens/s, Running: %d reqs, Waiting: 0 reqs, GPU KV cache usage: 10.0%%, Prefix cache hit rate: 0.0%%"
                % srv.inflight)
            say("INFO", "metrics.py:120", "SpecDecoding metrics: Mean acceptance length: 2.53, Accepted throughput: 52.80 "
                "tokens/s, Drafted throughput: 52.80 tokens/s")
    threading.Thread(target=stats, daemon=True).start()
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
