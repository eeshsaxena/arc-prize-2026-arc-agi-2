"""A real-subprocess mock vLLM server for the v7.3 watchdog fault-injection tests (tb_integration.md section 11), so
qwen_phase's proc.poll() and connection resets are real: v8_common.FakeServer (TB emulation) on a fixed port on
127.0.0.1, os._exit(1) on a death, every request and fault appended to --log (JSON lines; the file is closed after each
line, so a death loses nothing). CPU only.
Script: a direct stage-1 request thinks (prose, no '</think>'), so a budgeted one is forced at p0 = budget - tp and
answers TB_ANSWER; a commit (FORCE_COMMIT or '</think>' in the prompt) answers [[5, 5], [5, 5]].
  python mock_vllm_tb.py --port P --log L [--die-after-chunks N | --hang-after-chunks N | --error-after-chunks N |
                                          --reset-after-chunks N] [--chunk-delay S] [--tb-chunk K]
                                          [--exit-at-start 1 | --start-delay S]
--exit-at-start: exit with rc 3 before binding the port (a server that refuses its flags or fails its memory check);
--start-delay S: bind the port only after S s (a slow start; /health refuses connections until then).
"""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v8_common as C  # noqa: E402

PROSE = "Let me compare the examples once more and look at what moves where. "
THINK = PROSE * 120  # ~1,800 tokens: past any test budget


def script(server, ent):
    if ent["kind"] != "direct":
        return None
    if ent["stage"] == "commit":
        return {"text": "[[5, 5], [5, 5]]", "finish": "stop"}
    return {"text": THINK, "finish": "stop"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--log", required=True)
    for k in ("die", "hang", "error", "reset"):
        ap.add_argument(f"--{k}-after-chunks", type=int, default=0)
    ap.add_argument("--chunk-delay", type=float, default=0.02)
    ap.add_argument("--tb-chunk", type=int, default=16)
    ap.add_argument("--exit-at-start", type=int, default=0)
    ap.add_argument("--start-delay", type=float, default=0.0)
    a = ap.parse_args()
    if a.exit_at_start:
        with open(a.log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"start": time.time(), "pid": os.getpid(), "exit_at_start": True}) + "\n")
        os._exit(3)
    if a.start_delay > 0:
        time.sleep(a.start_delay)
    ch = json.load(open(C.CH))
    C.tokenizer()
    srv = C.FakeServer(ch, port=a.port, exit_on_death=True, req_log=a.log)
    srv.script = script
    srv.die_after_chunks, srv.hang_after_chunks = a.die_after_chunks, a.hang_after_chunks
    srv.error_after_chunks, srv.reset_after_chunks = a.error_after_chunks, a.reset_after_chunks
    srv.chunk_delay, srv.tb_chunk = a.chunk_delay, a.tb_chunk
    srv.note({"start": time.time(), "pid": os.getpid(), "argv": sys.argv[1:]})
    print("mock_vllm_tb up on", srv.url, flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
