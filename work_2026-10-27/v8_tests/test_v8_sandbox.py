"""(d) Sandbox containment for v8 (arc_code_harness.run_program_ex, as qwen_phase's chains call it), CPU only.
On this Windows laptop: endless loop (wall-clock kill), exceptions (per input, later inputs still run), a program that
exits the interpreter, a C-stack overflow, a syntax error, 1 MB of output, invalid return values, the limits passed to
the driver (RLIMIT_AS 4096 MB, CPU 35 s, FSIZE 1 MB, NOFILE 64, nice 10: read back by a program from its own request
file), a fresh temp dir removed afterwards, qwen_phase.sandbox_selfcheck(), and the harness's own --sandbox-test.
POSIX-only containment (RLIMIT_AS memory bomb, SIGALRM per input, process-group kill of forked children) is SKIPPED
here: on Kaggle the v8 SANDBOX_CHECK line ("6 GB allocation refused True") and EXP-1's --sandbox-test cover it.
Then an end-to-end harness R run whose program overwrites and deletes /kaggle/working/submission.json's stand-in
while it is evaluated: the final submission is rebuilt from NVARC's file as read at the start, valid and merged.
Run: python v8_tests/test_v8_sandbox.py
"""
import json, os, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["ARC_SANDBOX_TOTAL_S"] = "4"
import v8_common as C  # noqa: E402
import arc_code_harness as H  # noqa: E402

qp8 = C.load(C.QP_V8, "qp8_sb")
POSIX = os.name == "posix"


def run(code, inputs, **kw):
    t = time.time()
    res, st = H.run_program_ex(code, inputs, **kw)
    return res, st, time.time() - t


res, st, el = run("def transform(g):\n    if g == [[1]]:\n        while True:\n            pass\n    return g\n",
                  [[[1]], [[2]]])
C.check("endless loop killed by the wall clock (Windows: no SIGALRM), no sandbox failure",
        st["kind"] == "timeout" and not res[0]["ok"] and "Timeout" in res[0]["error"] and el < H.SANDBOX_TOTAL_S + 4,
        f"{st['kind']} {el:.1f} s")
if POSIX:
    C.check("POSIX: per-input SIGALRM, the next input still runs", res[1]["ok"], res)
res, st, el = run("def transform(g):\n    if g == [[2]]:\n        raise KeyError('boom')\n    return [r[::-1] for r in g]\n",
                  [[[1, 2]], [[2]], [[3, 4]]])
C.check("exception on one input: traceback for it, the others evaluated", st["kind"] == "ok" and res[0]["grid"] == [[2, 1]]
        and "KeyError" in res[1]["error"] and "program.py" in res[1]["error"] and res[2]["grid"] == [[4, 3]], res)
res, st, el = run("import os\ndef transform(g):\n    if g == [[2]]:\n        os._exit(7)\n    return g\n", [[[1]], [[2]], [[3]]])
C.check("os._exit inside transform -> program_crash, earlier inputs kept", st["kind"] == "program_crash" and res[0]["ok"]
        and not res[1]["ok"] and not res[2]["ok"], (st, res))
res, st, el = run("import sys\nsys.setrecursionlimit(10 ** 7)\ndef f(n):\n    return f(n + 1) + 1\n"
                  "def transform(g):\n    return [[f(0)]]\n", [[[1]]])
C.check("C-stack overflow (recursion limit lifted) -> program crash / error, never a sandbox failure",
        st["kind"] in ("program_crash", "ok", "timeout") and not res[0]["ok"], (st["kind"], str(res[0]["error"])[:80]))
res, st, el = run("def transform(g)\n    return g\n", [[[1]], [[2]]])
C.check("syntax error -> load_error on every input", st["kind"] == "load_error" and all("SyntaxError" in r["error"] for r in res))
res, st, el = run("import sys, os\ndef transform(g):\n    print('x' * 2 ** 20)\n    sys.stderr.write('y' * 2 ** 20)\n"
                  "    os.write(1, b'z' * 100000)\n    return g\n", [[[5]]])
C.check("1 MB stdout / stderr swallowed", st["kind"] == "ok" and res[0]["grid"] == [[5]], st)
bad = {"string": "return 'abc'", "ragged": "return [[1, 2], [3]]", "too big": "return [[0] * 31] * 2",
       "value 11": "return [[11]]", "float": "return [[1.5]]", "empty": "return []", "None": "return None"}
res, st, el = run("def transform(g):\n    k = g[0][0]\n" + "".join(
    "    if k == %d:\n        %s\n" % (i, v) for i, v in enumerate(bad.values())) + "    return g\n",
    [[[i]] for i in range(len(bad))])
C.check("invalid return values rejected per input (string, ragged, >30, 11, 1.5, empty, None)",
        st["kind"] == "ok" and all(not r["ok"] for r in res), [(n, r["ok"], (r["error"] or "")[-60:]) for n, r in zip(bad, res)])
res, st, el = run("import glob, json, os\ndef transform(g):\n    r = json.load(open(glob.glob('_req_*.json')[0]))\n"
                  "    return [[int(r['mem_mb'] == 4096), int(r['cpu_s'] == 35), int(r['fsize_mb'] == 1), "
                  "int(r['nofile'] == 64), int(r['nice'] == 10)]]\n", [[[0]]])
C.check("limits handed to the driver: RLIMIT_AS 4096 MB, CPU 35 s, FSIZE 1 MB, NOFILE 64, nice 10",
        res[0]["grid"] == [[1, 1, 1, 1, 1]], res)
mark = os.path.join(tempfile.gettempdir(), "v8_sb_cwd.txt")
res, st, el = run("import os\ndef transform(g):\n    open(%r, 'w').write(os.getcwd())\n    open('junk.bin', 'wb').write(b'0' * 1000)\n"
                  "    return g\n" % mark, [[[1]]])
cwd = open(mark).read()
os.remove(mark)
C.check("each program runs in a fresh temp dir that is removed afterwards", res[0]["ok"] and "arcprog_" in cwd and not os.path.exists(cwd), cwd)
if POSIX:
    res, st, el = run("def transform(g):\n    x = bytearray(6 * 2 ** 30)\n    return g\n", [[[1]]])
    C.check("POSIX: 6 GB allocation -> MemoryError (RLIMIT_AS)", (not res[0]["ok"]) and "MemoryError" in res[0]["error"], res)
else:
    print("SKIP memory bomb / SIGALRM / fork-bomb: POSIX only (Kaggle SANDBOX_CHECK line + EXP-1 --sandbox-test)")

import io, contextlib  # noqa: E401,E402
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ok = qp8.sandbox_selfcheck(H)
C.check("qwen_phase.sandbox_selfcheck() passes here and logs one SANDBOX_CHECK OK line",
        ok and buf.getvalue().count("SANDBOX_CHECK OK") == 1, buf.getvalue().strip())
# not -I for the parent: on this laptop numpy lives in the user site, which the sandbox reaches through the
# harness probe's extra-path fallback only when the parent can import numpy (on Kaggle it is in the venv)
r = subprocess.run([sys.executable, C.HARNESS_SRC, "--sandbox-test"], capture_output=True, text=True, timeout=600,
                   cwd=tempfile.gettempdir(), env=dict(os.environ, ARC_SANDBOX_TOTAL_S="6"))
C.check("arc_code_harness.py --sandbox-test: all required checks pass", r.returncode == 0 and "ALL REQUIRED CHECKS PASS" in r.stdout,
        r.stdout[-800:] + r.stderr[-300:])

# ---- end to end: a program that overwrites and then deletes the submission file while it is evaluated
ch, sol, nv, rf = C.eval2()
TASKS = {"981571dc": ch["981571dc"]}
srv = C.FakeServer(TASKS)
with tempfile.TemporaryDirectory() as td:
    subp = os.path.join(td, "submission.json")
    vandal = C.real_program_981571dc().replace(
        "def transform(grid):\n",
        "def transform(grid):\n    import os\n    p = %r\n    if os.path.exists(p):\n        open(p, 'w').write('garbage')\n"
        "        os.remove(p)\n" % subp)
    srv.script = lambda s, ent: ({"text": C.fence(vandal), "finish": "stop"} if ent["kind"] == "chain" else None)
    json.dump({"981571dc": nv["981571dc"]}, open(subp, "w"))
    json.dump(TASKS, open(td + "/tasks.json", "w"))
    C.write_dumps(td + "/dumps", ["981571dc_0"], nv, rf)
    out = C.run_main(qp8, ["--end-time", time.time() + 3600, "--submission", subp, "--tasks", td + "/tasks.json",
                           "--dumps", td + "/dumps", "--model-dir", C.TOKDIR, "--no-server", "--url", srv.url,
                           "--records", td + "/rec.jsonl", "--server-log", td + "/server.log", "--min-start", "0",
                           "--harness", "R"])
    R = [json.loads(l) for l in open(td + "/rec.jsonl")]
    ok_json = True
    try:
        sub = json.load(open(subp))
    except Exception as e:
        ok_json, sub = False, repr(e)
    C.check("program that overwrote + deleted submission.json: final file rebuilt from NVARC's copy, valid, merged",
            ok_json and sub["981571dc"][0]["attempt_1"] == sol["981571dc"][0] and R[-1]["verified"],
            [l for l in out.splitlines() if "final" in l or "chain" in l][:4])

print("RESULT", "ALL PASS" if not C.FAILS else f"FAILED: {C.FAILS}")
sys.exit(1 if C.FAILS else 0)
