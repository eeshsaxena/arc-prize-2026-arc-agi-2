"""Run every v8 test and every pre-existing offline suite, one after the other (CPU only), and summarise.

  python v8_tests/run_all_v8.py [--only v8|old] [--log-dir DIR]

v8 (work_2026-10-27/v8_tests): (a) test_v8_off_identical, (b) test_v8_harness_e2e, (c) test_v8_deadline,
(d) test_v8_sandbox, (f) test_v8_build, test_v8_plan, test_v8_readout, (g) test_v8a_e2e, (h) test_v71_fp8,
(i) test_route_order, (j) test_v73_logging (v7.3 --route-order r1 and the commit timing log), (k)
test_v73_readout_off (the readout's harness-off G-C mode, self-checked on version 7's commit) and (l)
test_v73_inline (v7.3 --inline-commit: TB classification, guard, fallbacks, sweep, the sha-checked holder install and
the engine-death watchdog's fault injection with real mock subprocesses) and (m) test_v73_rehearsal (the v7.3 real-engine
rehearsal kit gold_rental/kit_v73: the kit staging, the readout's TB checks, and a CPU dry run of the three rehearsal
runs against the mock vLLM TB server) and (n) test_qwen_temp (v7.4 T: build_hybrid.py QWEN_TEMP, the temperature patched
into the embedded qwen_phase.py: unset == the prebuilt notebooks, set == only the temperature + one log line, bad values
refused, and every request at 1.0 against the fake server with TB off and on) and (o) test_saturday_go (the Saturday
driver saturday_go.py against the fake kaggle CLI fake_kaggle.py: push order and slots, refusals, pull + the real
readouts, decide, resume, no submit path) and (p) t_speed_check --selftest (the X1TK_PREREG speed rule (c) on version
7's real commit output work_2026-10-23/v4b_v7_commit) and (q) x1t_kaggle/tests/test_x1tk_mock.py (the BUILT X1-T-K kernel
against a fake vLLM on port 8000, incl. build_kernel.py --check and x1tk_readout.py --selftest) and (r)
test_saturday_go_pull (the driver's push / pull edge cases: a push line without a version number, a download that fails
part way, pull --force on an unfinished run; none of them becomes a decision value) and (s)
test_saturday_timeline (Sat 10-31 to Mon 11-02 by simulation: go on the session crons' clock against the fake CLI's
timeline mode, a simulated submit_poller.sh, 16 branches, the invariants of the 10-28 pre-approved S1-S3 scope) and (t)
test_v73_realtb (Saturday's G-C readouts on realistic TB commit outputs, v8_tests/fixtures/ made by
make_realtb_fixtures.py from version 7's real commit + the 10-28 v7.3 rehearsal: 3 good fixtures + 20 mutations through
saturday_go's own readout commands and verdict_of, the pre-registered verdicts of SATURDAY_BUILDS.md 3.4, t_speed_check on
the real-TB pair).
(e) pre-existing: work_2026-10-23/v6_tests/{test_build,test_merge,test_readout,test_rule,test_storage,test_stream_e2e,
v6_offline_suite}.py, work_2026-10-23/v5_offline_check.py, work_2026-10-24/gold/port_tests/{test_port,test_exp1_verify}.py
and `arc_code_harness.py --selftest`. Exit 0 iff all pass.
"""
import argparse, os, subprocess, sys, time

ROOT = "C:/Users/eeshs/Downloads/arc-prize-2026"
V8 = ROOT + "/work_2026-10-27/v8_tests"
W23 = ROOT + "/work_2026-10-23"
PT = ROOT + "/work_2026-10-24/gold/port_tests"
PORT = ROOT + "/work_2026-10-24/gold/duck_harness/port"
XK = ROOT + "/work_2026-10-27/x1t_kaggle"
V8_TESTS = [("a off == v7", [V8 + "/test_v8_off_identical.py"], ROOT + "/work_2026-10-27"),
            ("b harness R e2e", [V8 + "/test_v8_harness_e2e.py"], ROOT + "/work_2026-10-27"),
            ("c deadline sweep", [V8 + "/test_v8_deadline.py"], ROOT + "/work_2026-10-27"),
            ("d sandbox", [V8 + "/test_v8_sandbox.py"], ROOT + "/work_2026-10-27"),
            ("f build", [V8 + "/test_v8_build.py"], ROOT + "/work_2026-10-27"),
            ("plan / merge / commit flags", [V8 + "/test_v8_plan.py"], ROOT + "/work_2026-10-27"),
            ("v8 commit readout", [V8 + "/test_v8_readout.py"], ROOT + "/work_2026-10-27"),
            ("g harness A e2e", [V8 + "/test_v8a_e2e.py"], ROOT + "/work_2026-10-27"),
            ("h v7.1 fp8 configs", [V8 + "/test_v71_fp8.py"], ROOT + "/work_2026-10-27"),
            ("i v7.3 route order", [V8 + "/test_route_order.py"], ROOT + "/work_2026-10-27"),
            ("j v7.3 logging", [V8 + "/test_v73_logging.py"], ROOT + "/work_2026-10-27"),
            ("k v7.3 readout off", [V8 + "/test_v73_readout_off.py"], ROOT + "/work_2026-10-27"),
            ("l v7.3 inline commit", [V8 + "/test_v73_inline.py"], ROOT + "/work_2026-10-27"),
            ("m v7.3 rehearsal kit", [V8 + "/test_v73_rehearsal.py"], ROOT + "/work_2026-10-27"),
            ("n v7.4 T QWEN_TEMP", [V8 + "/test_qwen_temp.py"], ROOT + "/work_2026-10-27"),
            ("o saturday driver", [V8 + "/test_saturday_go.py"], ROOT + "/work_2026-10-27"),
            ("p T speed rule", [V8 + "/t_speed_check.py", "--selftest"], ROOT + "/work_2026-10-27"),
            ("q X1-T-K kernel mock", [XK + "/tests/test_x1tk_mock.py"], XK),
            ("r saturday driver pull edges", [V8 + "/test_saturday_go_pull.py"], ROOT + "/work_2026-10-27"),
            ("s saturday timeline", [V8 + "/test_saturday_timeline.py"], ROOT + "/work_2026-10-27"),
            ("t real-TB G-C fixtures", [V8 + "/test_v73_realtb.py"], ROOT + "/work_2026-10-27")]
OLD = [("v6 test_build", [W23 + "/v6_tests/test_build.py"], W23), ("v6 test_merge", [W23 + "/v6_tests/test_merge.py"], W23),
       ("v6 test_readout", [W23 + "/v6_tests/test_readout.py"], W23), ("v6 test_rule", [W23 + "/v6_tests/test_rule.py"], W23),
       ("v6 test_storage", [W23 + "/v6_tests/test_storage.py"], W23),
       ("v6 test_stream_e2e", [W23 + "/v6_tests/test_stream_e2e.py"], W23),
       ("v6 offline suite", [W23 + "/v6_tests/v6_offline_suite.py"], W23),
       ("v5_offline_check", [W23 + "/v5_offline_check.py"], W23),
       ("port test_port", [PT + "/test_port.py"], ROOT), ("port test_exp1_verify", [PT + "/test_exp1_verify.py"], ROOT),
       ("harness --selftest", ["-I", PORT + "/arc_code_harness.py", "--selftest"], PORT)]

ap = argparse.ArgumentParser()
ap.add_argument("--only", choices=["v8", "old"], default=None)
ap.add_argument("--log-dir", default=os.path.join(V8, "logs"))
a = ap.parse_args()
os.makedirs(a.log_dir, exist_ok=True)
todo = (V8_TESTS if a.only != "old" else []) + (OLD if a.only != "v8" else [])
res = []
for name, args, cwd in todo:
    t0 = time.time()
    log = os.path.join(a.log_dir, name.replace(" ", "_").replace("/", "_").replace("=", "") + ".txt")
    with open(log, "w", encoding="utf-8") as f:
        r = subprocess.run([sys.executable] + args, cwd=cwd, stdout=f, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"), timeout=3600)
    tail = open(log, encoding="utf-8", errors="replace").read().strip().splitlines()[-3:]
    res.append((name, r.returncode, time.time() - t0, log, tail))
    print(f"{'OK  ' if r.returncode == 0 else 'FAIL'} {name:32s} rc {r.returncode} {time.time() - t0:6.0f}s  "
          f"{(tail[-1] if tail else '')[:110]}", flush=True)
print("=" * 80)
bad = [x for x in res if x[1] != 0]
print(f"{len(res) - len(bad)}/{len(res)} passed" + ("" if not bad else "; failed: " + ", ".join(x[0] for x in bad)))
sys.exit(1 if bad else 0)
