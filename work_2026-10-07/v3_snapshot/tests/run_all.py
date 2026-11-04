"""Run the CPU-only v3 test suite: py -3.12 tests/run_all.py [test ...]"""
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness

HERE = harness.HERE
TESTS = ["worker", "targets", "orch", "passa_stop", "cell8", "e2e", "verify", "mutations"]


def run_script(script, run, env_extra=None, timeout=1800):
    env = dict(os.environ, PYTHONPATH=run, CUDA_VISIBLE_DEVICES="", PYTHONIOENCODING="utf-8")
    env.pop("KAGGLE_IS_COMPETITION_RERUN", None)
    env.update(env_extra or {})
    t = time.time()
    p = subprocess.run([sys.executable, os.path.join(HERE, script)], cwd=run, env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    ok = p.returncode == 0 and "RESULT" in p.stdout
    tail = [l for l in p.stdout.splitlines() if l.startswith("RESULT")] or p.stdout.splitlines()[-15:]
    print(f"[{'PASS' if ok else 'FAIL'}] {script} ({time.time() - t:.0f}s)")
    for l in tail:
        print("   ", l[:2000])
    if not ok:
        print(p.stderr[-6000:])
    return ok


if __name__ == "__main__":
    wanted = sys.argv[1:] or TESTS
    results = {}
    if "worker" in wanted:
        run, _ = harness.make_run("worker")
        results["worker"] = run_script("t_worker.py", run)
    if "targets" in wanted:
        run, _ = harness.make_run("targets")
        results["targets"] = run_script("t_targets.py", run)
    if "orch" in wanted:
        with open(os.path.join(HERE, "stubs", "stub_solver.py"), encoding="utf-8") as f:
            stub = f.read()
        run, _ = harness.make_run("orch", stub_solver=stub)
        results["orch"] = run_script("t_orch.py", run)
    if "passa_stop" in wanted:
        with open(os.path.join(HERE, "stubs", "stub_solver.py"), encoding="utf-8") as f:
            stub = f.read()
        run, _ = harness.make_run("passa_stop", stub_solver=stub)
        results["passa_stop"] = run_script("t_passa_stop.py", run)
    if "cell8" in wanted:
        run, _ = harness.make_run("cell8")
        results["cell8"] = run_script("t_cell8.py", run)
    if "e2e" in wanted:
        run, _ = harness.make_run("e2e")
        results["e2e"] = run_script("t_e2e.py", run, timeout=3000)
    if "verify" in wanted:  # independent spec checks (compile, logic vs reference, fake-clock timing, diff)
        results["verify"] = run_script("t_verify.py", HERE)
    if "mutations" in wanted:  # negative controls: broken copies of the notebook must fail t_verify
        results["mutations"] = run_script("t_mutations.py", HERE, timeout=3000)
    print("SUMMARY", results)
    sys.exit(0 if all(results.values()) else 1)
