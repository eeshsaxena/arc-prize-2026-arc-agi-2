"""CPU tests for the EXP-1 Mode R port (gold/duck_harness/port). No GPU, no network beyond 127.0.0.1.

  python -m pytest -q gold/port_tests            (or: python gold/port_tests/test_port.py)

Uses the real eval2 rehearsal files, NVARC submission, route_feats votes and the Qwen3.8 tokenizer + chat template
from the repo; the mock vLLM server (mock_vllm_server.py) supplies scripted completions for 3 real tasks.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PORT = os.path.join(ROOT, "work_2026-10-24", "gold", "duck_harness", "port")
TOKD = os.path.join(ROOT, "work_2026-10-23", "qwen38_tokenizer")
REH = os.path.join(ROOT, "work_2026-10-07", "hybrid", "rehearsal")
QW = os.path.join(ROOT, "work_2026-10-07", "qwen38")
COMBINED = os.path.join(ROOT, "kaggle", "combined")
CRITIC = os.path.join(ROOT, "work_2026-10-24", "gold", "critic")
MOCK = os.path.join(HERE, "mock_vllm_server.py")
HARNESS = os.path.join(PORT, "arc_code_harness.py")
SCORER = os.path.join(PORT, "exp1_score.py")
CH, SOL = os.path.join(REH, "ev2_ch.json"), os.path.join(REH, "ev2_sol.json")
NVARC, VOTES = os.path.join(REH, "nvarc_submission.json"), os.path.join(QW, "route_feats_eval2.json")
TEMPLATE, TOKJSON = os.path.join(TOKD, "chat_template.jinja"), os.path.join(TOKD, "tokenizer.json")
SCRIPTED = ["981571dc", "7b5033c1", "1ae2feb7"]
SMALL_CAPS = "4096,2048,2048,2048"

sys.path.insert(0, PORT)
import arc_code_harness as H  # noqa: E402
import exp1_score as S  # noqa: E402


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def start_mock(*extra) -> tuple[subprocess.Popen, int]:
    port = free_port()
    p = subprocess.Popen([sys.executable, MOCK, "--port", str(port), "--challenges", CH, "--tokenizer", TOKJSON,
                          *extra], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for _ in range(200):
        try:
            urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=1)
            return p, port
        except Exception:
            if p.poll() is not None:
                raise RuntimeError("mock died: %s" % p.stdout.read().decode(errors="replace"))
            time.sleep(0.1)
    p.kill()
    raise RuntimeError("mock did not come up")


def mock_stats(port: int) -> dict:
    return json.loads(urllib.request.urlopen("http://127.0.0.1:%d/stats" % port, timeout=5).read())


def run(args, env_extra=None, timeout=600) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", ARC_SANDBOX_TOTAL_S="4")
    env.update(env_extra or {})
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, encoding="utf-8", env=env,
                          timeout=timeout, cwd=ROOT)


def score_args(results, out, *extra):
    return [SCORER, "--results", *([results] if isinstance(results, str) else results), "--challenges", CH,
            "--solutions", SOL, "--nvarc", NVARC, "--votes", VOTES, "--boot", "2000", "--out", out, *extra]


class _Tmp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="porttest_")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)


# ============================================================================ 1. self-test + sandbox
class T01Selftest(unittest.TestCase):
    def test_selftest_isolated(self):
        r = run(["-I", HARNESS, "--selftest"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("selftest OK", r.stdout)


class T02Sandbox(unittest.TestCase):
    def test_sandbox_test_command(self):
        r = run([HARNESS, "--sandbox-test"], env_extra={"ARC_SANDBOX_TOTAL_S": "30"}, timeout=300)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("ALL REQUIRED CHECKS PASS", r.stdout)

    def test_flood_partial_crash_and_kinds(self):
        res, st = H.run_program_ex("def transform(g):\n    print('z' * 10**6)\n    return g\n", [[[1]]])
        self.assertTrue(res[0]["ok"] and st["kind"] == "ok", (res, st))
        res, st = H.run_program_ex("import os\ndef transform(g):\n    if g == [[2]]:\n        os._exit(0)\n"
                                   "    return g\n", [[[1]], [[2]], [[3]]])
        self.assertEqual(st["kind"], "program_crash")
        self.assertTrue(res[0]["ok"] and not res[1]["ok"] and not res[2]["ok"])
        res, st = H.run_program_ex("def transform(g):\n    return [[10]]\n", [[[1]]])
        self.assertFalse(res[0]["ok"])
        self.assertIn("ints 0-9", res[0]["error"])
        res, st = H.run_program_ex("x = \n", [[[1]], [[2]]])
        self.assertEqual(st["kind"], "load_error")
        self.assertTrue(all("SyntaxError" in r["error"] for r in res))

    def test_sandbox_error_is_harness_side(self):
        old = H.SANDBOX_PYTHON
        try:
            H.SANDBOX_PYTHON = os.path.join(tempfile.gettempdir(), "no_such_python_%d" % os.getpid())
            res, st = H.run_program_ex("def transform(g):\n    return g\n", [[[1]]])
            self.assertEqual(st["kind"], "sandbox_error")
            c = H.evaluate("def transform(g):\n    return g\n", {"train": [{"input": [[1]], "output": [[1]]}],
                                                                "test": [{"input": [[1]]}]})
            self.assertEqual(c.sandbox["kind"], "sandbox_error")
        finally:
            H.SANDBOX_PYTHON = old

    def test_numpy_and_soft_network_block(self):
        info = H.sandbox_info()
        self.assertTrue(info["numpy"], info)
        res, _ = H.run_program_ex("import socket\ndef transform(g):\n    try:\n        socket.getaddrinfo('example.com', 80)\n"
                                  "        return [[4]]\n    except OSError as e:\n        return [[2]]\n", [[[0]]])
        self.assertEqual(res[0]["grid"], [[2]])


# ============================================================================ 2. feedback size and the D5 clamp
class T03FeedbackClamp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tk = H.Tokens(TOKJSON)
        cls.render = staticmethod(H.make_renderer(TEMPLATE))
        cls.ch = json.load(open(CH, encoding="utf-8"))
        cls.ids =[line.strip() for line in open(os.path.join(PORT, "meas_g2c_tasks.txt")) if line.strip()]
        cls.code = open(os.path.join(CRITIC, "sample_code.py"), encoding="utf-8").read()

    @staticmethod
    def wrong(g, frac, seed):
        import random
        rnd = random.Random(seed)
        return [[(v + 1) % 10 if rnd.random() < frac else v for v in r] for r in g]

    def prior(self, task, code, n=3):
        return [H.Candidate(code=code, train_score=0.8 + 0.05 * k, verified=False, test_grids=[None] * len(task["test"]),
                            source="R%d" % (k + 1), train_results=[{"ok": True, "grid": self.wrong(p["output"], 0.15, k),
                                                                    "error": None} for p in task["train"]])
                for k in range(n)]

    def test_compact_feedback_is_smaller_on_large_task(self):
        t = self.ch["981571dc"]
        res = [{"ok": True, "grid": self.wrong(p["output"], 0.15, 1), "error": None} for p in t["train"]]
        full = self.tk.count(H.feedback(res, t["train"])[0])
        comp = self.tk.count(H.feedback(res, t["train"], compact=True)[0])
        self.assertTrue(H.task_is_large(t))
        self.assertLess(comp, 0.85 * full, (comp, full))      # 15% wrong: almost every row is shown either way
        sparse = [{"ok": True, "grid": self.wrong(p["output"], 0.02, 1), "error": None} for p in t["train"]]
        c2, f2 = (self.tk.count(H.feedback(sparse, t["train"], compact=True)[0]),
                  self.tk.count(H.feedback(sparse, t["train"])[0]))
        self.assertLess(c2, 0.45 * f2, (c2, f2))             # 2% wrong: ~45% of 30-cell rows still hold an error
        # the whole iteration-4 request: Poetiq default (3 programs, spaced full grids) vs D5 (2 programs, compact)
        prior = self.prior(t, self.code)
        old = self.tk.count(self.render([{"role": "user", "content": H.refine_text(t, prior, 3, False)}]))
        new = H.build_refine_request(t, prior, self.render, self.tk, H.R_THINK_CAPS[3]).prompt_tokens
        print("\n[D5] 981571dc iteration-4 prompt: %d tokens (K=3 spaced) -> %d (K=2 compact); 15%%-wrong feedback "
              "%d -> %d, 2%%-wrong %d -> %d" % (old, new, full, comp, f2, c2))
        self.assertLess(new, 0.8 * old, (new, old))

    def test_clamp_holds_on_all_43_tasks(self):
        worst = (0, None)
        for code in (self.code, self.code * 3):
            for tid in self.ids:
                t = self.ch[tid]
                for it, cap in enumerate(H.R_THINK_CAPS):
                    prior = self.prior(t, code, n=min(it, 3))
                    req = H.build_refine_request(t, prior, self.render, self.tk, cap)
                    total = req.prompt_tokens + req.cap + H.R_COMMIT_RESERVE
                    self.assertLessEqual(total, H.CTX_LIMIT, (tid, it + 1, req.prompt_tokens, req.cap))
                    self.assertEqual(req.prompt_tokens, self.tk.count(req.prompt))
                    if req.cap < cap:
                        self.assertEqual(req.keep, 0, (tid, it, req.keep))  # feedback is shrunk before the cap
                    if total > worst[0]:
                        worst = (total, (tid, it + 1, req.prompt_tokens, req.cap, req.keep, req.level))
        print("\n[clamp] worst request: prompt + cap + 12288 = %d <= %d at %s" % (worst[0], H.CTX_LIMIT, worst[1]))

    def test_981571dc_iteration4_keeps_its_cap(self):
        t = self.ch["981571dc"]
        req = H.build_refine_request(t, self.prior(t, self.code), self.render, self.tk, H.R_THINK_CAPS[3])
        self.assertEqual(req.cap, H.R_THINK_CAPS[3])
        self.assertTrue(req.compact and req.keep == H.R_KEEP_SOLUTIONS_LARGE)
        self.assertLessEqual(req.prompt_tokens + req.cap + H.R_COMMIT_RESERVE, H.CTX_LIMIT)

    def test_forced_commit_stage_is_clamped(self):
        prompt = self.render([{"role": "user", "content": H.refine_text(self.ch["981571dc"], [])}])
        n = self.tk.count(prompt)
        seen = []

        async def gen(p, max_tokens, meta=None):
            seen.append((self.tk.count(p), max_tokens, meta["kind"]))
            if meta["kind"] == "think":  # pretend the trace used more than the window allows (re-tokenisation drift)
                return H.GenResult(" ok" * (H.CTX_LIMIT - n - 300), H.CTX_LIMIT - n - 300, "length")
            return H.GenResult("def transform(g):\n    return g\n```", 12, "stop")
        r = asyncio.run(H.think_then_code(gen, prompt, 32768, tk=self.tk, prompt_tokens=n))
        self.assertTrue(r.clamped and r.mode == "forced", r)
        p2, m2, _ = seen[1]
        self.assertLessEqual(p2 + m2, H.CTX_LIMIT)
        self.assertGreaterEqual(m2, H.STAGE2_MIN_ROOM - 64)
        self.assertIsNotNone(H.extract_code(H.split_think(r.text)[1]))


# ============================================================================ 3. scoring and the G1 verdict
class T04Scoring(_Tmp):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.ch = json.load(open(CH, encoding="utf-8"))
        cls.sol = json.load(open(SOL, encoding="utf-8"))
        cls.base = json.load(open(os.path.join(PORT, "g2c_baseline_per_output.json"), encoding="utf-8"))
        cls.tasks = sorted({o["task"] for o in cls.base["outputs"].values()})

    def write_results(self, name, make, n_test_from=None):
        path = os.path.join(self.tmp, name)
        chx = n_test_from or self.ch
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"type": "header"}) + "\n")
            for t in self.tasks:
                cands, tokens = make(t)
                f.write(json.dumps({"type": "task", "task": t, "n_test": len(chx[t]["test"]), "tokens": tokens,
                                    "prompt_tokens": 10000, "errors": 0, "sandbox_crashes": 0,
                                    "iters": [{"iteration": 1, "tokens": tokens, "prefill": 10000}],
                                    "candidates": cands}) + "\n")
        return path

    def cand(self, t, grids, verified, score=1.0, it=1, cum=30000):
        return {"source": "R%d" % it, "iteration": it, "score": score, "verified": verified, "tokens": cum,
                "cum_tokens": cum, "code": "def transform(g):\n    return g\n", "literals": 0, "test_grids": grids}

    def score(self, path, *extra):
        out = os.path.join(self.tmp, os.path.basename(path) + ".score.json")
        r = run(score_args(path, out, *extra))
        return r, (json.load(open(out, encoding="utf-8")) if os.path.exists(out) and r.returncode == 0 else None)

    def test_baseline_matches_critic_numbers(self):
        tot = self.base["totals"]
        self.assertEqual((tot["all"]["outputs"], tot["all"]["correct"], tot["all"]["gen"]), (48, 15, 2617358))
        self.assertEqual((tot["code"]["outputs"], tot["code"]["correct"], tot["code"]["stage1"], tot["code"]["tasks"]),
                         (25, 3, 1427202, 21))
        self.assertEqual((tot["direct"]["outputs"], tot["direct"]["correct"], tot["direct"]["stage1"],
                          tot["direct"]["tasks"]), (23, 12, 1132331, 22))
        self.assertAlmostEqual(tot["all"]["det"], 3.067e6, delta=2e3)

    def test_nvarc_wrong_on_all_48_in_rehearsal_indexing(self):
        nv = json.load(open(NVARC, encoding="utf-8"))
        right = [k for k in self.base["outputs"] for t, i in [k.rsplit("_", 1)]
                 if self.sol[t][int(i)] in (nv[t][int(i)]["attempt_1"], nv[t][int(i)]["attempt_2"])]
        self.assertEqual(right, [])

    def test_oracle_is_gold_alive(self):
        p = self.write_results("oracle.jsonl", lambda t: ([self.cand(t, self.sol[t], True)], 30000))
        r, s = self.score(p)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        al = s["buckets"]["all"]
        self.assertEqual((al["H_at1"], al["H_at2"], al["H_deploy"], al["H_deploy_it1"]), (48, 48, 48, 48))
        self.assertEqual(s["verdict"]["g1"], "GOLD-ALIVE")
        self.assertTrue(s["verdict"]["v8_code_route"])
        self.assertEqual(s["precision"], 1.0)

    def test_nothing_is_kill(self):
        p = self.write_results("empty.jsonl", lambda t: ([], 60000))
        r, s = self.score(p)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((s["buckets"]["all"]["H_deploy"], s["verdict"]["g1"], s["verdict"]["track"]), (0, "KILL", "stop"))

    def test_unverified_near_miss_counts_in_H2_not_everywhere_in_deploy(self):
        """D1: H@2 over-states what v8 submits. A correct but unverified grid (score 0.99) only survives the merge
        where NVARC's priors are below 0.05 (votes <= 2), not at votes 3 or 4+."""
        p = self.write_results("unver.jsonl", lambda t: ([self.cand(t, self.sol[t], False, score=0.99)], 30000))
        r, s = self.score(p)
        self.assertEqual(r.returncode, 0, r.stderr)
        votes = {x["key"]: x["top_votes"] for x in json.load(open(VOTES))}
        expect = sum(1 for k in self.base["outputs"] if votes[k] <= 2)
        self.assertEqual(s["buckets"]["all"]["H_at2"], 48)
        self.assertEqual(s["buckets"]["all"]["H_deploy"], expect)
        self.assertLess(expect, 48)

    def test_verified_wrong_then_right_at_tier4(self):
        """At NVARC votes >= 4 a verified program takes attempt_2's slot, NVARC attempt_1 keeps the other."""
        votes = {x["key"]: x["top_votes"] for x in json.load(open(VOTES))}
        k4 = [k for k in self.base["outputs"] if votes[k] >= 4]
        self.assertTrue(k4)
        nv = json.load(open(NVARC))
        grids = {}
        for k in k4:
            t, i = k.rsplit("_", 1)
            grids.setdefault(t, list(nv[t][j]["attempt_1"] for j in range(len(self.ch[t]["test"]))))[int(i)] = \
                self.sol[t][int(i)]
        p = self.write_results("tier4.jsonl", lambda t: ([self.cand(t, grids[t], True)] if t in grids else [], 30000))
        r, s = self.score(p, "--allow-partial")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(s["buckets"]["all"]["H_deploy"], len(k4))

    def test_combined_copy_is_refused(self):
        comb = json.load(open(os.path.join(COMBINED, "arc-agi_evaluation2_challenges.json"), encoding="utf-8"))
        p = self.write_results("comb.jsonl", lambda t: ([], 1000), n_test_from=comb)
        r, s = self.score(p)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("b6f77b65", r.stdout + r.stderr)

    def test_partial_needs_flag(self):
        path = os.path.join(self.tmp, "partial.jsonl")
        with open(path, "w") as f:
            f.write(json.dumps({"type": "task", "task": "981571dc", "n_test": 1, "tokens": 1, "prompt_tokens": 1,
                                "candidates": [], "iters": []}) + "\n")
        r, _ = self.score(path)
        self.assertNotEqual(r.returncode, 0)
        r, s = self.score(path, "--allow-partial")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(s["verdict"]["g1"], "INCOMPLETE")

    def test_bootstrap(self):
        rows = [(1, 10.0, 1, 10.0), (0, 10.0, 0, 10.0), (2, 10.0, 1, 10.0)] * 5
        a, b = S.bootstrap(rows, 3000, 7), S.bootstrap(rows, 3000, 7)
        self.assertEqual(a, b)
        self.assertLessEqual(a["lb90"], a["lb80"])
        self.assertLessEqual(a["lb80"], S.rho_value(15, 150, 10, 150) + 1e-9)
        self.assertEqual(S.rho_value(0, 0, 0, 0), 0.0)
        self.assertTrue(math.isinf(S.rho_value(1, 1, 0, 1)))

    def test_verdict_branches(self):
        def m(rho, lb, h, prec, h75=None, g75=1e6, code=None, direct=None, lost=0):
            b = {"tasks": 43, "outputs": 48, "rho": rho, "rho_lb80": lb, "H_deploy": h,
                 "H_deploy_75k": h if h75 is None else h75, "gen_75k": g75, "gen": 2.5e6}
            cb = {"outputs": 25, "H_deploy": 3, "gen": 1.4e6, "rho": 1.0, "rho_it1": 1.0, "rho_it1_lb80": 0.5}
            cb.update(code or {})
            db = {"rho": 1.0}
            db.update(direct or {})
            return {"complete": True, "buckets": {"all": b, "code": cb, "direct": db}, "precision": prec,
                    "sandbox_crashes": lost, "displacement_per_verified_output": None}
        V = S.g1_verdict
        self.assertEqual(V(m(0.9, 0.6, 14, 0.6))["g1"], "KILL")
        self.assertEqual(V(m(1.4, 1.1, 12, 0.6))["g1"], "KILL")                       # H <= 12
        self.assertEqual(V(m(1.4, 1.1, 18, 0.6))["g1"], "HYBRID-GO")
        self.assertEqual(V(m(1.4, 0.9, 18, 0.6))["g1"], "KILL")                       # C3.1 bound fails -> MARGINAL?
        self.assertEqual(V(m(1.4, 0.9, 18, 0.6, code={"rho": 1.6, "H_deploy": 6, "gen": 1.5e6}))["g1"], "MARGINAL")
        self.assertEqual(V(m(1.4, 0.9, 18, 0.6, code={"rho": 1.6, "H_deploy": 5, "gen": 1.5e6}))["g1"], "KILL")
        self.assertEqual(V(m(1.4, 1.1, 18, 0.4))["g1"], "KILL")                       # precision gate
        self.assertEqual(V(m(1.4, 1.1, 18, 0.6, lost=1))["g1"], "KILL")               # a lost sandbox result
        self.assertEqual(V(m(2.5, 1.8, 30, 0.7, h75=27))["g1"], "GOLD-ALIVE")
        self.assertEqual(V(m(2.5, 1.8, 30, 0.7, h75=26))["g1"], "HYBRID-GO")
        self.assertEqual(V(m(2.5, 1.8, 30, 0.55, h75=28))["g1"], "HYBRID-GO")         # gold needs precision 0.6
        res = V(m(0.8, 0.5, 13, 0.6, code={"rho_it1": 1.8, "rho_it1_lb80": 1.1}))
        self.assertEqual((res["g1"], res["v8_code_route"], res["track"]), ("KILL", True, "continue"))
        res = V(m(0.8, 0.5, 13, 0.6, code={"rho_it1": 1.8, "rho_it1_lb80": 0.9}))
        self.assertEqual((res["v8_code_route"], res["track"]), (False, "stop"))
        inc = m(1.4, 1.1, 18, 0.6)
        inc["complete"] = False
        self.assertEqual(V(inc)["g1"], "INCOMPLETE")
        for c in V(m(1.4, 1.1, 18, 0.6))["checks"]:
            self.assertEqual(set(c), {"group", "check", "value", "op", "threshold", "pass"})


# ============================================================================ 4. mock-server end to end
class T05MockE2E(_Tmp):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.proc, cls.port = start_mock("--inject-errors")
        cls.url = "http://127.0.0.1:%d/v1" % cls.port

    @classmethod
    def tearDownClass(cls):
        cls.proc.kill()
        cls.proc.wait()
        super().tearDownClass()

    def setUp(self):  # scripts are chosen by the n-th call per task: every test starts from call 0
        urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/reset" % self.port, data=b"",
                                                      method="POST"), timeout=5).read()

    def common(self):
        return ["--base-url", self.url, "--template", TEMPLATE, "--challenges", CH, "--solutions", SOL,
                "--concurrency", "3", "--caps", SMALL_CAPS]

    def test_1_eval_score_replay_resume(self):
        out = os.path.join(self.tmp, "exp1.jsonl")
        reqlog = os.path.join(self.tmp, "exp1.requests.jsonl")
        mout = os.path.join(self.tmp, "metrics.jsonl")
        r = run([HARNESS, "--eval", *self.common(), "--tasks", ",".join(SCRIPTED), "--out", out,
                 "--requests-log", reqlog, "--metrics-out", mout, "--metrics-interval", "0.3"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        recs = {x["task"]: x for x in H.read_jsonl(out) if x.get("type") == "task"}
        self.assertEqual(sorted(recs), sorted(SCRIPTED))
        # 1ae2feb7: over-long iteration 1 -> forced commit -> verified on all 3 test inputs
        a = recs["1ae2feb7"]
        self.assertEqual(a["iters"][0]["mode"], "forced")
        self.assertTrue(a["candidates"][0]["verified"] and a["top2_correct"] == [True, True, True])
        # 7b5033c1: wrong at iteration 1, HTTP 500 retried, correct at iteration 2
        b = recs["7b5033c1"]
        self.assertEqual([c["verified"] for c in b["candidates"]], [False, True])
        self.assertEqual(b["errors"], 0)
        # 981571dc: no code, syntax error, timeout, then the numpy program verifies at iteration 4
        c = recs["981571dc"]
        self.assertEqual([it.get("has_code") for it in c["iters"]], [False, True, True, True])
        self.assertEqual([it.get("sandbox") for it in c["iters"][1:]], ["load_error", "timeout", "ok"])
        self.assertTrue(c["candidates"][-1]["verified"] and c["candidates"][-1]["iteration"] == 4)
        self.assertTrue(c["iters"][2]["compact"])           # large task: compact feedback (D5)
        # D3: every request logged with the fields phase B and DET need
        reqs = H.read_jsonl(reqlog)
        need = {"prompt_sha1", "text", "usage_prompt_tokens", "usage_completion_tokens", "finish_reason", "cap",
                "iteration", "task", "kind", "ts", "t_end", "seconds", "max_tokens", "status", "attempt"}
        for q in reqs:
            self.assertTrue(need <= set(q), need - set(q))
        ok = [q for q in reqs if q["status"] == "ok"]
        err = [q for q in reqs if q["status"] == "error"]
        self.assertEqual(len(err), 1)
        self.assertEqual(err[0]["http_status"], 500)
        self.assertTrue(all(q["usage_source"] == "server" and q["usage_prompt_tokens"] == q["prompt_tokens_local"]
                            for q in ok))
        self.assertEqual(sum(q["usage_completion_tokens"] for q in ok), sum(x["tokens"] for x in recs.values()))
        st = mock_stats(self.port)
        self.assertEqual(st["violations"], 0)
        self.assertLessEqual(st["max_total"], H.CTX_LIMIT)
        # metrics poller
        ms = H.read_jsonl(mout)
        self.assertGreaterEqual(len(ms), 2)
        self.assertTrue(all(k.startswith("vllm:") and "_bucket" not in k for k in ms[-1]["m"]))
        # D1 scoring on the scripted subset
        sout = os.path.join(self.tmp, "score.json")
        r = run(score_args(out, sout, "--allow-partial", "--metrics", mout))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        s = json.load(open(sout))
        self.assertEqual((s["outputs_scored"], s["buckets"]["all"]["H_deploy"], s["buckets"]["code"]["H_deploy"]),
                         (3, 3, 1))
        self.assertEqual(s["buckets"]["all"]["H_deploy_it1"], 1)       # only 1ae2feb7 verifies at iteration 1
        self.assertEqual(s["verdict"]["g1"], "INCOMPLETE")
        # phase B replay from the log alone
        rout = os.path.join(self.tmp, "replay.jsonl")
        r = run([HARNESS, "--replay", *self.common(), "--requests-log", reqlog, "--replay-caps", "1024,2048,3072",
                 "--replay-out", rout])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        rp = [x for x in H.read_jsonl(rout) if x.get("type") == "replay"]
        self.assertEqual(len(rp), 9)
        self.assertFalse([x for x in rp if x.get("error")])
        f = [x for x in rp if x["task"] == "1ae2feb7"]
        self.assertTrue(all(x["kind"] == "replay-forced" and x["candidate"]["verified"] for x in f))
        self.assertEqual({x["kind"] for x in rp if x["task"] != "1ae2feb7"}, {"natural"})
        self.assertTrue(all(x["tokens"] > x["cap"] for x in f))
        r = run(score_args(out, sout, "--allow-partial", "--replay", rout))
        self.assertEqual(r.returncode, 0, r.stderr)
        s = json.load(open(sout))
        self.assertEqual(s["replay"]["2048"]["all"]["H_deploy"], 1)
        # --resume: the same run again is served from the log (no new server requests), same outcomes
        n0 = mock_stats(self.port)["requests"]
        out2 = os.path.join(self.tmp, "exp1_resumed.jsonl")
        r = run([HARNESS, "--eval", *self.common(), "--tasks", ",".join(SCRIPTED), "--out", out2,
                 "--requests-log", reqlog, "--resume"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(mock_stats(self.port)["requests"], n0)
        recs2 = {x["task"]: x for x in H.read_jsonl(out2) if x.get("type") == "task"}
        for t in SCRIPTED:
            self.assertEqual([c["verified"] for c in recs2[t]["candidates"]],
                             [c["verified"] for c in recs[t]["candidates"]])
            self.assertEqual(recs2[t]["tokens"], recs[t]["tokens"])

    def test_2_pilot_gate(self):
        lst = os.path.join(self.tmp, "code_tasks_fail.txt")
        open(lst, "w").write("981571dc\n")
        out = os.path.join(self.tmp, "pilot_fail.jsonl")
        r = run([HARNESS, "--eval", *self.common(), "--tasks", ",".join(SCRIPTED), "--code-tasks", lst,
                 "--pilot", "10", "--out", out])
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        rep = json.load(open(os.path.splitext(out)[0] + ".pilot_gate.json"))
        self.assertFalse(rep["pass"])
        self.assertEqual(rep["tasks"], ["981571dc"])
        bad = {c["check"] for c in rep["checks"] if not c["pass"]}
        self.assertIn("code-block rate (iterations)", bad)
        self.assertIn("verified programs", bad)
        lst2 = os.path.join(self.tmp, "code_tasks_pass.txt")
        open(lst2, "w").write("1ae2feb7\n")
        out = os.path.join(self.tmp, "pilot_pass.jsonl")
        r = run([HARNESS, "--eval", *self.common(), "--tasks", ",".join(SCRIPTED), "--code-tasks", lst2,
                 "--pilot", "10", "--out", out])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        rep = json.load(open(os.path.splitext(out)[0] + ".pilot_gate.json"))
        self.assertTrue(rep["pass"])
        self.assertEqual(rep["forced_commits"], 1)
        self.assertIn("PASS", r.stdout)

    def test_3_g0_gate(self):
        out = os.path.join(self.tmp, "g0.jsonl")
        lst = os.path.join(self.tmp, "g0_tasks.txt")
        open(lst, "w").write("\n".join(SCRIPTED) + "\n")
        r = run([HARNESS, "--eval", *self.common(), "--tasks", ",".join(SCRIPTED), "--code-tasks", lst,
                 "--pilot", "3", "--pilot-iters", "1", "--gate", "g0", "--out", out])
        rep = json.load(open(os.path.splitext(out)[0] + ".g0_gate.json"))
        # 981571dc writes no code block at iteration 1 in the script: G0 must catch it
        self.assertEqual(r.returncode, 3, r.stdout)
        self.assertFalse([c for c in rep["checks"] if c["check"] == "tasks with a parsed code block"][0]["pass"])


# ============================================================================ 5. no hidden concurrency cap (D4)
class T06Concurrency(unittest.TestCase):
    def test_32_requests_in_flight_while_the_sandbox_is_busy(self):
        proc, port = start_mock("--delay", "1.5")
        try:
            tk = H.Tokens(TOKJSON)

            async def main():
                busy = [asyncio.ensure_future(H.run_in(H.sandbox_executor(), H.run_program_ex,
                                                       "import time\ndef transform(g):\n    time.sleep(2)\n"
                                                       "    return g\n", [[[1]]]))
                        for _ in range(H.SANDBOX_WORKERS)]
                await asyncio.sleep(0.2)  # every sandbox worker is now occupied
                async with H.HttpGen("http://127.0.0.1:%d/v1" % port, "qwen38", concurrency=32, tk=tk) as gen:
                    t0 = time.time()
                    res = await asyncio.gather(*(gen("hello %d" % i, 8, meta={"task": "x", "iteration": 1,
                                                                             "kind": "think"}) for i in range(32)))
                    el = time.time() - t0
                await asyncio.gather(*busy)
                return res, el, gen.max_inflight
            res, el, mx = asyncio.run(main())
            st = mock_stats(port)
            self.assertEqual(len(res), 32)
            self.assertEqual(st["max_inflight"], 32, st)
            self.assertEqual(mx, 32)
            self.assertLess(el, 1.5 * 2.5, el)
        finally:
            proc.kill()
            proc.wait()


# ============================================================================ 6. adapter sketch
class T07Adapter(unittest.TestCase):
    def test_adapter_generator_with_a_fake_runner(self):
        import qwen_phase_adapter as A
        tk = H.Tokens(TOKJSON)

        class Tok:
            name_or_path = TOKD

            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": tk.encode(text)}

            def decode(self, ids, skip_special_tokens=False):
                return tk.decode(ids)

        class Args:
            max_model_len, effort, sweep_at = 81920, "xhigh", time.time() + 600

        class Runner:
            a, tok = Args(), Tok()
            tasks = {"toy": {"train": [{"input": [[1, 2]], "output": [[2, 1]]}], "test": [{"input": [[3, 4]]}]}}
            calls = 0

            async def stream(self, prompt, max_tokens, st):
                Runner.calls += 1
                assert len(tk.encode(prompt)) + max_tokens <= 81904
                if Runner.calls == 1:
                    raise RuntimeError("HTTP 400: boom")
                st["text"] = "x</think>\n\n```python\ndef transform(g):\n    return [r[::-1] for r in g]\n```<|im_end|>"
                st["tokens"] = 20
                return "stop"
        recs = []
        gen, _ = A.make_gen(Runner(), recs)
        render = H.make_renderer(TEMPLATE)
        o = asyncio.run(H.solve_refine("toy", Runner.tasks["toy"], gen, render, time.time() + 60, tk=A.HFTokens(Tok())))
        self.assertEqual([r["status"] for r in recs], ["error", "ok"])
        self.assertTrue(o.candidates and o.candidates[-1].verified and o.errors == 1, o.log)


if __name__ == "__main__":
    unittest.main(verbosity=2)
