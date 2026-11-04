"""v6 A3 merge rule on a synthetic submission (CPU only): at >= 3 NVARC votes only a natural Qwen finish may
replace attempt_2; everything else is v5 behaviour. Run: python v6_tests/test_merge.py"""
import importlib.util, json, os, sys, tempfile

ROOT = "C:/Users/eeshs/Downloads/arc-prize-2026"
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
qp = load(ROOT + "/work_2026-10-07/hybrid/qwen_phase.py", "qp")
v5 = load(ROOT + "/work_2026-10-23/v5_snapshot/qwen_phase.py", "v5")

N1, N2, Q = [[1]], [[2]], [[7, 7]]
# key: (votes, qwen mode, expected attempt_1, expected attempt_2)
CASES = {
    "a_0": (3, "natural", N1, Q), "b_0": (3, "forced", N1, N2), "c_0": (3, "continued", N1, N2),
    "d_0": (3, "swept", N1, N2), "e_0": (3, "aborted", N1, N2), "f_0": (4, "forced", N1, N2),
    "g_0": (5, "natural", N1, Q), "h_0": (2, "forced", N1, Q), "i_0": (1, "swept", N1, Q),
    "j_0": (0, "forced", Q, N2), "k_0": (0, "aborted", Q, N2), "l_0": (3, None, N1, N2),
}
FAIL = []
with tempfile.TemporaryDirectory() as td:
    def fresh():
        p = os.path.join(td, "submission.json")
        json.dump({k.split("_")[0]: [{"attempt_1": N1, "attempt_2": N2}] for k in CASES}, open(p, "w"))
        return p
    votes = {k: v for k, (v, _, _, _) in CASES.items() if v > 0}
    modes = {k: m for k, (_, m, _, _) in CASES.items() if m is not None}
    answers = {k: Q for k in CASES}
    p = fresh()
    ch = qp.merge(p, answers, votes, modes)
    sub = json.load(open(p))
    for k, (v, m, a1, a2) in CASES.items():
        e = sub[k.split("_")[0]][0]
        ok = e["attempt_1"] == a1 and e["attempt_2"] == a2
        print(("PASS " if ok else "FAIL ") + f"votes {v} mode {m}: attempts {e['attempt_1']} / {e['attempt_2']}")
        if not ok:
            FAIL.append(k)
    exp_changed = sum(1 for k, (v, m, a1, a2) in CASES.items() if (a1, a2) != (N1, N2))
    print(("PASS " if ch == exp_changed else "FAIL ") + f"changed count {ch} == {exp_changed}")
    if ch != exp_changed:
        FAIL.append("count")
    # identical to v5 wherever votes < 3 (the only tier v6 routes with route_votes 3)
    lo = {k for k, (v, *_ ) in CASES.items() if v < 3}
    p5 = fresh(); v5.merge(p5, {k: Q for k in lo}, votes); s5 = json.load(open(p5))
    p6 = fresh(); qp.merge(p6, {k: Q for k in lo}, votes, modes); s6 = json.load(open(p6))
    same = s5 == s6
    print(("PASS " if same else "FAIL ") + "v6 merge == v5 merge for every output below 3 votes")
    if not same:
        FAIL.append("v5-equivalence")
    # modes omitted: the conservative default keeps every 3+-vote attempt_2
    p = fresh(); qp.merge(p, answers, votes); sub = json.load(open(p))
    ok = all(sub[k.split("_")[0]][0]["attempt_2"] == N2 for k, (v, *_ ) in CASES.items() if v >= 3)
    print(("PASS " if ok else "FAIL ") + "modes=None keeps every 3+-vote attempt_2")
    if not ok:
        FAIL.append("default")
print("RESULT", "ALL PASS" if not FAIL else f"FAILED: {FAIL}")
sys.exit(1 if FAIL else 0)
