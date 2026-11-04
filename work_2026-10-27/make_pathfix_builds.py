"""v7.3p / v7.3p T1.0 / v7.4p / v7.4p T1.0 (10-31): v73_build / v73t_build / v74_build / v74t_build with the competition data path resolved at run time.

Why: on 10-31 three Kaggle GPU runs saw two input layouts. v73's host had /kaggle/input/competitions/<slug> (the path
every build hard-codes); v74's host and the rows8 bench's host had /kaggle/input/<slug> (old layout: v74 died in cell 8
with FileNotFoundError, rows8 found the file through its glob fallback). A scoring rerun on an old-layout host would
fail the same way, so a submission of v73 can ERROR at random.

The patch, and nothing else (checked below, cell by cell, against the source build):
  * cell 1: a resolver block right after the global_end_time line: /tmp/arc_comp -> the first of
    /kaggle/input/competitions/<slug>, /kaggle/input/<slug>, /kaggle/input/*[/*]/ that holds arc-agi_test_challenges.json;
  * cells 5, 6, 8, 11: "/kaggle/input/competitions/arc-prize-2026-arc-agi-2" -> "/tmp/arc_comp" (8 literals);
  * cell 11: both qwen_extra strings get --tasks /tmp/arc_comp/<test or eval file>, because qwen_phase.py (cell 9, its
    sha must not change) hard-codes the competition path but honours --tasks;
  * cell 9 (the embedded qwen_phase.py) and every other cell: byte-identical. kernel-metadata.json: the source's, apart
    from "id" and "title".

  python work_2026-10-27/make_pathfix_builds.py            # (re)build both, then check
  python work_2026-10-27/make_pathfix_builds.py --check    # check the dirs as they are
CPU only; no Kaggle call.
"""
import argparse, hashlib, json, os, re, shutil, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
NB = "arc-agi2-hybrid-v4.ipynb"
OLD = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2"
NEW = "/tmp/arc_comp"
BUILDS = {"v73p_build": ("v73_build", "arc-agi2-hybrid-v73p"), "v73tp_build": ("v73t_build", "arc-agi2-hybrid-v73tp"),
          "v74p_build": ("v74_build", "arc-agi2-hybrid-v74p"), "v74tp_build": ("v74t_build", "arc-agi2-hybrid-v74tp")}
ANCHOR = "global_end_time = time.time() + 12 * 3600 - 600\n"
RESOLVER = '''
# v7.3p (10-31): some Kaggle hosts mount the competition at /kaggle/input/competitions/<slug>, others (the v7.4 commit
# and the rows8 bench on 10-31) at /kaggle/input/<slug>. Every competition path below reads /tmp/arc_comp, a symlink to
# the directory that holds the files (qwen_phase.py gets it through --tasks).
import os as _os, glob as _glob
_cands = ["/kaggle/input/competitions/arc-prize-2026-arc-agi-2", "/kaggle/input/arc-prize-2026-arc-agi-2"]
_cands += sorted(_os.path.dirname(_p) for _p in _glob.glob("/kaggle/input/*/arc-agi_test_challenges.json")
                 + _glob.glob("/kaggle/input/*/*/arc-agi_test_challenges.json"))
_comp = next((_c for _c in _cands if _os.path.isfile(_os.path.join(_c, "arc-agi_test_challenges.json"))), _cands[0])
if _os.path.islink("/tmp/arc_comp"):
    _os.remove("/tmp/arc_comp")
_os.symlink(_comp, "/tmp/arc_comp")
print(f"competition data: {_comp} (as /tmp/arc_comp)")
'''
TB = " --tb-patch /kaggle/working/thinking_budget_state_patched.py\""
QX_RERUN = ('qwen_end, qwen_extra = global_end_time - 600, "--route-order r1 --inline-commit' + TB,
            " --tasks /tmp/arc_comp/arc-agi_test_challenges.json")
QX_COMMIT = ('--abort-at 6144 --route-order r1 --inline-commit' + TB,
             " --tasks /tmp/arc_comp/arc-agi_evaluation_challenges.json")
LITERALS = {5: 2, 6: 2, 8: 3, 11: 1}


def src(c):
    s = c["source"]
    return s if isinstance(s, str) else "".join(s)


def load(d):
    return json.loads(open(os.path.join(HERE, d, NB), "rb").read())


def dump(nb):
    return json.dumps(nb, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def patch(nb):
    nb = json.loads(json.dumps(nb))
    cells = nb["cells"]
    c1 = src(cells[1])
    assert c1.count(ANCHOR) == 1, "cell 1 anchor"
    cells[1]["source"] = c1.replace(ANCHOR, ANCHOR + RESOLVER)
    for i, n in LITERALS.items():
        s = src(cells[i])
        assert s.count(OLD) == n, f"cell {i}: {s.count(OLD)} literals, expected {n}"
        s = s.replace(OLD, NEW)
        if i == 11:
            for old_tail, add in (QX_RERUN, QX_COMMIT):
                assert s.count(old_tail) == 1, f"cell 11 qwen_extra tail {old_tail[:40]}"
                s = s.replace(old_tail, old_tail[:-1] + add + '"')
        cells[i]["source"] = s
    return nb


def sim_resolver():
    """run the resolver block against fake /kaggle/input trees: new layout, old layout, both, nested, none"""
    out = []
    for name, dirs in [("new", ["competitions/arc-prize-2026-arc-agi-2"]), ("old", ["arc-prize-2026-arc-agi-2"]),
                       ("both", ["competitions/arc-prize-2026-arc-agi-2", "arc-prize-2026-arc-agi-2"]),
                       ("nested", ["x/y"]), ("none", [])]:
        with tempfile.TemporaryDirectory() as t:
            root, link = os.path.join(t, "input"), os.path.join(t, "arc_comp")
            os.makedirs(root)
            for d in dirs:
                os.makedirs(os.path.join(root, d))
                open(os.path.join(root, d, "arc-agi_test_challenges.json"), "w").write("{}")
            code = RESOLVER.replace("/kaggle/input", root.replace("\\", "/")).replace("/tmp/arc_comp", link.replace("\\", "/"))
            g = {}
            try:
                exec(compile(code, "resolver", "exec"), g)
                got = os.path.relpath(os.readlink(link), root).replace("\\", "/")
            except OSError as e:  # Windows without symlink rights: still check the choice
                got = "chose " + os.path.relpath(g.get("_comp", "?"), root).replace("\\", "/") + f" (symlink: {e.winerror if hasattr(e, 'winerror') else e})"
            want = {"new": "competitions/arc-prize-2026-arc-agi-2", "old": "arc-prize-2026-arc-agi-2",
                    "both": "competitions/arc-prize-2026-arc-agi-2", "nested": "x/y",
                    "none": "competitions/arc-prize-2026-arc-agi-2"}[name]
            ok = got == want or got.startswith("chose " + want + " ")
            out.append((ok, f"resolver on a '{name}' layout -> {got} (want {want})"))
    return out


def check(dst):
    base, slug = BUILDS[dst]
    a, b = load(base), load(dst)
    res = []
    res.append((dump(b) == dump(patch(a)), f"{dst} == patch({base}) byte for byte"))
    ca, cb = a["cells"], b["cells"]
    same = [i for i in range(len(ca)) if ca[i] == cb[i]]
    res.append((len(ca) == len(cb) and set(range(len(ca))) - set(same) == {1, 5, 6, 8, 11},
                f"changed cells {sorted(set(range(len(ca))) - set(same))} (want [1, 5, 6, 8, 11])"))
    res.append((hashlib.sha256(src(ca[9]).encode()).hexdigest() == hashlib.sha256(src(cb[9]).encode()).hexdigest(),
                "cell 9 (embedded qwen_phase.py) byte-identical"))
    left = [i for i, c in enumerate(cb) if i not in (1, 9) and OLD in src(c)]
    res.append((not left, f"no hard-coded competition path outside cells 1 and 9 (left: {left})"))
    for i in (1, 8, 11):
        s = src(cb[i])
        try:
            compile(s, f"cell {i}", "exec")
            res.append((True, f"cell {i} compiles"))
        except SyntaxError as e:
            res.append((False, f"cell {i} SyntaxError {e}"))
    for i in (5, 6):  # %%writefile cells: the file body
        body = src(cb[i]).split("\n", 1)[1]
        try:
            compile(body, f"cell {i}", "exec")
            res.append((True, f"cell {i} file body compiles"))
        except SyntaxError as e:
            res.append((False, f"cell {i} SyntaxError {e}"))
    s11 = src(cb[11])
    m = re.findall(r'qwen_extra = .*?, "([^"]*)"', s11)
    res.append((len(m) == 2 and m[0].endswith("--tasks /tmp/arc_comp/arc-agi_test_challenges.json")
                and m[1].endswith("--tasks /tmp/arc_comp/arc-agi_evaluation_challenges.json"),
                "qwen_extra: rerun -> test file, commit -> eval file"))
    ma = json.load(open(os.path.join(HERE, base, "kernel-metadata.json")))
    mb = json.load(open(os.path.join(HERE, dst, "kernel-metadata.json")))
    res.append((mb["id"] == f"eeshsaxena/{slug}" and mb["title"] == slug and
                {k: v for k, v in ma.items() if k not in ("id", "title")} ==
                {k: v for k, v in mb.items() if k not in ("id", "title")}, "kernel-metadata.json == source's apart from id/title"))
    h = hashlib.sha256(open(os.path.join(HERE, dst, NB), "rb").read()).hexdigest()
    return res, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if not a.check:
        for dst, (base, slug) in BUILDS.items():
            os.makedirs(os.path.join(HERE, dst), exist_ok=True)
            open(os.path.join(HERE, dst, NB), "wb").write(dump(patch(load(base))))
            m = json.load(open(os.path.join(HERE, base, "kernel-metadata.json")))
            m["id"], m["title"] = f"eeshsaxena/{slug}", slug
            json.dump(m, open(os.path.join(HERE, dst, "kernel-metadata.json"), "w", encoding="utf-8"), indent=2)
    fails, recs = 0, {}
    for ok, msg in sim_resolver():
        print(("PASS " if ok else "FAIL ") + msg)
        fails += not ok
    for dst in BUILDS:
        res, h = check(dst)
        for ok, msg in res:
            print(("PASS " if ok else "FAIL ") + f"{dst}: {msg}")
            fails += not ok
        print(f"     {dst}: {NB} sha {h[:8]} ({h})")
        recs[dst] = {"dir": f"work_2026-10-27/{dst}", "source": BUILDS[dst][0], "slug": f"eeshsaxena/{BUILDS[dst][1]}",
                     "notebook_sha256": h}
    if not fails:  # saturday_go.py check_dir reads this record for the PATHFIX builds (make_saturday_builds rewrites its own)
        json.dump({"builds": recs}, open(os.path.join(HERE, "pathfix_builds.json"), "w", encoding="utf-8"), indent=1)
    print("RESULT ALL PASS" if not fails else f"RESULT {fails} FAIL")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
