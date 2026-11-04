"""WP-1 (GOLD2_PLAN sections 5.1, 5.2.4, 5.4): prebuild the Saturday 10-31 candidate notebooks with build_hybrid.py,
each in its own dir with its OWN kernel slug (critic 5.1: two versions of the v4b kernel never run at once). CPU only,
no Kaggle call, nothing pushed. X1-T (critic 5.2.1): the four T builds are the same four at QWEN_TEMP=1.0.

  python work_2026-10-27/make_saturday_builds.py               # build all eight, then verify them
  python work_2026-10-27/make_saturday_builds.py --check-only  # verify the dirs as they are (run right before a push)

Builds (cwd work_2026-10-07/hybrid; T_SWITCH_MIN=420 MAX_BATCHED=0 always; every other build flag cleared):
  v73_build        ROUTE_ORDER=r1 INLINE_COMMIT=1                        eeshsaxena/arc-agi2-hybrid-v73
  v74_build        ROUTE_ORDER=r1 INLINE_COMMIT=1 ROWS8=1                eeshsaxena/arc-agi2-hybrid-v74
  v73notb_build    ROUTE_ORDER=r1                                        eeshsaxena/arc-agi2-hybrid-v73notb
  v74notb_build    ROUTE_ORDER=r1 ROWS8=1                                eeshsaxena/arc-agi2-hybrid-v74notb
  v73t_build       ROUTE_ORDER=r1 INLINE_COMMIT=1 QWEN_TEMP=1.0          eeshsaxena/arc-agi2-hybrid-v73t
  v74t_build       ROUTE_ORDER=r1 INLINE_COMMIT=1 ROWS8=1 QWEN_TEMP=1.0  eeshsaxena/arc-agi2-hybrid-v74t
  v73notb_t_build  ROUTE_ORDER=r1 QWEN_TEMP=1.0                          eeshsaxena/arc-agi2-hybrid-v73notbt
  v74notb_t_build  ROUTE_ORDER=r1 ROWS8=1 QWEN_TEMP=1.0                  eeshsaxena/arc-agi2-hybrid-v74notbt
build_hybrid.py writes hybrid_nb/ each time: its two files are saved first and written back at the end (sha checked);
hybrid_nb_b/ is never written. kernel-metadata.json = hybrid_nb_b's, byte for byte, apart from "id" and "title".
Checks per build (any FAIL -> exit 1):
  * the embedded qwen_phase.py (cell text after the %%writefile line) == work_2026-10-07/hybrid/qwen_phase.py byte for
    byte (and == the rehearsal kit's, gold_rental/kit_v73/build_info.json); T builds: that file with the request body's
    temperature 0.6 -> 1.0 and the one QWEN_TEMP log line after 'model ...', nothing else (both reverted: == the file and
    the kit's); TB builds: the holder cell, executed into a temp file, writes the TB_PATCHED_SHA holder (== the forge
    file == the kit's); noTB builds: no holder cell and no --inline-commit / --tb-patch anywhere;
  * cell by cell vs version 7 (v7_snapshot/hybrid_nb_b_v7 == hybrid_nb_b): which cells changed and how; the run cell
    differs from version 7's only in the two qwen_extra strings; notebook and cell metadata unchanged;
  * both qwen_extra strings parse with the embedded qwen_phase.py's own argparse: rerun = defaults + the build's flags,
    commit = version 7's commit args (parsed by the same argparse) + the build's flags;
  * pairs: v74 == v73 and v74notb == v73notb apart from cell 5; v73 vs v73notb = the holder cell + the TB flags only;
  * v73_build's notebook == the rehearsal kit's v7.3 notebook (same sha: the rehearsal runs exactly this build);
  * T twins: each T build == its T 0.6 twin apart from the qwen_phase cell (the temperature + the log line only), and its
    kernel-metadata.json == the twin's apart from "id" and "title" (byte for byte otherwise).
Writes work_2026-10-27/saturday_builds.json (the record behind SATURDAY_BUILDS.md) and prints a summary.
"""
import argparse, difflib, hashlib, importlib.util, json, os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
HY = os.path.join(ROOT, "work_2026-10-07", "hybrid")
QP = os.path.join(HY, "qwen_phase.py")
NB_NAME = "arc-agi2-hybrid-v4.ipynb"
NB7 = os.path.join(HERE, "v7_snapshot", "hybrid_nb_b_v7", NB_NAME)
NB_B, META_B = os.path.join(HY, "hybrid_nb_b", NB_NAME), os.path.join(HY, "hybrid_nb_b", "kernel-metadata.json")
QP7 = os.path.join(HERE, "v7_snapshot", "qwen_phase.py")
TB_FILE = os.path.join(HERE, "forge", "outside-in", "thinking_budget_state_patched.py")
TB_PATCHED_SHA = "3e93158af60ff646a5083a68400347e32ac61b4c5f9e3af91386b8077efcdbf0"
TB_DST = "/kaggle/working/thinking_budget_state_patched.py"
KIT_INFO = os.path.join(HERE, "gold_rental", "kit_v73", "build_info.json")
BUILDS = [("v73_build", {"ROUTE_ORDER": "r1", "INLINE_COMMIT": "1"}, "arc-agi2-hybrid-v73"),
          ("v74_build", {"ROUTE_ORDER": "r1", "INLINE_COMMIT": "1", "ROWS8": "1"}, "arc-agi2-hybrid-v74"),
          ("v73notb_build", {"ROUTE_ORDER": "r1"}, "arc-agi2-hybrid-v73notb"),
          ("v74notb_build", {"ROUTE_ORDER": "r1", "ROWS8": "1"}, "arc-agi2-hybrid-v74notb")]
# X1-T (critic 5.2.1): the same four at QWEN_TEMP=1.0, each with its T 0.6 twin
BUILDS += [("v73t_build", {"ROUTE_ORDER": "r1", "INLINE_COMMIT": "1", "QWEN_TEMP": "1.0"}, "arc-agi2-hybrid-v73t"),
           ("v74t_build", {"ROUTE_ORDER": "r1", "INLINE_COMMIT": "1", "ROWS8": "1", "QWEN_TEMP": "1.0"},
            "arc-agi2-hybrid-v74t"),
           ("v73notb_t_build", {"ROUTE_ORDER": "r1", "QWEN_TEMP": "1.0"}, "arc-agi2-hybrid-v73notbt"),
           ("v74notb_t_build", {"ROUTE_ORDER": "r1", "ROWS8": "1", "QWEN_TEMP": "1.0"}, "arc-agi2-hybrid-v74notbt")]
T_TWIN = {"v73t_build": "v73_build", "v74t_build": "v74_build", "v73notb_t_build": "v73notb_build",
          "v74notb_t_build": "v74notb_build"}
QT_LOG = '    log("QWEN_TEMP: temperature %s on every request (version 7: 0.6; top_p 0.95, top_k 20 unchanged)")'
QT_BODY = re.compile(r'^        body = \{"model": "qwen38", "prompt": prompt, "max_tokens": max_tokens, "temperature": '
                     r'([0-9.]+), "top_p": 0\.95,$')
MODEL_LOG = '    log(f"model {model_dir}; tasks {tasks_path}'
CLEAR = ("HARNESS", "HARNESS_SRC", "A_MIN_CELLS", "ROWS8", "ROUTE_ORDER", "PREFIX_CACHE", "FP8CFG", "INLINE_COMMIT", "TB_SRC",
         "QWEN_TEMP")
RERUN_RE = re.compile(r'if rerun_mode:\n\s+qwen_end, qwen_extra = global_end_time - 600, "([^"]*)"')
COMMIT_RE = re.compile(r'qwen_end, qwen_extra = min\(global_end_time - 600, time\.time\(\) \+ 40 \* 60\), "([^"]*)"')
WF_QP = "%%writefile qwen_phase.py\n"
rb = lambda p: open(p, "rb").read()  # noqa: E731
sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])  # noqa: E731
FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (": " + str(detail)[:400] if detail != "" else ""), flush=True)
    if not ok:
        FAILS.append(name)
    return ok


def flags_of(flags):
    """the build flags -> the text build_hybrid.py appends to both qwen_extra strings"""
    x = [f"--route-order {flags['ROUTE_ORDER']}"] if flags.get("ROUTE_ORDER") else []
    return " ".join(x + ([f"--inline-commit --tb-patch {TB_DST}"] if flags.get("INLINE_COMMIT") == "1" else []))


def build(name, flags, slug):
    env = {k: v for k, v in os.environ.items() if k not in CLEAR}
    env.update(T_SWITCH_MIN="420", MAX_BATCHED="0", **flags)
    out_nb = os.path.join(HY, "hybrid_nb", NB_NAME)
    if os.path.exists(out_nb):
        os.remove(out_nb)
    r = subprocess.run([sys.executable, "build_hybrid.py"], cwd=HY, env=env, capture_output=True, text=True)
    assert r.returncode == 0 and os.path.exists(out_nb), (name, r.stdout[-500:], r.stderr[-1500:])
    d = os.path.join(HERE, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, NB_NAME), "wb") as f:
        f.write(rb(out_nb))
    meta = rb(META_B).decode("utf-8")
    for old, new in (('"id": "eeshsaxena/arc-agi2-hybrid-v4b"', f'"id": "eeshsaxena/{slug}"'),
                     ('"title": "arc-agi2-hybrid-v4b"', f'"title": "{slug}"')):
        assert meta.count(old) == 1, old
        meta = meta.replace(old, new)
    with open(os.path.join(d, "kernel-metadata.json"), "wb") as f:
        f.write(meta.encode("utf-8"))
    return r.stdout.strip()


class _Stop(Exception):
    pass


def parsed(mod, argv):
    """vars() of qwen_phase.main()'s argparse result for argv, or the SystemExit text when argparse refuses it"""
    orig = argparse.ArgumentParser.parse_args

    def grab(self, *a, **k):
        raise _Stop(orig(self, *a, **k))
    argparse.ArgumentParser.parse_args, old = grab, sys.argv
    sys.argv = ["qwen_phase.py"] + argv
    try:
        mod.main()
    except _Stop as s:
        return vars(s.args[0])
    except SystemExit as e:
        return f"argparse refused it (exit {e.code})"
    finally:
        argparse.ArgumentParser.parse_args, sys.argv = orig, old
    return "main() returned without parsing"


def cell_diff(a, b):
    """'+N/-M lines' from cell source a to cell source b"""
    p = m = 0
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a.split("\n"), b.split("\n"), autojunk=False).get_opcodes():
        if op != "equal":
            m, p = m + i2 - i1, p + j2 - j1
    return f"+{p}/-{m} lines"


def qwen_temp_diff(base, emb, tv):
    """X1-T: emb == base with the request body's temperature 0.6 -> tv and ONE QWEN_TEMP log line right after
    'model ...', nothing else (build_hybrid.py QWEN_TEMP) -> (ok, emb with both reverted, the non-equal opcodes)"""
    A, B = base.split("\n"), emb.split("\n")
    ops = [o for o in difflib.SequenceMatcher(None, A, B, autojunk=False).get_opcodes() if o[0] != "equal"]
    rep = [o for o in ops if o[0] == "replace" and o[2] - o[1] == 1 and o[4] - o[3] == 1 and QT_BODY.match(A[o[1]])
           and QT_BODY.match(A[o[1]]).group(1) == "0.6"
           and B[o[3]] == A[o[1]].replace('"temperature": 0.6,', f'"temperature": {tv},')]
    ins = [o for o in ops if o[0] == "insert" and o[4] - o[3] == 1 and B[o[3]] == QT_LOG % tv
           and A[o[1] - 1].startswith(MODEL_LOG)]
    body = f'"temperature": {tv}, "top_p": 0.95,'
    rev = emb.replace("\n" + QT_LOG % tv, "", 1).replace(body, '"temperature": 0.6, "top_p": 0.95,', 1)
    ok = len(ops) == 2 and len(rep) == 1 and len(ins) == 1 and emb.count(QT_LOG % tv) == emb.count(body) == 1
    return ok and rev == base, rev, ops


def verify(name, flags, slug, td, kit):
    d = os.path.join(HERE, name)
    tb, rows8 = flags.get("INLINE_COMMIT") == "1", flags.get("ROWS8") == "1"
    tv = repr(float(flags["QWEN_TEMP"])) if flags.get("QWEN_TEMP") else None  # X1-T: the embedded temperature
    nbb = rb(os.path.join(d, NB_NAME))
    nb, nb7 = json.loads(nbb), json.loads(rb(NB7))
    c, c7 = nb["cells"], nb7["cells"]
    rec = {"dir": f"work_2026-10-27/{name}", "flags": " ".join(f"{k}={v}" for k, v in
                                                               dict(T_SWITCH_MIN="420", MAX_BATCHED="0", **flags).items()),
           "slug": f"eeshsaxena/{slug}", "notebook_sha256": sha(nbb), "notebook_bytes": len(nbb), "cells": len(c)}
    # kernel-metadata: hybrid_nb_b's with id + title only
    m, mb = json.loads(rb(os.path.join(d, "kernel-metadata.json"))), json.loads(rb(META_B))
    check(f"{name}: kernel-metadata == hybrid_nb_b's apart from id/title = {slug}",
          m == dict(mb, id=f"eeshsaxena/{slug}", title=slug) and m["code_file"] == NB_NAME and m["is_private"] is True
          and m["enable_internet"] is False and m["machine_shape"] == "NvidiaL4", {k: m[k] for k in ("id", "title")})
    rec["kernel_metadata_sha256"] = sha(rb(os.path.join(d, "kernel-metadata.json")))
    # the embedded qwen_phase.py
    qcells = [i for i, x in enumerate(c) if src(x).startswith(WF_QP)]
    qtext = src(c[qcells[0]])[len(WF_QP):].encode("utf-8") if len(qcells) == 1 else b""
    rec["qwen_phase_cell"], rec["qwen_phase_sha256"] = (qcells[0] if qcells else None), sha(qtext)
    if tv is None:
        qbase = qtext
        check(f"{name}: embedded qwen_phase.py == work_2026-10-07/hybrid/qwen_phase.py byte for byte", qtext == rb(QP),
              f"cell {qcells}, sha {sha(qtext)[:16]} vs file {sha(rb(QP))[:16]}")
    else:  # X1-T: the file with the request temperature 0.6 -> tv and the QWEN_TEMP log line, nothing else
        ok, rev, ops = qwen_temp_diff(rb(QP).decode("utf-8"), qtext.decode("utf-8"), tv)
        qbase = rev.encode("utf-8")
        rec["qwen_temp"], rec["qwen_phase_base_sha256"] = float(tv), sha(qbase)
        check(f"{name}: embedded qwen_phase.py == work_2026-10-07/hybrid/qwen_phase.py with the request body's temperature "
              f"0.6 -> {tv} and one QWEN_TEMP log line after 'model ...', nothing else (both reverted: byte for byte the "
              "file)", ok and qbase == rb(QP), f"cell {qcells}, sha {sha(qtext)[:16]}, reverted {sha(qbase)[:16]} vs file "
              f"{sha(rb(QP))[:16]}, opcodes {ops}")
    if kit:
        check(f"{name}: embedded qwen_phase.py sha" + (" (temperature + log line reverted)" if tv else "")
              + " == the rehearsal kit's (kit_v73/build_info.json)",
              sha(qbase) == kit["qwen_phase_sha256"], kit["qwen_phase_sha256"][:16])
    # the holder cell (TB) / no TB trace (noTB)
    hcells = [i for i, x in enumerate(c) if "_TB = " in src(x)]
    run_i = len(c) - 1
    run = src(c[run_i])
    if tb:
        hw = os.path.join(td, f"{name}_holder.py")
        try:
            exec(compile(src(c[hcells[0]]).replace(TB_DST, hw.replace("\\", "/")), "holder_cell", "exec"), {})
            hsha = sha(rb(hw))
        except Exception as e:
            hsha = f"not written: {e!r}"[:120]
        rec["holder_cell"], rec["holder_sha256"] = (hcells[0] if hcells else None), hsha
        rec["holder_bytes"] = os.path.getsize(hw) if os.path.exists(hw) else None
        check(f"{name}: one holder cell right before the run cell; executed, it writes the TB_PATCHED_SHA holder "
              "(== the forge file" + (" == the kit's)" if kit else ")"),
              hcells == [run_i - 1] and hsha == TB_PATCHED_SHA == sha(rb(TB_FILE))
              and (not kit or kit["tb_patched_sha256"] == hsha), (hcells, hsha[:16]))
    else:
        rec["holder_cell"] = rec["holder_sha256"] = None
        check(f"{name}: noTB: no holder cell, no --inline-commit / --tb-patch in any cell but qwen_phase.py's own",
              not hcells and not any(x in src(cc) for cc in c if not src(cc).startswith(WF_QP)
                                     for x in ("--inline-commit", "--tb-patch")), hcells)
    # cell by cell vs version 7 (11 cells: 0-8 NVARC, 9 qwen_phase.py, 10 run)
    check(f"{name}: version 7 reference: v7_snapshot/hybrid_nb_b_v7 == hybrid_nb_b byte for byte, its cell 9 == "
          "v7_snapshot/qwen_phase.py", rb(NB7) == rb(NB_B) and src(c7[9]).encode("utf-8") == WF_QP.encode() + rb(QP7))
    pairs = [(i, i) for i in range(10)] + [(run_i, 10)]
    diff = []
    for i, j in pairs:
        if c[i] == c7[j]:
            continue
        what = {5: "arc_solver.py (ROWS8 patch)", 10: "run cell",
                9: "qwen_phase.py (version 7 -> current" + (f" + QWEN_TEMP {tv})" if tv else ")")}.get(j, "?")
        diff.append(f"cell {i}" + (f" (v7 cell {j})" if i != j else "") + f": {what}, {cell_diff(src(c7[j]), src(c[i]))}")
    if tb:
        diff.append(f"cell {run_i - 1}: NEW holder cell ({len(src(c[run_i - 1]))} chars, writes {TB_DST})")
    rec["diff_vs_v7"] = diff
    same = [i for i, j in pairs if c[i] == c7[j]]
    want_changed = {9, run_i} | ({5} if rows8 else set())
    check(f"{name}: {len(c)} cells (version 7: 11); changed vs version 7 exactly cells {sorted(want_changed)}"
          + (f" + the new holder cell {run_i - 1}" if tb else ""),
          len(c) == 11 + tb and set(i for i, _ in pairs) - set(same) == want_changed, diff)
    check(f"{name}: notebook metadata and every paired cell's non-source fields == version 7's",
          {k: v for k, v in nb.items() if k != "cells"} == {k: v for k, v in nb7.items() if k != "cells"}
          and all({k: v for k, v in c[i].items() if k != "source"} == {k: v for k, v in c7[j].items() if k != "source"}
                  for i, j in pairs))
    if rows8:
        try:
            compile(src(c[5]).split("\n", 1)[1], "arc_solver.py", "exec")
            ok = True
        except SyntaxError as e:
            ok = repr(e)
        check(f"{name}: cell 5 (ROWS8 arc_solver.py) compiles and carries rows8_batches / rows8_dfs",
              ok is True and "def rows8_batches(" in src(c[5]) and "def rows8_dfs(" in src(c[5]), ok)
    # the run cell: only the two qwen_extra strings differ from version 7's
    x = flags_of(flags)
    r7, k7 = RERUN_RE.search(src(c7[10])).group(1), COMMIT_RE.search(src(c7[10])).group(1)
    rr, kk = RERUN_RE.findall(run), COMMIT_RE.findall(run)
    rec["rerun_qwen_extra"], rec["commit_qwen_extra"] = (rr[0] if rr else None), (kk[0] if kk else None)
    want_r, want_k = (r7 + " " if r7 else "") + x, k7.rstrip() + " " + x
    check(f"{name}: run cell == version 7's apart from the two qwen_extra strings, each + '{x}'",
          rr == [want_r] and kk == [want_k] and run.replace(f'"{want_r}"', f'"{r7}"', 1).replace(f'"{want_k}"', f'"{k7}"', 1)
          == src(c7[10]), (rr, kk))
    # both strings through the embedded qwen_phase.py's own argparse
    qf = os.path.join(td, f"qp_{name}.py")
    with open(qf, "wb") as f:
        f.write(qtext)
    spec = importlib.util.spec_from_file_location(f"qp_{name}", qf)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    base = ["--end-time", "0"]
    dflt, a_r, a_k = parsed(mod, base), parsed(mod, base + (rr[0] if rr else "").split()), \
        parsed(mod, base + (kk[0] if kk else "").split() + ["--model-dir", "/tmp/qwen"])
    a_k7 = parsed(mod, base + k7.split() + ["--model-dir", "/tmp/qwen"])
    new = {"route_order": flags.get("ROUTE_ORDER", "v7"), "inline_commit": tb, "tb_patch": TB_DST}
    ok_r = isinstance(a_r, dict) and a_r == dict(dflt, **new)
    ok_k = isinstance(a_k, dict) and isinstance(a_k7, dict) and a_k == dict(a_k7, **new)
    pick = lambda a: {k: a[k] for k in ("route_order", "inline_commit", "tb_patch", "max_outputs", "probe", "abort_at",
                                       "sweep_margin", "admit_margin", "min_start", "max_num_batched_tokens",
                                       "harness", "prefix_cache")} if isinstance(a, dict) else a  # noqa: E731
    rec["argparse_rerun"], rec["argparse_commit"] = pick(a_r), pick(a_k)
    check(f"{name}: rerun qwen_extra parses with the embedded qwen_phase.py's argparse == defaults + {new}", ok_r,
          pick(a_r))
    check(f"{name}: commit qwen_extra parses == version 7's commit args (same argparse) + {new}", ok_k, pick(a_k))
    if kit and name == "v73_build":
        rec["kit_v73_notebook_sha256"] = kit["build_v73"]["notebook_sha256"]
        check("v73_build notebook == the rehearsal kit's v7.3 notebook (kit_v73/build_info.json build_v73)",
              sha(nbb) == kit["build_v73"]["notebook_sha256"] and kk[:1] == [kit["build_v73"]["commit_extra"]],
              kit["build_v73"]["notebook_sha256"][:16])
    return rec, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true", help="verify the eight dirs as they are, build nothing")
    a = ap.parse_args()
    qp0 = sha(rb(QP))
    kit = json.load(open(KIT_INFO)) if os.path.exists(KIT_INFO) else None
    hb = {n: rb(os.path.join(HY, "hybrid_nb_b", n)) for n in (NB_NAME, "kernel-metadata.json")}
    stdout = {}
    if not a.check_only:
        saved = {n: rb(os.path.join(HY, "hybrid_nb", n)) for n in (NB_NAME, "kernel-metadata.json")}
        print("hybrid_nb/ saved:", {n: sha(b)[:16] for n, b in saved.items()})
        try:
            for name, flags, slug in BUILDS:
                stdout[name] = build(name, flags, slug)
                print(stdout[name])
        finally:
            for n, b in saved.items():
                with open(os.path.join(HY, "hybrid_nb", n), "wb") as f:
                    f.write(b)
        check("hybrid_nb/ restored to its pre-build content (both files, sha)",
              all(rb(os.path.join(HY, "hybrid_nb", n)) == b for n, b in saved.items()),
              {n: sha(b)[:16] for n, b in saved.items()})
    check("hybrid_nb_b/ untouched (version 7 snapshot, both files)",
          all(rb(os.path.join(HY, "hybrid_nb_b", n)) == b for n, b in hb.items())
          and hb[NB_NAME] == rb(NB7) and hb["kernel-metadata.json"] == rb(os.path.join(HERE, "v7_snapshot",
                                                                                     "hybrid_nb_b_v7",
                                                                                     "kernel-metadata.json")))
    recs, cells = {}, {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        for name, flags, slug in BUILDS:
            recs[name], cells[name] = verify(name, flags, slug, td, kit)
            if name in stdout:
                recs[name]["build_stdout"] = stdout[name]
    c3, c4, n3, n4 = cells["v73_build"], cells["v74_build"], cells["v73notb_build"], cells["v74notb_build"]
    check("v74 == v73 and v74notb == v73notb apart from cell 5 (the ROWS8 patch); cell 5 equal in v74 and v74notb",
          len(c3) == len(c4) and all(c3[i] == c4[i] for i in range(len(c3)) if i != 5) and c3[5] != c4[5]
          and len(n3) == len(n4) and all(n3[i] == n4[i] for i in range(len(n3)) if i != 5) and c4[5] == n4[5])
    tbx = " --inline-commit --tb-patch " + TB_DST
    check("v73 vs v73notb: the holder cell + ' --inline-commit --tb-patch ...' in both qwen_extra strings, nothing else",
          c3[:10] == n3[:10] and src(c3[11]).count(tbx) == 2 and src(c3[11]).replace(tbx, "") == src(n3[10]))
    slugs, fl = {n: s for n, _, s in BUILDS}, {n: f for n, f, _ in BUILDS}
    for t, n in T_TWIN.items():  # X1-T: each T build vs its T 0.6 twin
        ct, cn = cells[t], cells[n]
        jt, jn = (json.loads(rb(os.path.join(HERE, x, NB_NAME))) for x in (t, n))
        qi = [i for i, x in enumerate(cn) if src(x).startswith(WF_QP)]
        tv = repr(float(fl[t]["QWEN_TEMP"]))
        ok_c = (len(qi) == 1 and len(ct) == len(cn) and [i for i in range(len(cn)) if ct[i] != cn[i]] == qi
                and qwen_temp_diff(src(cn[qi[0]]), src(ct[qi[0]]), tv)[0]
                and {k: v for k, v in ct[qi[0]].items() if k != "source"} == {k: v for k, v in cn[qi[0]].items()
                                                                            if k != "source"}
                and {k: v for k, v in jt.items() if k != "cells"} == {k: v for k, v in jn.items() if k != "cells"})
        mt, mn = (rb(os.path.join(HERE, x, "kernel-metadata.json")) for x in (t, n))
        mt_j, mn_j = json.loads(mt), json.loads(mn)
        ok_m = (mn.replace(f'"id": "eeshsaxena/{slugs[n]}"'.encode(), f'"id": "eeshsaxena/{slugs[t]}"'.encode(), 1)
                .replace(f'"title": "{slugs[n]}"'.encode(), f'"title": "{slugs[t]}"'.encode(), 1) == mt
                and mt != mn and {k: v for k, v in mt_j.items() if k not in ("id", "title")}
                == {k: v for k, v in mn_j.items() if k not in ("id", "title")})
        recs[t]["t_twin"] = f"work_2026-10-27/{n}"
        check(f"{t} vs its T 0.6 twin {n}: cells equal apart from the qwen_phase cell (cell {qi[0] if qi else '?'}: "
              f"temperature 0.6 -> {tv} + the QWEN_TEMP log line only), notebook metadata equal; kernel-metadata.json "
              "== the twin's apart from id/title (byte for byte otherwise)", ok_c and ok_m,
              {"cells": ok_c, "metadata": ok_m, "id": mt_j.get("id"), "title": mt_j.get("title")})
    check("work_2026-10-07/hybrid/qwen_phase.py unchanged during this run", sha(rb(QP)) == qp0, qp0[:16])
    with open(os.path.join(HERE, "saturday_builds.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"qwen_phase_py_sha256": qp0, "tb_patched_sha256": TB_PATCHED_SHA,
                   "v7_notebook_sha256": sha(rb(NB7)), "builds": recs}, f, indent=1)
        f.write("\n")
    for name, r in recs.items():
        print(f"{name}: {r['slug']} nb {r['notebook_sha256']} qp {r['qwen_phase_sha256'][:16]} "
              f"holder {(r['holder_sha256'] or '-')[:16]} cells {r['cells']}"
              + (f" QWEN_TEMP {r['qwen_temp']} (reverted qp {r['qwen_phase_base_sha256'][:16]})" if "qwen_temp" in r else ""))
    print("RESULT", "ALL PASS" if not FAILS else f"FAILED: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
