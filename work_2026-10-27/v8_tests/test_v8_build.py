"""(f) The v8 builds: work_2026-10-27/v8_build (HARNESS=R) and v8a_build (HARNESS=A, A_MIN_CELLS=600), both
T_SWITCH_MIN=420, MAX_BATCHED=0, against the submitted version 7 (work_2026-10-27/v7_snapshot/hybrid_nb_b_v7), plus
scratch rebuilds. CPU only, nothing pushed. hybrid_nb/ holds whichever of the two was built last.
  * 12 cells = version 7's 11 + `%%writefile arc_code_harness.py` (byte for byte the port file) inserted before the
    qwen_phase.py cell; every other cell unchanged except cell 0's markdown note and the two qwen_extra strings;
    every cell parses / compiles (! and % lines neutralised); notebook metadata unchanged;
  * qwen_extra: rerun "--harness R", commit = version 7's smoke args + "--harness R --min-code-tasks 4 --code-caps
    2048,2048,8192 --code-answer-cap 2048"; both parse with qwen_phase's own argparse; the vLLM server command is
    version 7's in both modes;
  * hybrid_nb_b/ is exactly version 7 (nothing pushable changed), hybrid_nb/kernel-metadata.json unchanged,
    work_2026-10-27/v8_build/ holds the same notebook + hybrid_nb_b's kernel-metadata (slug v4b);
  * scratch rebuilds: HARNESS unset / off with version 7's qwen_phase.py reproduce the version-7 notebook byte for
    byte (the builder change is inert); HARNESS=R reproduces hybrid_nb; a bad HARNESS value is refused.
Run: python v8_tests/test_v8_build.py
"""
import argparse, ast, hashlib, json, os, re, shutil, subprocess, sys, tempfile, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v8_common as C  # noqa: E402

NB_HY = C.HY + "/hybrid_nb/arc-agi2-hybrid-v4.ipynb"
NB_B = C.HY + "/hybrid_nb_b/arc-agi2-hybrid-v4.ipynb"
NB7 = C.V7 + "/hybrid_nb_b_v7/arc-agi2-hybrid-v4.ipynb"
META7 = C.V7 + "/hybrid_nb_b_v7/kernel-metadata.json"
V8B = C.ROOT + "/work_2026-10-27/v8_build"
V8AB = C.ROOT + "/work_2026-10-27/v8a_build"
NB = V8B + "/arc-agi2-hybrid-v4.ipynb"
NBA = V8AB + "/arc-agi2-hybrid-v4.ipynb"
src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])  # noqa: E731
rb = lambda p: open(p, "rb").read()  # noqa: E731
sha = lambda p: hashlib.sha256(rb(p)).hexdigest()  # noqa: E731

nb8, nb7 = json.load(open(NB, encoding="utf-8")), json.load(open(NB7, encoding="utf-8"))
c8, c7 = nb8["cells"], nb7["cells"]
C.check("12 cells (version 7: 11)", len(c8) == 12 and len(c7) == 11, (len(c8), len(c7)))
C.check("cells 1-8 identical to version 7", all(c8[i] == c7[i] for i in range(1, 9)),
        [i for i in range(1, 9) if c8[i] != c7[i]])
d0 = src(c8[0]).replace(src(c7[0]), "")
C.check("cell 0: version 7's markdown + one v8 bullet", src(c8[0]).count("**v8 (`--harness R`):**") == 1
        and src(c8[0]).replace(re.search(r"4\. \*\*v8 \(`--harness R`\):\*\*[^\n]*\n", src(c8[0])).group(0), "") == src(c7[0]))
harness_src = open(C.HARNESS_SRC, encoding="utf-8").read()
qp_src = open(C.QP_V8, encoding="utf-8").read()
C.check("cell 9 == %%writefile arc_code_harness.py + the port file, byte for byte",
        src(c8[9]) == "%%writefile arc_code_harness.py\n" + harness_src,
        f"port sha256 {hashlib.sha256(harness_src.encode()).hexdigest()[:16]}")
C.check("cell 10 == %%writefile qwen_phase.py + the current source", src(c8[10]) == "%%writefile qwen_phase.py\n" + qp_src)
C.check("cell 9 / 10 metadata as version 7's writefile cell 9", {k: v for k, v in c8[9].items() if k != "source"} ==
        {k: v for k, v in c7[9].items() if k != "source"} == {k: v for k, v in c8[10].items() if k != "source"})
for i in (9, 10):
    try:
        ast.parse(src(c8[i]).split("\n", 1)[1])
        ok, err = True, ""
    except SyntaxError as e:
        ok, err = False, repr(e)
    C.check(f"cell {i} parses (writefile line stripped)", ok, err)


def neutral(s):
    out = []
    for l in s.split("\n"):
        st = l.lstrip()
        out.append(l[:len(l) - len(st)] + "pass" if st.startswith(("!", "%")) else l)
    return "\n".join(out)


for i, c in enumerate(c8):
    if c["cell_type"] != "code" or src(c).startswith("%%writefile"):
        continue
    try:
        compile(neutral(src(c)), f"cell{i}", "exec")
        ok, err = True, ""
    except SyntaxError as e:
        ok, err = False, repr(e)
    C.check(f"cell {i} compiles (! and % neutralised)", ok, err)
s11, s10_7 = src(c8[11]), src(c7[10])
rer = re.search(r'if rerun_mode:\n\s+qwen_end, qwen_extra = global_end_time - 600, "([^"]*)"', s11)
com = re.search(r'qwen_end, qwen_extra = min\(global_end_time - 600, time.time\(\) \+ 40 \* 60\), "([^"]*)"', s11)
RER = "--harness R"
COM = ("--max-outputs 24 --min-start 600 --admit-margin 300 --probe --sweep-margin 480 --abort-at 6144 --harness R "
       "--min-code-tasks 4 --code-caps 2048,2048,8192 --code-answer-cap 2048")
C.check("rerun qwen_extra == '--harness R'", rer is not None and rer.group(1) == RER, rer.group(1) if rer else "?")
C.check("commit qwen_extra == version 7's smoke args + harness flags", com is not None and com.group(1) == COM,
        com.group(1) if com else "?")
com7 = re.search(r'40 \* 60\), "([^"]*)"', s10_7).group(1)
C.check("version 7 commit args are a prefix of v8's", COM.startswith(com7.strip()) and com7.strip() ==
        "--max-outputs 24 --min-start 600 --admit-margin 300 --probe --sweep-margin 480 --abort-at 6144", com7)
C.check("cell 11 == version 7 cell 10 apart from the two qwen_extra strings",
        s11.replace('"' + RER + '"', '""').replace(COM + '"', com7.strip() + ' "') == s10_7)
C.check("notebook-level metadata unchanged", {k: v for k, v in nb8.items() if k != "cells"} ==
        {k: v for k, v in nb7.items() if k != "cells"})
C.check("cell order: harness written before qwen_phase.py, both before the run cell",
        src(c8[9]).startswith("%%writefile arc_code_harness.py") and src(c8[10]).startswith("%%writefile qwen_phase.py")
        and "qwen_phase.py --end-time" in s11)

# ---- the flags through qwen_phase's own argparse; the server command
qp8, qp7 = C.load(C.QP_V8, "qp8_b"), C.load(C.QP_V7, "qp7_b")


class Stop(Exception):
    pass


def parsed(mod, argv):
    orig = argparse.ArgumentParser.parse_args

    def grab(self, *a, **k):
        raise Stop(orig(self, *a, **k))
    argparse.ArgumentParser.parse_args = grab
    old = sys.argv
    sys.argv = ["qwen_phase.py"] + argv
    try:
        mod.main()
    except Stop as s:
        return vars(s.args[0])
    finally:
        argparse.ArgumentParser.parse_args = orig
        sys.argv = old


d7, d8 = parsed(qp7, ["--end-time", "0"]), parsed(qp8, ["--end-time", "0"])
new = {k: d8[k] for k in d8 if k not in d7}
C.check("v8 defaults == version 7 defaults + the harness flags (harness off)",
        {k: d8[k] for k in d7} == d7 and new == {"harness": "off", "code_min_cells": 600, "code_caps": "32768,24576,24576,16384",
                                                 "code_budget": 110000, "code_answer_cap": 6144, "min_code_tasks": 0,
                                                 "a_turns": 12, "a_budget": 96000, "a_final_margin": 600.0,
                                                 "fp8_configs": "", "prefix_cache": False, "route_order": "v7",
                                                 "inline_commit": False, "tb_guard": 3,
                                                 "tb_patch": "/kaggle/working/thinking_budget_state_patched.py"}, new)
r8 = parsed(qp8, ["--end-time", "0"] + RER.split())
c8a = parsed(qp8, ["--end-time", "0"] + COM.split() + ["--model-dir", "/tmp/qwen"])
c7a = parsed(qp7, ["--end-time", "0"] + com7.split() + ["--model-dir", "/tmp/qwen"])
C.check("rerun args: version 7 rerun args + harness R (EXP-1 caps / budget / code cap)",
        {k: r8[k] for k in d7} == d7 and r8["harness"] == "R" and r8["code_caps"] == "32768,24576,24576,16384"
        and r8["code_answer_cap"] == 6144 and r8["min_code_tasks"] == 0)
C.check("commit args: version 7 commit args + harness R, 4 code tasks, caps 2048,2048,8192, code 2048",
        {k: c8a[k] for k in d7} == c7a and c8a["harness"] == "R" and c8a["min_code_tasks"] == 4
        and c8a["code_caps"] == "2048,2048,8192" and c8a["code_answer_cap"] == 2048)


def server_cmd(mod, d):
    cap = {}
    o_popen = mod.subprocess.Popen
    mod.subprocess.Popen = lambda cmd, **k: cap.setdefault("cmd", (cmd, k.get("env")))
    mod.open = lambda *a, **k: None
    try:
        mod.start_server(types.SimpleNamespace(**dict(d, model_dir="/m", server_log="x")))
    finally:
        mod.subprocess.Popen = o_popen
        del mod.open
    return cap["cmd"]


for name, a8, a7 in (("rerun", r8, d7), ("commit", c8a, c7a)):
    (cmd8, env8), (cmd7, env7) = server_cmd(qp8, a8), server_cmd(qp7, a7)
    C.check(f"{name}: vLLM command and env identical to version 7", cmd8 == cmd7 and env8 == env7, " ".join(cmd8[2:12]))

# ---- v8-A: the HARNESS=A notebook (same structure, A flags; the server adds prefix caching only when main() set it)
nba = json.load(open(NBA, encoding="utf-8"))
ca = nba["cells"]
C.check("v8-A: 12 cells, cells 1-8 == version 7, cell 9 == the port file, cell 10 == the current qwen_phase.py",
        len(ca) == 12 and all(ca[i] == c7[i] for i in range(1, 9))
        and src(ca[9]) == "%%writefile arc_code_harness.py\n" + harness_src
        and src(ca[10]) == "%%writefile qwen_phase.py\n" + qp_src and "_drop_reasoning" in harness_src)
C.check("v8-A cell 0: version 7's markdown + one v8-A bullet",
        src(ca[0]).replace(re.search(r"4\. \*\*v8-A \(`--harness A`\):\*\*[^\n]*\n", src(ca[0])).group(0), "")
        == src(c7[0]))
sa = src(ca[11])
RER_A = "--harness A --code-min-cells 600"
COM_A = com7.strip() + " --harness A --code-min-cells 600 --min-code-tasks 4 --a-final-margin 300"
C.check("v8-A cell 11 == version 7 cell 10 apart from the two qwen_extra strings",
        sa.replace('"' + RER_A + '"', '""').replace(COM_A + '"', com7.strip() + ' "') == s10_7)
ra = parsed(qp8, ["--end-time", "0"] + RER_A.split())
ca_ = parsed(qp8, ["--end-time", "0"] + COM_A.split() + ["--model-dir", "/tmp/qwen"])
C.check("v8-A args: version 7's + harness A (12 turns, 96K budget, final margin 600 rerun / 300 commit, 4 code tasks)",
        {k: ra[k] for k in d7} == d7 and ra["harness"] == "A" and (ra["a_turns"], ra["a_budget"], ra["a_final_margin"])
        == (12, 96000, 600.0) and {k: ca_[k] for k in d7} == c7a and ca_["min_code_tasks"] == 4
        and ca_["a_final_margin"] == 300.0)
(cmd8, env8), (cmd7, env7) = server_cmd(qp8, ra), server_cmd(qp7, d7)
(cmdp, envp) = server_cmd(qp8, dict(ra, prefix_cache=True))
C.check("v8-A server: version 7's command until main() sets prefix_cache, then + the 4 prefix-caching flags only",
        cmd8 == cmd7 and env8 == env7 and envp == env7 and cmdp == cmd7 + ["--enable-prefix-caching",
                                                                           "--no-async-scheduling",
                                                                           "--mamba-cache-mode", "align"],
        cmdp[len(cmd7):])

# ---- what is on disk
C.check("hybrid_nb_b/ == version 7 snapshot (notebook + kernel-metadata, byte for byte)",
        rb(NB_B) == rb(NB7) and rb(C.HY + "/hybrid_nb_b/kernel-metadata.json") == rb(META7), sha(NB_B)[:16])
C.check("hybrid_nb/kernel-metadata.json unchanged by the build (sha 62e48479...)",
        sha(C.HY + "/hybrid_nb/kernel-metadata.json").startswith("62e48479f70e9791"))
C.check("hybrid_nb notebook == the v8_build, v8a_build or v71_build notebook (the last build)",
        rb(NB_HY) in (rb(NB), rb(NBA), rb(C.ROOT + "/work_2026-10-27/v71_build/arc-agi2-hybrid-v4.ipynb"),
                      rb(C.ROOT + "/work_2026-10-27/v72_build/arc-agi2-hybrid-v4.ipynb")))
for bd in (V8B, V8AB):
    C.check(f"{os.path.basename(bd)}/kernel-metadata.json == hybrid_nb_b's (slug eeshsaxena/arc-agi2-hybrid-v4b)",
            os.path.exists(bd + "/kernel-metadata.json") and rb(bd + "/kernel-metadata.json") == rb(META7)
            and json.load(open(bd + "/kernel-metadata.json"))["id"] == "eeshsaxena/arc-agi2-hybrid-v4b")

# ---- scratch rebuilds (the real hybrid_nb is not touched)
with tempfile.TemporaryDirectory() as td:
    shutil.copytree(C.ROOT + "/work_2026-10-07/v3_push", os.path.join(td, "w", "v3_push"))
    hd = os.path.join(td, "w", "hybrid")
    os.makedirs(hd)
    shutil.copy(C.HY + "/build_hybrid.py", hd)

    def build(qp, env_extra):
        shutil.copy(qp, os.path.join(hd, "qwen_phase.py"))
        env = dict(os.environ, T_SWITCH_MIN="420", MAX_BATCHED="0", HARNESS_SRC=C.HARNESS_SRC)
        env.pop("HARNESS", None)
        env.update(env_extra)
        r = subprocess.run([sys.executable, os.path.join(hd, "build_hybrid.py")], env=env, capture_output=True, text=True)
        p = os.path.join(hd, "hybrid_nb", "arc-agi2-hybrid-v4.ipynb")
        return r, (rb(p) if r.returncode == 0 else None)
    r, b = build(C.QP_V7, {})
    C.check("HARNESS unset + version 7's qwen_phase.py: the version-7 notebook byte for byte", b == rb(NB7), r.stderr[-300:])
    r, b = build(C.QP_V7, {"HARNESS": "off"})
    C.check("HARNESS=off: the same", b == rb(NB7), r.stderr[-300:])
    r, b = build(C.QP_V8, {})
    nbu = json.loads(b)
    C.check("HARNESS unset + v8 qwen_phase.py: version 7 apart from cell 9's source (the qwen_phase.py text)",
            len(nbu["cells"]) == 11 and all(nbu["cells"][i] == c7[i] for i in range(11) if i != 9)
            and src(nbu["cells"][9]) == "%%writefile qwen_phase.py\n" + qp_src)
    r, b = build(C.QP_V8, {"HARNESS": "R"})
    C.check("HARNESS=R rebuild reproduces v8_build byte for byte", b == rb(NB), r.stdout[-200:] + r.stderr[-300:])
    r, b = build(C.QP_V8, {"HARNESS": "A", "A_MIN_CELLS": "600"})
    C.check("HARNESS=A rebuild reproduces v8a_build byte for byte", b == rb(NBA), r.stdout[-200:] + r.stderr[-300:])
    r, b = build(C.QP_V8, {"HARNESS": "X"})
    C.check("HARNESS=X (unknown) is refused", r.returncode != 0 and "HARNESS must be off, R or A" in r.stderr,
            r.stderr[-200:])

print("RESULT", "ALL PASS" if not C.FAILS else f"FAILED: {C.FAILS}")
sys.exit(1 if C.FAILS else 0)
