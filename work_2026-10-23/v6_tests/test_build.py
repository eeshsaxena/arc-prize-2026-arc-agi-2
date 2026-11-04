"""v6 build checks (CPU only) on hybrid_nb_b/arc-agi2-hybrid-v4.ipynb against the submitted v5 snapshot:
only cells 1, 9, 10 differ; cell 9 is %%writefile + qwen_phase.py and parses; cells 1 and 10 (and every other code
cell) compile with ! and % lines neutralised; cell 10 flags per mode; kernel-metadata (slug, image, sources)
unchanged; client defaults and the vLLM server command unchanged except the new flags; MAX_BATCHED=0 omits
the flag. Run: python v6_tests/test_build.py   (V6_TEST_TMP = parent dir for temp files, optional)

2026-10-27 (v8 prep): retargeted to what hybrid_nb_b/ actually ships, version 7 = v6 built with MAX_BATCHED=0 (the
checks below expected v6's 8192 and failed 6 times since version 7). The shipped qwen_phase.py / build_hybrid.py are
work_2026-10-27/v7_snapshot/; the live sources are v8 (--harness off == version 7: v8_tests/test_v8_off_identical.py)
and hybrid_nb/ holds the v8 build (v8_tests/test_v8_build.py)."""
import argparse, ast, importlib.util, json, os, re, shutil, subprocess, sys, tempfile, types

ROOT = "C:/Users/eeshs/Downloads/arc-prize-2026"
H = ROOT + "/work_2026-10-07/hybrid"
V5 = ROOT + "/work_2026-10-23/v5_snapshot"
V7 = ROOT + "/work_2026-10-27/v7_snapshot"   # the sources of the shipped hybrid_nb_b/ (version 7)
SHIPPED_QP, SHIPPED_BUILD, MB = V7 + "/qwen_phase.py", V7 + "/build_hybrid.py", 0  # version 7: MAX_BATCHED=0
MBF = f"--max-num-batched-tokens {MB}" if MB else ""
FAIL = []
def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (": " + detail if detail else ""))
    if not ok:
        FAIL.append(name)
src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

nb6 = json.load(open(H + "/hybrid_nb_b/arc-agi2-hybrid-v4.ipynb", encoding="utf-8"))
nb5 = json.load(open(V5 + "/hybrid_nb_b_v5/arc-agi2-hybrid-v4.ipynb", encoding="utf-8"))
c6, c5 = nb6["cells"], nb5["cells"]
check("hybrid_nb_b notebook == the version-7 snapshot (hybrid_nb holds the v8 build since 2026-10-27)",
      open(V7 + "/hybrid_nb_b_v7/arc-agi2-hybrid-v4.ipynb", "rb").read() == open(H + "/hybrid_nb_b/arc-agi2-hybrid-v4.ipynb", "rb").read())
check("11 cells", len(c6) == len(c5) == 11, f"{len(c6)} vs {len(c5)}")
changed = [i for i in range(len(c6)) if c6[i] != c5[i]]
check("only cells 1, 9, 10 differ from v5", changed == [1, 9, 10], str(changed))
check("notebook-level metadata unchanged", {k: v for k, v in nb6.items() if k != "cells"} == {k: v for k, v in nb5.items() if k != "cells"})

qp_src = open(SHIPPED_QP, encoding="utf-8").read()
s9 = src(c6[9])
check("cell 9 == %%writefile + qwen_phase.py", s9 == "%%writefile qwen_phase.py\n" + qp_src)
try:
    ast.parse(s9.split("\n", 1)[1]); ok = True
except SyntaxError as e:
    ok = False; print(e)
check("cell 9 parses (writefile line stripped)", ok)

def neutral(s):
    out = []
    for l in s.split("\n"):
        st = l.lstrip()
        out.append(l[:len(l) - len(st)] + "pass" if st.startswith(("!", "%")) else l)
    return "\n".join(out)
for i, c in enumerate(c6):
    if c["cell_type"] != "code" or i == 9 or src(c).startswith("%%writefile"):
        continue
    try:
        compile(neutral(src(c)), f"cell{i}", "exec"); ok = True; err = ""
    except SyntaxError as e:
        ok, err = False, repr(e)
    check(f"cell {i} compiles (! and % neutralised)", ok, err)

s1_5, s1_6 = src(c5[1]), src(c6[1])
check("cell 1 = v5 cell 1 + appended storage block", s1_6.startswith(s1_5) and "# v6 storage insurance" in s1_6[len(s1_5):])
check("cell 1 copy: GPU trigger or 900 s, idle IO / nice 19, 8 parallel cp -L largest first to /tmp/qwen, new session",
      all(x in s1_6 for x in ("$SECONDS -lt 900 ]", "nvidia-smi --query-gpu=memory.used", "-ge 4 ]; then why=gpu; sleep 60",
                              "ionice -c3 -t nice -n 19", "nice -n 19", "sort -rn", "-P 8 -n 1 cp -L --parents -t /tmp/qwen", "/tmp/qwen",
                              "start_new_session=True", "chat_template.jinja", "layers-0.safetensors")))
s10 = src(c6[10])
rer = re.search(r'if rerun_mode:\n\s+qwen_end, qwen_extra = global_end_time - 600, "([^"]*)"', s10)
com = re.search(r'qwen_end, qwen_extra = min\(global_end_time - 600, time.time\(\) \+ 40 \* 60\), "([^"]*)"', s10)
check(f"rerun qwen_extra == {MBF!r} (no --abort-at)",
      rer is not None and rer.group(1) == MBF, rer.group(1) if rer else "?")
check(f"commit qwen_extra = v5 smoke args + --sweep-margin 480 --abort-at 6144 {MBF}",
      com is not None and com.group(1).split() == ("--max-outputs 24 --min-start 600 --admit-margin 300 --probe "
      "--sweep-margin 480 --abort-at 6144 " + MBF).split(), com.group(1) if com else "?")
check("qwen_phase command gets {_mdir}", 'qwen_phase.py --end-time {qwen_end} {qwen_extra} {_mdir}")' in s10)
check("storage check runs after the venv wait and before qwen_phase",
      s10.index("/tmp/qenv_ok") < s10.index("_mdir = \"\"") < s10.index("qwen_phase.py --end-time"))
v5lines = [l for l in src(c5[10]).split("\n")]
missing = [l for l in v5lines if l not in s10.split("\n") and "qwen_extra =" not in l and "qwen_phase.py --end-time" not in l
           and not l.startswith("    else:  # commit run")]
check("every other v5 cell-10 line kept", not missing, str(missing))
m6 = json.load(open(H + "/hybrid_nb_b/kernel-metadata.json"))
m5 = json.load(open(V5 + "/hybrid_nb_b_v5/kernel-metadata.json"))
check("hybrid_nb_b kernel-metadata identical to v5 (slug v4b, image pin, sources)", m6 == m5 and m6["id"] == "eeshsaxena/arc-agi2-hybrid-v4b",
      m6["id"] + " " + m6["docker_image"][-12:])

# ---- client defaults and server command, v5 vs v6
qp6, qp5 = load(SHIPPED_QP, "qp6"), load(V5 + "/qwen_phase.py", "qp5")
class Stop(Exception):
    pass
def parsed(mod, argv):
    orig = argparse.ArgumentParser.parse_args
    def grab(self, *a, **k):
        raise Stop(orig(self, *a, **k))
    argparse.ArgumentParser.parse_args = grab
    sys.argv = ["qwen_phase.py"] + argv
    try:
        mod.main()
    except Stop as s:
        return vars(s.args[0])
    finally:
        argparse.ArgumentParser.parse_args = orig
d5, d6 = parsed(qp5, ["--end-time", "0"]), parsed(qp6, ["--end-time", "0"])
new = {k: d6[k] for k in d6 if k not in d5}
check("v6 defaults == v5 defaults + 3 new A1 flags (off)",
      {k: d6[k] for k in d5} == d5 and new == {"abort_at": 0, "abort_min_rows": 1, "no_abort_commit_blank": False}, str(new))
check("frozen settings", d6["think_cap"] == 61440 and d6["max_model_len"] == 81920 and d6["route_votes"] == 3
      and d6["concurrency"] == 24 and d6["nspec"] == 2 and d6["effort"] == "xhigh" and d6["sweep_margin"] == 720
      and d6["answer_cap"] == 6144 and d6["sweep_answer_cap"] == 3072)
com_a = parsed(qp6, ["--end-time", "0"] + com.group(1).split() + ["--model-dir", "/tmp/qwen"])
rer_a = parsed(qp6, ["--end-time", "0"] + rer.group(1).split())
check(f"commit flags parse: abort_at 6144, sweep_margin 480, probe, max_num_batched_tokens {MB}, model_dir",
      com_a["abort_at"] == 6144 and com_a["sweep_margin"] == 480 and com_a["probe"] and com_a["max_outputs"] == 24
      and com_a["max_num_batched_tokens"] == MB and com_a["model_dir"] == "/tmp/qwen")
check(f"rerun flags parse: A1 off, max_num_batched_tokens {MB}, everything else default",
      rer_a["abort_at"] == 0 and rer_a["max_num_batched_tokens"] == MB
      and {k: v for k, v in rer_a.items() if k != "max_num_batched_tokens"} == {k: v for k, v in d6.items() if k != "max_num_batched_tokens"})
def server_cmd(mod, d):
    cap = {}
    o_popen, o_open = mod.subprocess.Popen, getattr(mod, "open", None)
    mod.subprocess.Popen = lambda cmd, **k: cap.setdefault("cmd", cmd)
    mod.open = lambda *a, **k: None
    try:
        mod.start_server(types.SimpleNamespace(**dict(d, model_dir="/m", server_log="x")))
    finally:
        mod.subprocess.Popen = o_popen
        del mod.open
    return cap["cmd"][1:]
cmd5, cmd6 = server_cmd(qp5, dict(d5, max_num_batched_tokens=0)), server_cmd(qp6, rer_a)
check(f"server command == v5 + {MBF!r}", cmd6 == cmd5 + MBF.split(),
      " ".join(cmd6[cmd6.index("--max-model-len"):]))

# ---- MAX_BATCHED=0 and default builds, in a scratch copy (the real hybrid_nb is not touched)
with tempfile.TemporaryDirectory(dir=os.environ.get("V6_TEST_TMP") or None) as td:
    shutil.copytree(ROOT + "/work_2026-10-07/v3_push", os.path.join(td, "v3_push"))
    os.makedirs(os.path.join(td, "hybrid"))
    for f in (SHIPPED_BUILD, SHIPPED_QP):  # the shipped notebook's own sources (version 7)
        shutil.copy(f, os.path.join(td, "hybrid", os.path.basename(f)))
    res = {}
    for mb in ("0", None, "8192"):
        env = dict(os.environ, T_SWITCH_MIN="420")
        env.pop("MAX_BATCHED", None)
        if mb is not None:
            env["MAX_BATCHED"] = mb
        subprocess.run([sys.executable, os.path.join(td, "hybrid", "build_hybrid.py")], env=env, check=True, capture_output=True)
        res[mb] = open(os.path.join(td, "hybrid", "hybrid_nb", "arc-agi2-hybrid-v4.ipynb"), "rb").read()
    s0 = src(json.loads(res["0"])["cells"][10])
    check("MAX_BATCHED=0 omits the flag in both modes", "--max-num-batched-tokens" not in s0
          and 'global_end_time - 600, ""' in s0)
    shipped = open(H + "/hybrid_nb_b/arc-agi2-hybrid-v4.ipynb", "rb").read()
    check(f"MAX_BATCHED unset == MAX_BATCHED=8192; MAX_BATCHED={MB} == shipped notebook", res[None] == res["8192"]
          and res[str(MB) if MB else "0"] == shipped)
print("RESULT", "ALL PASS" if not FAIL else f"FAILED: {FAIL}")
sys.exit(1 if FAIL else 0)
