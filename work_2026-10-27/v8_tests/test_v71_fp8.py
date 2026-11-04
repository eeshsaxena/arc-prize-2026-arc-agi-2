"""(h) v7.1: qwen_phase.install_fp8_configs + the FP8CFG build (EXP-F's L4-tuned block-FP8 configs). CPU only.
  * install copies exactly the device_name=NVIDIA_L4 JSONs into <vllm>/model_executor/layers/quantization/utils/configs
    (vllm located through importlib, faked here), refuses nothing else, and a corrupt JSON or a missing vllm only
    logs (returns the count copied);
  * start_server installs them before Popen only when --fp8-configs is set; without it the command is version 7's;
  * the v71_build notebook: 12 cells, cells 0-8 == version 7, the config cell compiles and writes the 5 files that
    EXP-F tuned, the run cell == version 7 apart from --fp8-configs in both qwen_extra strings, and both strings
    parse with qwen_phase's own argparse.
Run: python v8_tests/test_v71_fp8.py
"""
import argparse, glob, importlib.util, json, os, re, shutil, sys, tempfile, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v8_common as C  # noqa: E402

qp = C.load(C.QP_V8, "qp_v71")
TUNED = C.ROOT + "/work_2026-10-27/exp_f_kaggle/tuned"
NB71 = C.ROOT + "/work_2026-10-27/v71_build/arc-agi2-hybrid-v4.ipynb"
NB7 = C.V7 + "/hybrid_nb_b_v7/arc-agi2-hybrid-v4.ipynb"
src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])  # noqa: E731

with tempfile.TemporaryDirectory() as td:
    pkg = os.path.join(td, "vllm")
    dst = os.path.join(pkg, "model_executor", "layers", "quantization", "utils", "configs")
    os.makedirs(dst)
    open(os.path.join(pkg, "__init__.py"), "w").close()
    srcd = os.path.join(td, "cfg")
    shutil.copytree(TUNED, srcd)
    open(os.path.join(srcd, "N=1,K=1,device_name=NVIDIA_H100,dtype=fp8_w8a8,block_shape=[128,128].json"), "w").write("{}")
    real = importlib.util.find_spec
    importlib.util.find_spec = lambda name, *a, **k: (types.SimpleNamespace(origin=os.path.join(pkg, "__init__.py"))
                                                      if name == "vllm" else real(name, *a, **k))
    try:
        n = qp.install_fp8_configs(srcd)
        got = sorted(os.listdir(dst))
        C.check("install: the 5 L4 files, nothing else", n == 5 and got == sorted(os.listdir(TUNED)), got)
        C.check("install: byte-identical copies", all(open(os.path.join(dst, f), "rb").read() ==
                                                      open(os.path.join(TUNED, f), "rb").read() for f in got))
        bad = os.path.join(td, "bad")
        os.makedirs(bad)
        open(os.path.join(bad, "N=9,K=9,device_name=NVIDIA_L4,dtype=fp8_w8a8,block_shape=[128,128].json"), "w").write("{oops")
        C.check("install: a corrupt JSON only logs", qp.install_fp8_configs(bad) == 0 and
                not os.path.exists(os.path.join(dst, "N=9,K=9,device_name=NVIDIA_L4,dtype=fp8_w8a8,block_shape=[128,128].json")))
    finally:
        importlib.util.find_spec = real
    C.check("install: no vllm -> logs, returns 0", qp.install_fp8_configs(srcd) == 0 or importlib.util.find_spec("vllm"))

    calls = []
    o_inst, o_popen, o_open = qp.install_fp8_configs, qp.subprocess.Popen, getattr(qp, "open", None)
    qp.install_fp8_configs = lambda d: calls.append(("install", d)) or 5
    qp.subprocess.Popen = lambda cmd, **k: calls.append(("popen", cmd)) or types.SimpleNamespace(pid=0)
    qp.open = lambda *a, **k: None
    try:
        base = dict(nspec=2, max_num_batched_tokens=0, server_env="{}", model_dir="/m", server_log="x", port=8000,
                    max_model_len=81920, concurrency=24, gpu_mem=0.94)
        qp.start_server(types.SimpleNamespace(**base, fp8_configs="/kaggle/working/fp8_l4_configs"))
        qp.start_server(types.SimpleNamespace(**base, fp8_configs=""))
    finally:
        qp.install_fp8_configs, qp.subprocess.Popen = o_inst, o_popen
        del qp.open
    C.check("start_server: install before Popen only with --fp8-configs; the command itself unchanged",
            [c[0] for c in calls] == ["install", "popen", "popen"] and calls[1][1] == calls[2][1], [c[0] for c in calls])

nb, nb7 = json.load(open(NB71, encoding="utf-8")), json.load(open(NB7, encoding="utf-8"))
c, c7 = nb["cells"], nb7["cells"]
C.check("v71_build: 12 cells, cells 0-8 == version 7", len(c) == 12 and all(c[i] == c7[i] for i in range(9)))
C.check("v71_build: cell 9 == %%writefile + the current qwen_phase.py",
        src(c[9]) == "%%writefile qwen_phase.py\n" + open(C.QP_V8, encoding="utf-8").read())
with tempfile.TemporaryDirectory() as td:
    code = src(c[10]).replace("/kaggle/working/fp8_l4_configs", td.replace("\\", "/"))
    exec(compile(code, "cell10", "exec"), {})
    C.check("v71_build: the config cell writes EXP-F's 5 configs (same JSON)", sorted(os.listdir(td)) == sorted(os.listdir(TUNED))
            and all(json.load(open(os.path.join(td, f))) == json.load(open(os.path.join(TUNED, f))) for f in os.listdir(td)))
s, s7 = src(c[11]), src(c7[10])
F = "--fp8-configs /kaggle/working/fp8_l4_configs"
rer = re.search(r'global_end_time - 600, "([^"]*)"', s).group(1)
com = re.search(r'40 \* 60\), "([^"]*)"', s).group(1)
com7 = re.search(r'40 \* 60\), "([^"]*)"', s7).group(1)
C.check("v71_build: run cell == version 7 apart from the two qwen_extra strings",
        s.replace('"' + rer + '"', '""', 1).replace('"' + com + '"', '"' + com7 + '"', 1) == s7)
C.check("v71_build: rerun = only --fp8-configs; commit = version 7's + --fp8-configs",
        rer == F and com == com7.strip() + " " + F, (rer, com))


class Stop(Exception):
    pass


def parsed(argv):
    orig = argparse.ArgumentParser.parse_args

    def grab(self, *a, **k):
        raise Stop(orig(self, *a, **k))
    argparse.ArgumentParser.parse_args = grab
    old = sys.argv
    sys.argv = ["qwen_phase.py"] + argv
    try:
        qp.main()
    except Stop as e:
        return vars(e.args[0])
    finally:
        argparse.ArgumentParser.parse_args = orig
        sys.argv = old


r = parsed(["--end-time", "0"] + rer.split())
cm = parsed(["--end-time", "0"] + com.split())
C.check("v71 args parse: fp8_configs set, harness off, A1 off in rerun",
        r["fp8_configs"] == "/kaggle/working/fp8_l4_configs" and r["harness"] == "off" and r["abort_at"] == 0
        and cm["fp8_configs"] == r["fp8_configs"] and cm["abort_at"] == 6144)
# v7.2 = v7.1 + --prefix-cache in both qwen_extra strings; the server then gets exactly v8-A's 4 prefix-caching flags
nb72 = json.load(open(C.ROOT + "/work_2026-10-27/v72_build/arc-agi2-hybrid-v4.ipynb", encoding="utf-8"))["cells"]
s72 = src(nb72[11])
C.check("v72_build: cells 0-10 == v71_build, run cell == v71's + ' --prefix-cache' in both strings",
        nb72[:11] == c[:11] and s72 == s.replace(F + '"', F + ' --prefix-cache"'))
r72 = parsed(["--end-time", "0"] + re.search(r'global_end_time - 600, "([^"]*)"', s72).group(1).split())
C.check("v72 args: prefix_cache True, fp8 configs set, harness off", r72["prefix_cache"] is True and
        r72["fp8_configs"] == "/kaggle/working/fp8_l4_configs" and r72["harness"] == "off")
cap = {}
o_popen, o_inst = qp.subprocess.Popen, qp.install_fp8_configs
qp.subprocess.Popen = lambda cmd, **k: cap.setdefault("cmd", cmd) or types.SimpleNamespace(pid=0)
qp.install_fp8_configs = lambda d: 5
qp.open = lambda *a, **k: None
try:
    qp.start_server(types.SimpleNamespace(**dict(r72, model_dir="/m", server_log="x")))
finally:
    qp.subprocess.Popen, qp.install_fp8_configs = o_popen, o_inst
    del qp.open
C.check("v72 server command ends with the 4 prefix-caching flags", cap["cmd"][-4:] ==
        ["--enable-prefix-caching", "--no-async-scheduling", "--mamba-cache-mode", "align"], cap["cmd"][-5:])
print("RESULT", "ALL PASS" if not C.FAILS else f"FAILED: {C.FAILS}")
sys.exit(1 if C.FAILS else 0)
