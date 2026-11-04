"""Build the NVARC + Qwen3.8 hybrid notebook (v4h) from the v3 notebook that passed on Kaggle.

Changes vs v3 (everything else byte-identical):
  cell 0  markdown: a hybrid section on top
  cell 1  + T_SWITCH_MIN / nvarc_end_time, + background offline install of the vLLM venv (CPU)
  cell 6  pass B can be switched off with HYBRID_NO_PASSB=1 (Qwen gets that time instead)
  cell 7  starter runs until nvarc_end_time with HYBRID_NO_PASSB=1
  cell 9  new: %%writefile qwen_phase.py
  cell 10 new: run the Qwen phase (rerun: until 12 h - 20 min; commit: 40-min smoke + tok/s + score)
Writes hybrid_nb/arc-agi2-hybrid-v4.ipynb + kernel-metadata.json.
"""
import copy, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "v3_push")
OUT = os.path.join(HERE, "hybrid_nb")
os.makedirs(OUT, exist_ok=True)
T_SWITCH_MIN = int(os.environ.get("T_SWITCH_MIN", "330"))

nb = json.load(open(os.path.join(SRC, "arc-agi2-nvarc-v3.ipynb"), encoding="utf-8"))
cells = nb["cells"]
src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])


def setsrc(i, s):
    cells[i]["source"] = s


# cell 0
setsrc(0, f"""# v4h: NVARC + Qwen3.8-27B hybrid

1. **NVARC (unchanged v3 pass A, cheap-first)** runs for the first {T_SWITCH_MIN} min. v3's leftover pass B is off.
2. **Qwen3.8-27B-FP8** (vLLM 0.27.1, TP4, FP8 KV, Triton attention, MTP k=2; installed offline from
   `eeshsaxena/qwen38-vllm0271-py312` (standalone CPython 3.12 + cp312 wheels)) then runs until 12 h - 20 min on the outputs NVARC is least sure of
   (no candidate, or fewer than 4 votes for its top grid). NVARC keeps attempt_1; Qwen's grid goes into attempt_2
   (attempt_1 where NVARC had nothing). Requests: arcprize-style prompt, xhigh effort, 45K-token thinking cap with a
   forced commit, adaptive caps near the deadline, and a final sweep that force-commits every trace still running.
3. Any failure in the Qwen phase leaves NVARC's submission.json in place.

""" + src(cells[0]))

# cell 1
c1 = src(cells[1])
assert c1.strip().endswith("global_end_time = time.time() + 12 * 3600 - 600"), c1
setsrc(1, c1 + f"""

# v4h: NVARC gets the first T_SWITCH_MIN minutes, Qwen3.8-27B the rest (cells 9-10). The offline vLLM
# venv installs in the background now (CPU only) so it is ready when NVARC hands over the GPUs.
import os, glob, subprocess
T_SWITCH_MIN = {T_SWITCH_MIN}
nvarc_end_time = min(global_end_time, time.time() + T_SWITCH_MIN * 60)
_tgz = glob.glob("/kaggle/input/**/python312.tar.gz", recursive=True)
_whl = glob.glob("/kaggle/input/**/wheels312/vllm-0.27.1-*.whl", recursive=True)
if _tgz and _whl:
    _W = os.path.dirname(_whl[0])
    # vLLM 0.27.1 needs Python >= 3.12 at runtime (this image is 3.11), so the venv is built from a bundled
    # standalone CPython 3.12. The system python and pip are never touched (the unsloth utility-script dir
    # is read-only), and PYTHONPATH is dropped so the venv never sees Kaggle's library dirs.
    subprocess.Popen(["env", "-u", "PYTHONPATH", "bash", "-c",
                      f"(mkdir -p /tmp/py312 && tar xzf {{_tgz[0]}} -C /tmp/py312"
                      f" && nice -n 10 $(ls /tmp/py312/cpython-3.12*/bin/python3.12 | head -1) -m venv /tmp/qenv"
                      f" && nice -n 10 /tmp/qenv/bin/pip install --no-index --find-links {{_W}} vllm==0.27.1 aiohttp"
                      f" && touch /tmp/qenv_ok) > /tmp/qenv_install.log 2>&1"], start_new_session=True)
    print("vLLM py3.12 venv install started from", _W)
else:
    print("vLLM py3.12 bundle not found: the Qwen phase will be skipped")""")

# cell 6
c6 = src(cells[6])
old = "        if all(not p.is_alive() for p in ctx.processes):\n            run_pass_b(test_path, keys, args.end_time)"
assert c6.count(old) == 1
setsrc(6, c6.replace(old, "        if os.getenv(\"HYBRID_NO_PASSB\"):  # v4h: the Qwen phase gets this time instead\n"
                          "            print(\"[pass-B] off (hybrid)\", flush=True)\n"
                          "        elif all(not p.is_alive() for p in ctx.processes):\n"
                          "            run_pass_b(test_path, keys, args.end_time)"))

# cell 7
c7 = src(cells[7])
assert c7.startswith("!UNSLOTH_DISABLE_STATISTICS=1") and c7.rstrip().endswith("--end-time {global_end_time}")
setsrc(7, "!HYBRID_NO_PASSB=1 " + c7[1:].replace("--end-time {global_end_time}", "--end-time {nvarc_end_time}"))

# cells 9, 10
qp = open(os.path.join(HERE, "qwen_phase.py"), encoding="utf-8").read()
c9 = copy.deepcopy(cells[7]); c9["source"] = "%%writefile qwen_phase.py\n" + qp
c10 = copy.deepcopy(cells[7]); c10["source"] = '''# v4h phase 2: Qwen3.8-27B on the outputs NVARC is least sure of (qwen_phase.py). Any failure here
# leaves NVARC's submission.json (written by the cell above) in place.
import os, time, json, shutil
rerun_mode = os.getenv("KAGGLE_IS_COMPETITION_RERUN")
_t = time.time()
while not os.path.exists("/tmp/qenv_ok") and time.time() - _t < 900:
    time.sleep(10)
if os.path.exists("/tmp/qenv_ok") and os.path.exists("submission.json"):
    if rerun_mode:
        qwen_end, qwen_extra = global_end_time - 600, ""
    else:  # commit run: 40-min smoke test that also measures Kaggle's tok/s, on 24 outputs
        shutil.copy("submission.json", "/tmp/submission_nvarc.json")
        qwen_end, qwen_extra = min(global_end_time - 600, time.time() + 40 * 60), "--max-outputs 24 --min-start 600 --admit-margin 300 --probe"
    get_ipython().system(f"env -u PYTHONPATH /tmp/qenv/bin/python qwen_phase.py --end-time {qwen_end} {qwen_extra}")
    if not rerun_mode:
        try:
            _sol = json.load(open("/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_solutions.json"))
            def _score(p):
                s = json.load(open(p))
                return sum(s[t][i]["attempt_1"] == g or s[t][i]["attempt_2"] == g
                           for t, o in _sol.items() if t in s for i, g in enumerate(o))
            print("*** commit eval: NVARC only", _score("/tmp/submission_nvarc.json"), "-> hybrid", _score("submission.json"))
        except Exception as e:
            print("commit scoring failed:", repr(e))
else:
    print("Qwen phase skipped: venv ready =", os.path.exists("/tmp/qenv_ok"))
    get_ipython().system("tail -20 /tmp/qenv_install.log")
'''
for c in (c9, c10):
    c["outputs"] = []
    c["execution_count"] = None
cells += [c9, c10]

with open(os.path.join(OUT, "arc-agi2-hybrid-v4.ipynb"), "w", encoding="utf-8", newline="") as f:
    f.write(json.dumps(nb, separators=(",", ":"), ensure_ascii=False))

meta = json.load(open(os.path.join(SRC, "kernel-metadata.json")))
meta.update(id="eeshsaxena/arc-agi2-hybrid-v4", title="arc-agi2-hybrid-v4", code_file="arc-agi2-hybrid-v4.ipynb",
            is_private=True)
# Source ORDER matters on Kaggle (2026-10-07 bisect, l4-start-test v2-v11): with the unsloth utility
# kernel first and the Qwen mirror last the session fails to start (empty log, ERROR) almost every time;
# wheelhouse first + Qwen mirror first starts reliably.
meta["kernel_sources"] = ["eeshsaxena/qwen38-vllm0271-py312"] + meta["kernel_sources"]
meta["model_sources"] = ["mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1"] + meta["model_sources"]
with open(os.path.join(OUT, "kernel-metadata.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(meta, f, indent=2)
    f.write("\n")
print("built", OUT, "T_SWITCH_MIN", T_SWITCH_MIN, "cells", len(cells))
