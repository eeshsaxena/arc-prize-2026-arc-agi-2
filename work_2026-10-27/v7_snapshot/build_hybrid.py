"""Build the NVARC + Qwen3.8 hybrid notebook (v4h) from the v3 notebook that passed on Kaggle.

Changes vs v3 (everything else byte-identical):
  cell 0  markdown: a hybrid section on top
  cell 1  + T_SWITCH_MIN / nvarc_end_time, + background offline install of the vLLM venv (CPU)
  cell 6  pass B can be switched off with HYBRID_NO_PASSB=1 (Qwen gets that time instead)
  cell 7  starter runs until nvarc_end_time with HYBRID_NO_PASSB=1
  cell 9  new: %%writefile qwen_phase.py
  cell 10 new: run the Qwen phase (rerun: until 12 h - 20 min; commit: 40-min smoke + tok/s + score)
v6: cell 1 starts a background copy of the Qwen weights to /tmp/qwen (8 parallel cp, largest first) once NVARC's
model is on all 4 GPUs, at the latest 15 min in; cell 10 uses it only if it finished with every file size
matching (else kills it), passes --max-num-batched-tokens MAX_BATCHED (env, default 8192, 0 = omit) in both modes,
and in commit mode adds --sweep-margin 480 --abort-at 6144. Judge the v6 commit with
work_2026-10-23/v6_commit_readout.py (A1 changes the commit workload, so the final tok/s line is not comparable).
Writes hybrid_nb/arc-agi2-hybrid-v4.ipynb + kernel-metadata.json.
"""
import copy, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "v3_push")
OUT = os.path.join(HERE, "hybrid_nb")
os.makedirs(OUT, exist_ok=True)
T_SWITCH_MIN = int(os.environ.get("T_SWITCH_MIN", "330"))
MAX_BATCHED = int(os.environ.get("MAX_BATCHED", "8192"))  # v6 A/B: the v6 commit log decides adoption
MBT = f"--max-num-batched-tokens {MAX_BATCHED}" if MAX_BATCHED > 0 else ""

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
    print("vLLM py3.12 bundle not found: the Qwen phase will be skipped")""" + r'''

# v6 storage insurance: once NVARC's model is on all 4 GPUs (+60 s), at the latest 15 min in, copy the Qwen weights
# to /tmp/qwen at idle IO and lowest CPU priority, 8 files at a time, largest first (one read stream on
# /kaggle/input is ~10x slower than 16: 10.5 vs 107 MB/s). Cell 10 uses the copy only if it finished and every
# file size matches; otherwise it kills the copy and reads /kaggle/input as before. Nothing here may break the run.
_qsrc, _qcopy, _qt1 = None, None, None
try:
    import shlex
    _qt1 = time.time()
    for _c in sorted(glob.glob("/kaggle/input/**/layers-0.safetensors", recursive=True)):
        if os.path.exists(os.path.join(os.path.dirname(_c), "chat_template.jinja")):  # qwen_phase.find_model's rule
            _qsrc = os.path.dirname(_c)
            break
    if _qsrc:
        _sh = ('set -o pipefail; why=timer; while [ $SECONDS -lt 900 ]; do '
               'if [ "$(timeout 20 nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null'
               ' | awk \'$1 > 6000\' | wc -l)" -ge 4 ]; then why=gpu; sleep 60; break; fi; sleep 10; done; '
               'if ionice -c3 -t true 2>/dev/null; then P="ionice -c3 -t nice -n 19"; else P="nice -n 19"; fi; '
               'rm -rf /tmp/qwen; mkdir -p /tmp/qwen; echo "start $(date +%s.%N) $why $P" > /tmp/qwen_copy.log; '
               '{ cd ' + shlex.quote(_qsrc) + ' && find -L . -type f -printf "%s %p\\n" | sort -rn | cut -d" " -f2-'
               ' | $P xargs -d "\\n" -P 8 -n 1 cp -L --parents -t /tmp/qwen; } 2> /tmp/qwen_copy.err; rc=$?; '
               'echo "end $(date +%s.%N) rc $rc" >> /tmp/qwen_copy.log')
        _qcopy = subprocess.Popen(["bash", "-c", _sh], start_new_session=True,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("storage insurance: copy of", _qsrc, "to /tmp/qwen starts once NVARC is on all 4 GPUs (at the latest in 15 min)")
    else:
        print("storage insurance: no Qwen weights found, no copy")
except Exception as _e:
    print("storage insurance not started:", repr(_e))''')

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
        qwen_end, qwen_extra = global_end_time - 600, "@MBT@"
    else:  # commit run: 40-min smoke test that also measures Kaggle's tok/s, on 24 outputs (v6: + A1 mechanics)
        shutil.copy("submission.json", "/tmp/submission_nvarc.json")
        qwen_end, qwen_extra = min(global_end_time - 600, time.time() + 40 * 60), "--max-outputs 24 --min-start 600 --admit-margin 300 --probe --sweep-margin 480 --abort-at 6144 @MBT@"
    _mdir = ""
    try:  # v6 storage insurance (cell 1): /tmp/qwen only if the copy finished and every file size matches
        import signal, subprocess
        def _mnt(p):  # filesystem type, device and mount point of p (/proc/mounts, else df -T); never raises
            try:
                best = None
                for l in open("/proc/mounts"):
                    f = l.split()
                    if len(f) >= 3 and (p == f[1] or p.startswith(f[1].rstrip("/") + "/")) and (best is None or len(f[1]) >= len(best[2])):
                        best = (f[2], f[0], f[1])
                if best:
                    return "%s %s on %s" % best
            except Exception:
                pass
            try:
                return " ".join(subprocess.run(["df", "-T", p], capture_output=True, text=True, timeout=30).stdout.split()[-7:])
            except Exception as e:
                return "? (%r)" % e
        _src = globals().get("_qsrc")
        if _src:
            _L = open("/tmp/qwen_copy.log").read().split() if os.path.exists("/tmp/qwen_copy.log") else []
            _t0 = float(_L[1]) if len(_L) > 1 and _L[0] == "start" else None
            _rc = _L[_L.index("rc") + 1] if "rc" in _L and _L.index("rc") + 1 < len(_L) else None
            _qt = globals().get("_qt1")
            _why = (_L[2] + (f", {_t0 - _qt:.0f} s after cell 1" if _qt else "")) if _t0 and len(_L) > 2 else "-"
            _n = _bad = _tot = _got = 0
            for _r, _, _fs in os.walk(_src, followlinks=True):
                for _f in _fs:
                    _s = os.path.join(_r, _f)
                    _d = os.path.join("/tmp/qwen", os.path.relpath(_s, _src))
                    _sz = os.path.getsize(_s)
                    _dz = os.path.getsize(_d) if os.path.isfile(_d) else -1
                    _n, _tot, _got, _bad = _n + 1, _tot + _sz, _got + max(0, _dz), _bad + (_dz != _sz)
            _ok = _rc == "0" and _n > 0 and _bad == 0
            if _rc is not None:
                _state, _sec = f"finished rc {_rc}", float(_L[_L.index("end") + 1]) - _t0
            else:  # still copying or still sleeping: stop it so it cannot slow the model load
                _state, _sec = ("killed while copying" if _t0 else "killed before start"), (time.time() - _t0 if _t0 else 0.0)
                try:
                    _qc = globals().get("_qcopy")
                    if _qc is not None and _qc.poll() is None:
                        os.killpg(_qc.pid, signal.SIGKILL)
                except Exception as _e:
                    print("[storage] kill failed:", repr(_e))
            _bw = globals().get("_W")
            print(f"[storage] copy {_state} (start: {_why}): {_got / 2**30:.2f} of {_tot / 2**30:.2f} GiB, {_n} files, {_bad} size mismatches, "
                  f"{_sec:.0f} s, {_got / 1e6 / max(_sec, 1e-6):.0f} MB/s; source {_src}: {_mnt(_src)}; /tmp: {_mnt('/tmp')}; "
                  f"vLLM bundle: {_mnt(_bw) if _bw else '?'} -> {'/tmp/qwen' if _ok else 'original dir'}", flush=True)
            if _ok:
                _mdir = "--model-dir /tmp/qwen"
        else:
            print("[storage] no copy: no Qwen weights were found in cell 1")
    except Exception as _e:
        _mdir = ""
        print("[storage] check failed, using the original dir:", repr(_e))
        try:
            import signal
            _qc = globals().get("_qcopy")
            if _qc is not None and _qc.poll() is None:
                os.killpg(_qc.pid, signal.SIGKILL)
        except Exception:
            pass
    get_ipython().system(f"env -u PYTHONPATH /tmp/qenv/bin/python qwen_phase.py --end-time {qwen_end} {qwen_extra} {_mdir}")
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
c10["source"] = c10["source"].replace("@MBT@", MBT)
assert "@MBT@" not in c10["source"]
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
print("built", OUT, "T_SWITCH_MIN", T_SWITCH_MIN, "MAX_BATCHED", MAX_BATCHED, "cells", len(cells))
