"""Build the X1-T-K Kaggle kernel (eeshsaxena/arc-x1t-temp): the same-box temperature A/B (T 1.0 vs version 7's 0.6)
on the 48 G2c outputs, on 4x L4 with version 7's own server and request code (X1TK_PREREG.md). Commit run only, no
submission. The kit is embedded zlib + base64 (Kaggle refuses a 1.6 MB script; EXP-1 pilot lesson), as EXP-T's.

  python build_kernel.py           -> push/x1tk.py + push/kernel-metadata.json + push/MANIFEST.sha256 (+ kit_manifest.json)
  python build_kernel.py --check   -> CHECK OK if push/ is byte-identical to a fresh build (run it before the push)
Push on Saturday (NOT from here): kaggle kernels push -p work_2026-10-27/x1t_kaggle/push
Sources come from v73_build/kernel-metadata.json (the 27B FP8 mirror and the vLLM 0.27.1 py312 bundle only; NVARC's
model and the unsloth utility script are not needed), as do the docker image and the machine shape.
"""
import base64, hashlib, json, os, sys, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
W27 = os.path.join(HERE, "..")
KX = os.path.join(W27, "gold_rental", "kit_x1t")
QP = os.path.join(W27, "..", "work_2026-10-07", "hybrid", "qwen_phase.py")
QP_SHA = "2c8e552c3c8febd6511feeab56196a437d0b2fdc308e407ef8a59c3e7ac1ead5"
PUSH = os.path.join(HERE, "push")
FILES = {
    "qwen_phase.py": QP,
    "x1tk_runner.py": os.path.join(HERE, "x1tk_runner.py"),
    "x1tk_readout.py": os.path.join(HERE, "x1tk_readout.py"),
    "X1TK_PREREG.md": os.path.join(HERE, "X1TK_PREREG.md"),
    "g2c_targets.json": os.path.join(KX, "g2c_targets.json"),
    "arc-agi_evaluation2_challenges.json": os.path.join(KX, "arc-agi_evaluation2_challenges.json"),
    "arc-agi_evaluation2_solutions.json": os.path.join(KX, "arc-agi_evaluation2_solutions.json"),
    "g2c_baseline_per_output.json": os.path.join(KX, "g2c_baseline_per_output.json"),
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def build():
    """-> ({push file: bytes}, kit manifest {name: sha256}, metadata)"""
    kx_man = dict(reversed(l.split()) for l in open(os.path.join(KX, "MANIFEST.sha256")) if l.strip())
    kit, manifest = {}, {}
    for name, path in FILES.items():
        b = open(path, "rb").read()
        if name == "qwen_phase.py":
            assert sha(b) == QP_SHA, "qwen_phase.py on disk is not %s" % QP_SHA[:16]
            assert b.count(b'"temperature": 0.6,') == 1, "the temperature site is not unique"
        elif name in kx_man:
            assert sha(b) == kx_man[name], "%s differs from kit_x1t's MANIFEST" % name
        kit[name] = base64.b64encode(b).decode()
        manifest[name] = sha(b)
    blob = base64.b64encode(zlib.compress(json.dumps(kit, sort_keys=True).encode(), 9)).decode()
    script = SCRIPT.replace("@MANIFEST@", json.dumps(manifest, sort_keys=True)).replace("@BLOB@", blob)
    assert "@BLOB@" not in script and "@MANIFEST@" not in script
    v73 = json.load(open(os.path.join(W27, "v73_build", "kernel-metadata.json")))
    ks = [s for s in v73["kernel_sources"] if s.endswith("/qwen38-vllm0271-py312")]
    ms = [s for s in v73["model_sources"] if "/qwen3-8-27b-fp8-official/" in s]
    assert len(ks) == 1 and len(ms) == 1, (ks, ms)
    meta = {"id": "eeshsaxena/arc-x1t-temp", "title": "arc-x1t-temp", "code_file": "x1tk.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
            "keywords": [], "dataset_sources": [], "kernel_sources": ks,
            "competition_sources": v73["competition_sources"], "model_sources": ms,
            "docker_image": v73["docker_image"], "machine_shape": v73["machine_shape"]}
    out = {"x1tk.py": script.encode("utf-8"), "kernel-metadata.json": json.dumps(meta, indent=2).encode("utf-8")}
    man = dict(manifest)
    for f in ("x1tk.py", "kernel-metadata.json"):
        man["push/" + f] = sha(out[f])
    out["MANIFEST.sha256"] = "".join("%s  %s\n" % (man[n], n) for n in sorted(man)).encode("utf-8")
    return out, manifest, meta


def canon(files):
    """{push file: bytes} as --check compares them: the kit blob in x1tk.py -> the sha256 of what it decompresses to,
    and MANIFEST's push/x1tk.py line -> that canonical file's sha (only if the line named the real file). zlib (Python
    3.12) and zlib-ng (CPython 3.14's Windows build) compress the same kit to different bytes; either decompresses."""
    c, pre = dict(files), b'zlib.decompress(base64.b64decode("'
    x = files.get("x1tk.py")
    if x is not None and x.count(pre) == 1:
        i = x.index(pre) + len(pre)
        j = x.index(b'"', i)
        try:
            c["x1tk.py"] = x[:i] + sha(zlib.decompress(base64.b64decode(x[i:j]))).encode() + x[j:]
        except Exception:
            pass
    m = files.get("MANIFEST.sha256")
    if m is not None and x is not None:
        c["MANIFEST.sha256"] = m.replace(("%s  push/x1tk.py\n" % sha(x)).encode(),
                                         ("%s  push/x1tk.py\n" % sha(c["x1tk.py"])).encode())
    return c


def main():
    out, manifest, meta = build()
    if "--check" in sys.argv[1:]:  # Saturday, before the push: push/ must be a fresh build (the kit blob by content)
        have = sorted(os.listdir(PUSH)) if os.path.isdir(PUSH) else []
        got = {f: open(os.path.join(PUSH, f), "rb").read() for f in have}
        cg, co = canon(got), canon(out)
        bad = [f for f in out if f not in got or cg[f] != co[f]]
        bad += [f for f in have if f not in out]
        same = not bad and all(got[f] == out[f] for f in out)
        print("CHECK OK: push/ = a fresh build (%s)%s" % (", ".join("%s %s" % (f, sha(got[f])[:16]) for f in sorted(out)),
              "" if same else "; the kit blob was compressed by another zlib build, its content is identical")
              if not bad else "CHECK FAIL: %s" % bad)
        return 0 if not bad else 1
    os.makedirs(PUSH, exist_ok=True)
    for f in os.listdir(PUSH):  # the push dir holds exactly what is pushed
        os.remove(os.path.join(PUSH, f))
    for f, b in out.items():
        with open(os.path.join(PUSH, f), "wb") as fh:
            fh.write(b)
    with open(os.path.join(HERE, "kit_manifest.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=1, sort_keys=True)
    print("push/x1tk.py %d bytes; kernel %s; sources %s + %s" % (len(out["x1tk.py"]), meta["id"], meta["kernel_sources"],
                                                                meta["model_sources"]))
    print(out["MANIFEST.sha256"].decode(), end="")
    return 0


SCRIPT = r'''# X1-T-K on Kaggle 4xL4 (no submission): sampling temperature 1.0 vs version 7's 0.6, a same-box A/B on the 48 G2c
# outputs with version 7's own server and request code (work_2026-10-27/x1t_kaggle/X1TK_PREREG.md). The runner owns
# the vLLM server; the readout prints the pre-registered verdict. Outputs are always written (try/finally), and the time
# box ends the kernel near 6.8 h, far from Kaggle's 12 h limit.
import base64, hashlib, json, os, signal, subprocess, sys, threading, time, zlib
T0 = time.time()
TEST = os.environ.get("X1TK_TEST") == "1"  # CPU mock only (test_x1tk_mock.py); never set on Kaggle


def tv(name, default):
    return type(default)(os.environ[name]) if TEST and os.environ.get(name) else default


# no new key after ADMIT_S; at STOP_S the runner cancels what is in flight and writes; GRACE_S later the backstop SIGTERMs
# it (it still writes); the readout must be done by END_S
ADMIT_S, STOP_S, GRACE_S, END_S = (tv("X1TK_TEST_ADMIT_S", 5.9 * 3600), tv("X1TK_TEST_STOP_S", 6.75 * 3600),
                                   tv("X1TK_TEST_GRACE_S", 600.0), tv("X1TK_TEST_END_S", 7.0 * 3600))
ROOT = tv("X1TK_TEST_ROOT", "/kaggle/working")
K, O = os.path.join(ROOT, "x1tk_kit"), os.path.join(ROOT, "x1tk")
PY = tv("X1TK_TEST_PY", "/tmp/qenv/bin/python")
MANIFEST = json.loads(r"""@MANIFEST@""")


def log(*a):
    print(time.strftime("%H:%M:%S"), "[x1tk-kernel +%.1fm]" % ((time.time() - T0) / 60), *a, flush=True)


def run(cmd, timeout, tee=None):
    """cmd with its output streamed into this log (and tee); on timeout SIGTERM (the runner then writes its outputs),
    60 s later SIGKILL. -> rc (124 on timeout)"""
    log("$", " ".join(cmd)[:400])
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                         start_new_session=os.name != "nt", errors="replace")
    f = open(tee, "a") if tee else None

    def pump():
        for line in p.stdout:
            print(line, end="", flush=True)
            if f:
                f.write(line)
                f.flush()
    th = threading.Thread(target=pump, daemon=True)
    th.start()
    try:
        rc = p.wait(timeout=max(1, timeout))
    except subprocess.TimeoutExpired:
        log("TIMEOUT after %.0f s: SIGTERM" % timeout)
        try:
            os.killpg(p.pid, signal.SIGTERM) if os.name != "nt" else p.terminate()
            p.wait(60)
        except Exception:
            try:
                os.killpg(p.pid, signal.SIGKILL) if os.name != "nt" else p.kill()
            except Exception:
                pass
        rc = 124
    th.join(10)
    if f:
        f.close()
    return rc


os.makedirs(K, exist_ok=True)
os.makedirs(O, exist_ok=True)
try:
    bad = []
    for k, v in json.loads(zlib.decompress(base64.b64decode("@BLOB@"))).items():
        b = base64.b64decode(v)
        open(os.path.join(K, k), "wb").write(b)
        if hashlib.sha256(b).hexdigest() != MANIFEST.get(k):
            bad.append(k)
    log("X1TK_KIT %s: %d files %s" % ("ok" if not bad and len(MANIFEST) == len(os.listdir(K)) else "BAD", len(MANIFEST),
                                      bad or sorted(MANIFEST)))
    log("time box: admit until +%.2f h, runner stop +%.2f h, backstop +%.2f h, kernel end by +%.2f h" % (
        ADMIT_S / 3600, STOP_S / 3600, (STOP_S + GRACE_S) / 3600, END_S / 3600))
    if bad:
        raise RuntimeError("kit sha mismatch: %s" % bad)
    if not TEST:
        import glob
        W = os.path.dirname(glob.glob("/kaggle/input/**/wheels312/vllm-0.27.1-*.whl", recursive=True)[0])
        TGZ = glob.glob("/kaggle/input/**/python312.tar.gz", recursive=True)[0]
        rc = run(["bash", "-c", "(mkdir -p /tmp/py312 && tar xzf %s -C /tmp/py312 && $(ls /tmp/py312/cpython-3.12*/bin/python3.12 "
                  "| head -1) -m venv /tmp/qenv && /tmp/qenv/bin/pip install --no-index --find-links %s vllm==0.27.1 aiohttp) "
                  "> /tmp/inst.log 2>&1; rc=$?; tail -2 /tmp/inst.log; exit $rc" % (TGZ, W)], 1200)
        log("venv install rc", rc)
        run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,driver_version", "--format=csv,noheader"], 60)
    if not os.path.exists(PY):
        raise RuntimeError("no venv python " + PY)
    extra = []
    for flag, var in (("--model-dir", "X1TK_TEST_MODEL_DIR"), ("--fake-vllm", "X1TK_TEST_FAKE_VLLM"),
                      ("--think-cap", "X1TK_TEST_THINK_CAP"), ("--answer-cap", "X1TK_TEST_ANSWER_CAP"),
                      ("--clients", "X1TK_TEST_CLIENTS"), ("--tick", "X1TK_TEST_TICK"), ("--server-wait", "X1TK_TEST_SERVER_WAIT")):
        if TEST and os.environ.get(var):
            extra += [flag, os.environ[var]]
    rc = run([PY, os.path.join(K, "x1tk_runner.py"), "--kit", K, "--out", O, "--stop-at", str(T0 + STOP_S),
              "--admit-until", str(T0 + ADMIT_S)] + extra, STOP_S + GRACE_S - (time.time() - T0))
    log("runner rc", rc)
except BaseException as e:
    log("X1TK_KERNEL_ERROR %r" % (e,))
finally:
    if not TEST:
        subprocess.run("pkill -f '[v]llm serve'; sleep 5; pkill -9 -f '[v]llm serve'; pkill -9 -f '[V]LLM'", shell=True)
    rx = [sys.executable, os.path.join(K, "x1tk_readout.py"), ROOT, "--json", os.path.join(O, "x1tk_verdict.json")]
    if TEST and os.environ.get("X1TK_TEST_EXPECT_MODEL"):
        rx += ["--expect-model", os.environ["X1TK_TEST_EXPECT_MODEL"], "--expect-caps", os.environ["X1TK_TEST_EXPECT_CAPS"]]
    try:
        open(os.path.join(O, "x1tk_verdict.txt"), "w").close()
        run(rx, max(60, min(900, END_S - (time.time() - T0))), tee=os.path.join(O, "x1tk_verdict.txt"))
    except BaseException as e:
        log("readout failed %r" % (e,))
    log("X1TK_DONE")
'''

if __name__ == "__main__":
    sys.exit(main())
