"""v6 storage insurance (CPU only): runs the cell-1 copy starter and the cell-10 check exactly as built into
hybrid_nb_b/arc-agi2-hybrid-v4.ipynb, with /kaggle/input, /tmp, /proc/mounts and the 900 s delay substituted.
On this Windows laptop the copy runs under Git Bash (no ionice there, so the nice fallback runs); os.killpg /
SIGKILL are shimmed with taskkill. Scenarios: complete copy -> --model-dir; still sleeping / still copying ->
killed + original dir; size mismatch, cp failure, malformed log, no weights -> original dir; the find rule skips
a non-Qwen layers-0 dir; the mount lookup on a Kaggle-like /proc/mounts and its never-raise fallback.
Run: python v6_tests/test_storage.py   (V6_TEST_TMP = parent dir for temp files, optional)"""
import contextlib, glob, io, json, os, shutil, signal, subprocess, sys, tempfile, textwrap, time

ROOT = "C:/Users/eeshs/Downloads/arc-prize-2026"
NB = ROOT + "/work_2026-10-07/hybrid/hybrid_nb_b/arc-agi2-hybrid-v4.ipynb"
cells = json.load(open(NB, encoding="utf-8"))["cells"]
src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])
c1, c10 = src(cells[1]), src(cells[10])
BLK1 = c1[c1.index("# v6 storage insurance"):]
L10 = c10.split("\n")
a = L10.index('    _mdir = ""')
b = [i for i, l in enumerate(L10) if l.startswith('    get_ipython().system(f"env -u PYTHONPATH')][0]
BLK10 = textwrap.dedent("\n".join(L10[a:b]))
assert "--model-dir /tmp/qwen" in BLK10 and "$SECONDS -lt 900 ]" in BLK1 and "timeout 20 nvidia-smi" in BLK1

if os.name == "nt":  # POSIX-only calls used by the cells
    if not hasattr(signal, "SIGKILL"):
        signal.SIGKILL = 9
    os.killpg = lambda pid, sig: subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)

FAIL = []
def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (": " + detail if detail else ""))
    if not ok:
        FAIL.append(name)

def setup(td, qwen=True):
    kin, tmp = os.path.join(td, "kin").replace("\\", "/"), os.path.join(td, "tmp").replace("\\", "/")
    os.makedirs(tmp)
    decoy = os.path.join(kin, "aaa_nvarc", "m"); os.makedirs(decoy)
    open(os.path.join(decoy, "layers-0.safetensors"), "wb").write(b"x" * 10)  # no chat_template.jinja -> not Qwen
    q = os.path.join(kin, "models", "qwen", "1"); os.makedirs(os.path.join(q, "sub"))
    for fn, n in (("layers-0.safetensors", 3 << 20), ("layers-1.safetensors", 2 << 20), ("config.json", 300),
                  ("tokenizer.json", 5000), ("sub/extra.bin", 777)):
        open(os.path.join(q, fn), "wb").write(os.urandom(n))
    if qwen:
        open(os.path.join(q, "chat_template.jinja"), "w").write("{{ x }}")
    mounts = os.path.join(td, "mounts").replace("\\", "/")
    open(mounts, "w").write("overlay / overlay rw,relatime 0 0\n")
    return kin, tmp, mounts

def cell1(kin, tmp, delay):
    code = (BLK1.replace("/kaggle/input/**/layers-0.safetensors", kin + "/**/layers-0.safetensors")
            .replace("$SECONDS -lt 900 ]", f"$SECONDS -lt {delay} ]").replace("fi; sleep 10; done", "fi; sleep 1; done")
            .replace("timeout 20 nvidia-smi", "timeout 20 nvidia_smi_missing_test")  # no GPU trigger: the timer path
            .replace("/tmp/", tmp + "/"))
    ns = {"glob": glob, "os": os, "subprocess": subprocess, "time": time, "_W": kin + "/bundle/wheels312"}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, ns)
    return ns, buf.getvalue()

def cell10(ns, tmp, mounts):
    code = BLK10.replace("/tmp/", tmp + "/").replace("/proc/mounts", mounts)
    ns.update(time=time, json=json, shutil=shutil)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, ns)
    return ns["_mdir"], buf.getvalue()

base = os.environ.get("V6_TEST_TMP") or None
def scenario(name, fn, qwen=True):
    with tempfile.TemporaryDirectory(dir=base) as td:
        kin, tmp, mounts = setup(td, qwen)
        try:
            fn(kin, tmp, mounts)
        except Exception as e:
            check(name, False, repr(e))

def s_complete(kin, tmp, mounts):
    ns, o1 = cell1(kin, tmp, 0)
    check("find rule picks the Qwen dir, not the decoy", ns["_qsrc"] and ns["_qsrc"].replace("\\", "/").endswith("models/qwen/1"), str(ns["_qsrc"]))
    ns["_qcopy"].wait(60)
    md, o = cell10(ns, tmp, mounts)
    check("complete copy -> --model-dir /tmp/qwen", md == f"--model-dir {tmp}/qwen", md)
    check("complete copy log line", "copy finished rc 0" in o and "0 size mismatches" in o and "MB/s" in o
          and "6 files" in o and f"-> {tmp}/qwen" in o and "source " in o, o.strip())
    check("copy log records the priority prefix", "nice -n 19" in open(tmp + "/qwen_copy.log").read(),
          open(tmp + "/qwen_copy.log").read().strip())

def s_sleeping(kin, tmp, mounts):
    ns, _ = cell1(kin, tmp, 30)
    time.sleep(1)
    md, o = cell10(ns, tmp, mounts)
    time.sleep(1)
    check("still sleeping -> killed, original dir", md == "" and "killed before start" in o and ns["_qcopy"].poll() is not None,
          o.strip())

def s_copying(kin, tmp, mounts):
    ns, _ = cell1(kin, tmp, 30)
    open(tmp + "/qwen_copy.log", "w").write(f"start {time.time() - 5:.3f} nice -n 19\n")  # as if cp were running
    md, o = cell10(ns, tmp, mounts)
    time.sleep(1)
    check("still copying -> killed, original dir, elapsed logged", md == "" and "killed while copying" in o and " 5 s," in o
          and ns["_qcopy"].poll() is not None, o.strip())

def s_mismatch(kin, tmp, mounts):
    ns, _ = cell1(kin, tmp, 0)
    ns["_qcopy"].wait(60)
    with open(tmp + "/qwen/layers-1.safetensors", "r+b") as f:
        f.truncate(1000)
    md, o = cell10(ns, tmp, mounts)
    check("size mismatch -> original dir", md == "" and "1 size mismatches" in o and "original dir" in o, o.strip())
    os.remove(tmp + "/qwen/sub/extra.bin")
    md, o = cell10(ns, tmp, mounts)
    check("missing file -> original dir", md == "" and "2 size mismatches" in o, o.strip())

def s_rc(kin, tmp, mounts):
    ns, _ = cell1(kin, tmp, 0)
    ns["_qcopy"].wait(60)
    log = open(tmp + "/qwen_copy.log").read().replace("rc 0", "rc 1")
    open(tmp + "/qwen_copy.log", "w").write(log)
    md, o = cell10(ns, tmp, mounts)
    check("cp failure (rc 1) -> original dir", md == "" and "finished rc 1" in o, o.strip())

def s_malformed(kin, tmp, mounts):
    ns, _ = cell1(kin, tmp, 30)
    open(tmp + "/qwen_copy.log", "w").write("start notanumber\n")
    md, o = cell10(ns, tmp, mounts)
    time.sleep(1)
    check("malformed log -> exception caught, original dir, copy killed", md == "" and "[storage] check failed" in o
          and ns["_qcopy"].poll() is not None, o.strip())

def s_noweights(kin, tmp, mounts):
    ns, o1 = cell1(kin, tmp, 0)
    md, o = cell10(ns, tmp, mounts)
    check("no Qwen weights -> no copy started, original dir", ns["_qcopy"] is None and "no Qwen weights found" in o1
          and md == "" and "[storage] no copy" in o, (o1 + o).strip())

def s_mounts(kin, tmp, mounts):
    open(mounts, "w").write(
        "overlay / overlay rw,relatime,lowerdir=/x 0 0\n"
        "/dev/sdb1 /kaggle ext4 rw 0 0\n"
        "10.0.0.2:/models /kaggle/input/models nfs4 ro,vers=4.1 0 0\n"
        "fuse-ds /kaggle/input/qwen38-vllm0271-py312 fuse.gcsfuse ro 0 0\n"
        "tmpfs /dev/shm tmpfs rw 0 0\n")
    ns = {"time": time}  # no _qsrc: the block only defines _mnt and logs "no copy"
    with contextlib.redirect_stdout(io.StringIO()):
        exec(BLK10.replace("/proc/mounts", mounts), ns)
    m = ns["_mnt"]
    r1 = m("/kaggle/input/models/mikedan7/qwen3-8-27b-fp8-official/pytorch/hf-fp8/1")
    r2 = m("/tmp")
    r3 = m("/kaggle/input/qwen38-vllm0271-py312/wheels312")
    r4 = m("/kaggle/working")
    check("mount of the model dir", r1 == "nfs4 10.0.0.2:/models on /kaggle/input/models", r1)
    check("mount of /tmp (root overlay)", r2 == "overlay overlay on /", r2)
    check("mount of the vLLM bundle", r3.startswith("fuse.gcsfuse "), r3)
    check("mount of /kaggle/working", r4 == "ext4 /dev/sdb1 on /kaggle", r4)
    os.remove(mounts)
    r5 = m("/tmp")
    check("no /proc/mounts -> df -T fallback, never raises", isinstance(r5, str), r5)

for nm, fn in (("complete", s_complete), ("sleeping", s_sleeping), ("copying", s_copying), ("mismatch", s_mismatch),
               ("rc", s_rc), ("malformed", s_malformed), ("mounts", s_mounts)):
    scenario(nm, fn)
scenario("noweights", s_noweights, qwen=False)
print("RESULT", "ALL PASS" if not FAIL else f"FAILED: {FAIL}")
sys.exit(1 if FAIL else 0)
