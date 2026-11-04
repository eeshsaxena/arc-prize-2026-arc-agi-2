"""Build the EXP-TB Kaggle kernel (eeshsaxena/arc-exptb), gate G-TB2 (FORGE_PLAN section 3, branch T): version 7's
stage-1 + forced-commit workload at full load on 4x L4 (bench_tb.py: C24, cap 12,288, answer 2,048, 600 s warm-up,
1,500 s window), arms OFF / TB / OFF_2 (ABA drift control), all on version 7's engine: v7 server flags, NO FP8 configs,
NO prefix caching, async scheduling on. TB = the same server plus --reasoning-config (end = TB_PHRASE) and the
patched vllm/v1/sample/thinking_budget_state.py, installed after bench_tb.install_tb_patch's sha check and restored
before OFF_2; when the wheel's file is not v0.27.1's, no arm runs (no quota spent on OFF arms that cannot pass). WITH_C=1 adds a '</think>'-only arm after TB (about 40 more minutes: 3 arms already take ~2.1 h, as
EXP-P did, so it is off by default). Commit run only; readout: tb2_readout.py.

  python build_kernel.py          -> exp_tb.py + kernel-metadata.json (not pushed)
  WITH_C=1 python build_kernel.py
"""
import base64, hashlib, json, os, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
OI = os.path.join(HERE, "..")
W27 = os.path.join(HERE, "..", "..", "..")
FILES = {
    "bench_tb.py": os.path.join(OI, "bench_tb.py"),
    "thinking_budget_state_patched.py": os.path.join(OI, "thinking_budget_state_patched.py"),
    "qwen_phase.py": os.path.join(W27, "v7_snapshot", "qwen_phase.py"),
    "eval2.json": os.path.join(W27, "quant", "kit", "arc-agi_evaluation2_challenges.json"),
}
WITH_C = os.getenv("WITH_C", "0") == "1"
kit, manifest = {}, {}
for name, path in FILES.items():
    b = open(path, "rb").read()
    kit[name] = base64.b64encode(b).decode()
    manifest[name] = hashlib.sha256(b).hexdigest()[:16]
blob = base64.b64encode(zlib.compress(json.dumps(kit).encode(), 9)).decode()

SCRIPT = r'''# EXP-TB on Kaggle 4xL4 (no submission), gate G-TB2: does the in-stream forced commit (thinking_token_budget +
# --reasoning-config, patched holder) beat version 7's two-stage commit on version 7's workload? Arms OFF / TB / OFF_2
# (@ARMS@) on version 7's engine: v7 flags, no FP8 configs, no prefix caching. bench_tb.py = C24, cap 12,288,
# answer 2,048, 600 s warm-up, 1,500 s window; per-output records with token ids for the phrase checks.
import base64, glob, hashlib, json, os, signal, subprocess, sys, time, urllib.request, zlib
T0 = time.time(); HARD = 4.5 * 3600
def log(*a): print(time.strftime("%H:%M:%S"), f"[exptb +{(time.time()-T0)/60:.1f}m]", *a, flush=True)
def sh(c, timeout=None, tail=4000):
    log("$", c[:300])
    try:
        r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (r.stdout + r.stderr); print(out[-tail:], flush=True); return r.returncode
    except subprocess.TimeoutExpired:
        log("TIMEOUT", c[:120]); return 124
K = "/kaggle/working/kit"; B = "/kaggle/working/exptb"
for d in (K, B):
    os.makedirs(d, exist_ok=True)
for k, v in json.loads(zlib.decompress(base64.b64decode("@BLOB@"))).items():
    open(os.path.join(K, k), "wb").write(base64.b64decode(v))
log("kit written:", {f: hashlib.sha256(open(os.path.join(K, f), "rb").read()).hexdigest()[:16] for f in sorted(os.listdir(K))})
W = os.path.dirname(glob.glob("/kaggle/input/**/wheels312/vllm-0.27.1-*.whl", recursive=True)[0])
TGZ = glob.glob("/kaggle/input/**/python312.tar.gz", recursive=True)[0]
M = os.path.dirname(glob.glob("/kaggle/input/**/layers-0.safetensors", recursive=True)[0])
sh(f"env -u PYTHONPATH bash -c '(mkdir -p /tmp/py312 && tar xzf {TGZ} -C /tmp/py312 && $(ls /tmp/py312/cpython-3.12*/bin/python3.12 | head -1) -m venv /tmp/qenv && /tmp/qenv/bin/pip install --no-index --find-links {W} vllm==0.27.1 aiohttp) > /tmp/inst.log 2>&1'; tail -2 /tmp/inst.log", timeout=1200)
PY = "env -u PYTHONPATH /tmp/qenv/bin/python"
SP = glob.glob("/tmp/qenv/lib/python3.12/site-packages")[0]
sys.path.insert(0, K)
from bench_tb import UPSTREAM_SHA, _holder_path, _sha, install_tb_patch, restore_tb_patch, tb_server_args
HOLDER = _holder_path(SP)
state = {"start_sha": _sha(HOLDER), "upstream_sha": UPSTREAM_SHA, "patched_sha": _sha(K + "/thinking_budget_state_patched.py")}
log("holder", HOLDER, "sha", state["start_sha"][:16], "v0.27.1:", state["start_sha"] == UPSTREAM_SHA)
env = dict(os.environ, VLLM_ATTENTION_BACKEND="TRITON_ATTN", VLLM_USE_FLASHINFER_SAMPLER="0", PYTORCH_ALLOC_CONF="expandable_segments:True",
           HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1", HF_HOME="/tmp/hf_home", VLLM_USE_V2_MODEL_RUNNER="0")
env.pop("PYTHONPATH", None)
env["LD_LIBRARY_PATH"] = "/usr/local/nvidia/lib64:" + env.get("LD_LIBRARY_PATH", "")

def serve(tag, extra):
    cmd = ["/tmp/qenv/bin/vllm", "serve", M, "--served-model-name", "qwen38", "--tensor-parallel-size", "4", "--kv-cache-dtype", "fp8",
           "--attention-backend", "TRITON_ATTN", "--max-model-len", "81920", "--max-num-seqs", "24", "--gpu-memory-utilization", "0.94",
           "--reasoning-parser", "qwen3", "--port", "8000", "--language-model-only",
           "--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": 2, "attention_backend": "TRITON_ATTN"})] + extra
    lf = f"{B}/server_{tag}.log"
    p = subprocess.Popen(cmd, stdout=open(lf, "w"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
    t = time.time()
    while time.time() - t < 3000 and p.poll() is None:
        try:
            urllib.request.urlopen("http://localhost:8000/health", timeout=5); break
        except Exception:
            time.sleep(5)
    up = p.poll() is None
    log(f"server {tag} up={up} in {(time.time()-t)/60:.1f} min; holder sha {_sha(HOLDER)[:16]}")
    sh(f"grep -E 'KV cache size|Maximum concurrency|reasoning|async' {lf} | tail -6 | cut -c1-260")
    if not up:
        sh(f"grep -E 'Error|error|Traceback' {lf} | tail -20; tail -15 {lf}")
    return p, up

def stop(p):
    try:
        os.killpg(p.pid, signal.SIGTERM); p.wait(timeout=120)
    except Exception:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            pass
    time.sleep(20)

ARMS = @ARMLIST@
if state["start_sha"] != UPSTREAM_SHA:  # install_tb_patch would refuse: OFF / OFF_2 alone cannot pass G-TB2
    log("HOLDER_NOT_V0271: the wheel's thinking_budget_state.py is not v0.27.1's; no arm run"); ARMS = []
installed = False
try:
    for tag, mode, end in ARMS:
        if HARD - (time.time() - T0) < 2700:
            log("out of time before", tag); break
        if mode == "tb" and not installed:
            installed = install_tb_patch(SP, K + "/thinking_budget_state_patched.py")
            state.update(installed=installed, installed_sha=_sha(HOLDER))
            log("install_tb_patch:", installed, "holder sha", state["installed_sha"][:16])
        if mode == "tb" and not installed:
            log("TB_PATCH_NOT_INSTALLED: venv holder is not v0.27.1's; skipping", tag); continue
        if mode == "off" and _sha(HOLDER) != UPSTREAM_SHA:
            ok = restore_tb_patch(SP); state["restored_before_" + tag] = ok
            log("restore_tb_patch before", tag, ok)
        p, up = serve(tag, tb_server_args(end) if mode == "tb" else [])
        if up:
            sh(f"cd {B} && {PY} -I {K}/bench_tb.py --model-dir {M} --tasks {K}/eval2.json --tag {tag} --mode {mode} --end {end or 'phrase'} "
               f"--out {B}/bench_tb.jsonl --records {B}/bench_tb_records.jsonl", timeout=3000, tail=3000)
            sh(f"grep -cE 'Traceback|EngineDeadError| ERROR ' {B}/server_{tag}.log")
        stop(p)
finally:
    state["restored"] = restore_tb_patch(SP); state["end_sha"] = _sha(HOLDER)
    json.dump(state, open(f"{B}/patch_state.json", "w"), indent=1)
    log("holder restored:", state["restored"])
sh(f"cat {B}/bench_tb.jsonl")
log("EXPTB_DONE")
'''
arms = [("OFF", "off", None), ("TB", "tb", "phrase")] + ([("TB_THINK", "tb", "think")] if WITH_C else []) + \
       [("OFF_2", "off", None)]
script = (SCRIPT.replace("@BLOB@", blob).replace("@ARMLIST@", repr(arms))
          .replace("@ARMS@", " / ".join(t for t, _, _ in arms)))
open(os.path.join(HERE, "exp_tb.py"), "w", encoding="utf-8", newline="\n").write(script)
pilot = json.load(open(os.path.join(W27, "exp1_pilot_kaggle", "kernel-metadata.json")))
meta = dict(pilot, id="eeshsaxena/arc-exptb", title="arc-exptb", code_file="exp_tb.py")
json.dump(meta, open(os.path.join(HERE, "kernel-metadata.json"), "w"), indent=2)
print("exp_tb.py", len(script), "bytes; arms", [t for t, _, _ in arms], "; manifest", manifest)
