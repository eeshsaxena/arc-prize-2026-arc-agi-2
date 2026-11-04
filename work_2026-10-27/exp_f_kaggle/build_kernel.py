"""Build the EXP-F Kaggle kernel (eeshsaxena/arc-expf-fp8tune): tune vLLM 0.27.1's Triton block-FP8 GEMM for our
five Qwen3.8-27B-FP8 TP4 shapes on the L4, then measure steady-state decode throughput untuned (A), tuned (A3) and
untuned again (A, drift control) with the version-7 server flags (QUANT_PLAN.md arm A3). Commit run only.

  python build_kernel.py   -> exp_f.py + kernel-metadata.json
"""
import base64, hashlib, json, os, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
W27 = os.path.join(HERE, "..")
QK = os.path.join(W27, "quant", "kit")
FILES = {
    "tune_fp8_l4.py": os.path.join(QK, "tune_fp8_l4.py"),
    "benchmark_w8a8_block_fp8.py": os.path.join(HERE, "src", "benchmark_w8a8_block_fp8.py"),
    "bench_multi.py": os.path.join(QK, "bench_multi.py"),
    "eval2.json": os.path.join(QK, "arc-agi_evaluation2_challenges.json"),
}
import glob
for f in sorted(glob.glob(os.path.join(HERE, "tuned", "*.json"))):  # v2: configs tuned by v1, no re-tuning
    FILES["cfg/" + os.path.basename(f)] = f
kit, manifest = {}, {}
for name, path in FILES.items():
    b = open(path, "rb").read()
    kit[name] = base64.b64encode(b).decode()
    manifest[name] = hashlib.sha256(b).hexdigest()[:16]
blob = base64.b64encode(zlib.compress(json.dumps(kit).encode(), 9)).decode()

SCRIPT = r'''# EXP-F on Kaggle 4xL4 (no submission): L4-tuned Triton block-FP8 GEMM configs for Qwen3.8-27B-FP8 TP4.
# Tune (vLLM 0.27.1's own tuner, our 5 per-rank shapes) -> bench untuned A -> install configs -> bench A3 -> bench A again.
import base64, glob, json, os, shutil, signal, subprocess, sys, time, urllib.request, zlib
T0 = time.time(); HARD = 5.0 * 3600
def log(*a): print(time.strftime("%H:%M:%S"), f"[expf +{(time.time()-T0)/60:.1f}m]", *a, flush=True)
def sh(c, timeout=None, tail=4000):
    log("$", c[:300])
    try:
        r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (r.stdout + r.stderr); print(out[-tail:], flush=True); return r.returncode
    except subprocess.TimeoutExpired:
        log("TIMEOUT", c[:120]); return 124
K = "/kaggle/working/kit"; B = "/kaggle/working/expf"; CFG = "/kaggle/working/fp8_l4_configs"
for d in (K, B, CFG):
    os.makedirs(d, exist_ok=True)
os.makedirs(K + "/cfg", exist_ok=True)
for k, v in json.loads(zlib.decompress(base64.b64decode("@BLOB@"))).items():
    open(os.path.join(K, k), "wb").write(base64.b64decode(v))
log("kit written:", sorted(os.listdir(K)))
W = os.path.dirname(glob.glob("/kaggle/input/**/wheels312/vllm-0.27.1-*.whl", recursive=True)[0])
TGZ = glob.glob("/kaggle/input/**/python312.tar.gz", recursive=True)[0]
M = os.path.dirname(glob.glob("/kaggle/input/**/layers-0.safetensors", recursive=True)[0])
sh(f"env -u PYTHONPATH bash -c '(mkdir -p /tmp/py312 && tar xzf {TGZ} -C /tmp/py312 && $(ls /tmp/py312/cpython-3.12*/bin/python3.12 | head -1) -m venv /tmp/qenv && /tmp/qenv/bin/pip install --no-index --find-links {W} vllm==0.27.1 aiohttp) > /tmp/inst.log 2>&1'; tail -2 /tmp/inst.log", timeout=1200)
PY = "env -u PYTHONPATH /tmp/qenv/bin/python"
VCFG = glob.glob("/tmp/qenv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/utils/configs")[0]
log("vLLM configs dir:", VCFG, "L4 files before:", [f for f in os.listdir(VCFG) if "L4" in f])
env = dict(os.environ, VLLM_ATTENTION_BACKEND="TRITON_ATTN", VLLM_USE_FLASHINFER_SAMPLER="0", PYTORCH_ALLOC_CONF="expandable_segments:True",
           HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1", HF_HOME="/tmp/hf_home")
env.pop("PYTHONPATH", None)
env["LD_LIBRARY_PATH"] = "/usr/local/nvidia/lib64:" + env.get("LD_LIBRARY_PATH", "")
os.environ.update({k: v for k, v in env.items() if k == "LD_LIBRARY_PATH"})
pre = sorted(glob.glob(K + "/cfg/*.json"))
if len(pre) == 5:  # v2: use the configs v1 tuned on this hardware
    for f in pre:
        shutil.copy(f, CFG)
    rc = 0
else:
    rc = sh(f"cd {K} && {PY} tune_fp8_l4.py --save-path {CFG} --batch-sizes 16,24,48,72,96,128,512,2048", timeout=5400, tail=3000)
cfgs = sorted(f for f in os.listdir(CFG) if f.endswith(".json"))
log("tune exit", rc, "configs:", cfgs)

def serve(tag):
    cmd = ["/tmp/qenv/bin/vllm", "serve", M, "--served-model-name", "qwen38", "--tensor-parallel-size", "4", "--kv-cache-dtype", "fp8",
           "--attention-backend", "TRITON_ATTN", "--max-model-len", "81920", "--max-num-seqs", "24", "--gpu-memory-utilization", "0.94",
           "--reasoning-parser", "qwen3", "--port", "8000", "--language-model-only",
           "--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": 2, "attention_backend": "TRITON_ATTN"})]
    lf = f"{B}/server_{tag}.log"
    p = subprocess.Popen(cmd, stdout=open(lf, "w"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
    t = time.time()
    while time.time() - t < 3000 and p.poll() is None:
        try:
            urllib.request.urlopen("http://localhost:8000/health", timeout=5); break
        except Exception:
            time.sleep(5)
    up = p.poll() is None
    log(f"server {tag} up={up} in {(time.time()-t)/60:.1f} min")
    sh(f"grep -cE 'Using default W8A8 Block FP8' {lf}; grep -cE 'Using configuration from' {lf}; grep -E 'KV cache size' {lf} | tail -1")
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

def bench(tag):
    return sh(f"cd {B} && {PY} -I {K}/bench_multi.py --kind vllm --urls http://localhost:8000 --tasks {K}/eval2.json "
              f"--concurrency 24 --pad-tokens 32000 --max-tokens 16384 --warmup 720 --window 300 --tag {tag} --out {B}/expf_bench.jsonl",
              timeout=1800, tail=2500)

arms = [("A_untuned", False), ("A3_tuned", True), ("A_untuned_2", False)] if len(cfgs) == 5 else [("A_untuned", False)]
for tag, tuned in arms:
    if HARD - (time.time() - T0) < 1800:
        log("out of time before", tag); break
    for f in cfgs:
        dst = os.path.join(VCFG, f)
        if tuned:
            shutil.copy(os.path.join(CFG, f), dst)
        elif os.path.exists(dst):
            os.remove(dst)
    p, up = serve(tag)
    if up:
        bench(tag)
    stop(p)
sh(f"cat {B}/expf_bench.jsonl | cut -c1-600")
log("EXPF_DONE")
'''
script = SCRIPT.replace("@BLOB@", blob)
open(os.path.join(HERE, "exp_f.py"), "w", encoding="utf-8", newline="\n").write(script)
pilot = json.load(open(os.path.join(W27, "exp1_pilot_kaggle", "kernel-metadata.json")))
meta = dict(pilot, id="eeshsaxena/arc-expf-fp8tune", title="arc-expf-fp8tune", code_file="exp_f.py")
json.dump(meta, open(os.path.join(HERE, "kernel-metadata.json"), "w"), indent=2)
print("exp_f.py", len(script), "bytes; manifest", manifest)
