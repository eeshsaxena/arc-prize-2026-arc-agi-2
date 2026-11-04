"""Build the EXP-P Kaggle kernel (eeshsaxena/arc-expp-prefixcache): version 7's stage-1 + forced-commit workload at
full load on 4x L4, prefix caching OFF / ON / OFF (ABA drift control), all arms on v7.1's engine (v7 server flags +
EXP-F's L4-tuned block-FP8 configs). ON adds what v8-A uses: --enable-prefix-caching --no-async-scheduling
--mamba-cache-mode align (+ --enable-prompt-tokens-details for the cached-token readout). Commit run only.

  python build_kernel.py   -> exp_p.py + kernel-metadata.json
"""
import base64, glob, hashlib, json, os, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
W27 = os.path.join(HERE, "..")
FILES = {
    "bench_pc.py": os.path.join(HERE, "bench_pc.py"),
    "qwen_phase.py": os.path.join(W27, "v7_snapshot", "qwen_phase.py"),
    "eval2.json": os.path.join(W27, "quant", "kit", "arc-agi_evaluation2_challenges.json"),
}
for f in sorted(glob.glob(os.path.join(W27, "exp_f_kaggle", "tuned", "*.json"))):
    FILES["cfg/" + os.path.basename(f)] = f
assert sum(k.startswith("cfg/") for k in FILES) == 5
kit, manifest = {}, {}
for name, path in FILES.items():
    b = open(path, "rb").read()
    kit[name] = base64.b64encode(b).decode()
    manifest[name] = hashlib.sha256(b).hexdigest()[:16]
blob = base64.b64encode(zlib.compress(json.dumps(kit).encode(), 9)).decode()

SCRIPT = r'''# EXP-P on Kaggle 4xL4 (no submission): does prefix caching remove the forced commit's re-prefill on version 7's
# workload? Arms OFF / ON / OFF on the v7.1 engine (v7 flags + L4-tuned FP8 configs). bench_pc.py = stage 1 to a
# 12,288 cap, then prompt + trace + FORCE_COMMIT, 24 streams, 600 s warm-up, 1500 s window.
import base64, glob, json, os, shutil, signal, subprocess, sys, time, urllib.request, zlib
T0 = time.time(); HARD = 4.5 * 3600
def log(*a): print(time.strftime("%H:%M:%S"), f"[expp +{(time.time()-T0)/60:.1f}m]", *a, flush=True)
def sh(c, timeout=None, tail=4000):
    log("$", c[:300])
    try:
        r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (r.stdout + r.stderr); print(out[-tail:], flush=True); return r.returncode
    except subprocess.TimeoutExpired:
        log("TIMEOUT", c[:120]); return 124
K = "/kaggle/working/kit"; B = "/kaggle/working/expp"
for d in (K, K + "/cfg", B):
    os.makedirs(d, exist_ok=True)
for k, v in json.loads(zlib.decompress(base64.b64decode("@BLOB@"))).items():
    open(os.path.join(K, k), "wb").write(base64.b64decode(v))
log("kit written:", sorted(os.listdir(K)))
W = os.path.dirname(glob.glob("/kaggle/input/**/wheels312/vllm-0.27.1-*.whl", recursive=True)[0])
TGZ = glob.glob("/kaggle/input/**/python312.tar.gz", recursive=True)[0]
M = os.path.dirname(glob.glob("/kaggle/input/**/layers-0.safetensors", recursive=True)[0])
sh(f"env -u PYTHONPATH bash -c '(mkdir -p /tmp/py312 && tar xzf {TGZ} -C /tmp/py312 && $(ls /tmp/py312/cpython-3.12*/bin/python3.12 | head -1) -m venv /tmp/qenv && /tmp/qenv/bin/pip install --no-index --find-links {W} vllm==0.27.1 aiohttp) > /tmp/inst.log 2>&1'; tail -2 /tmp/inst.log", timeout=1200)
PY = "env -u PYTHONPATH /tmp/qenv/bin/python"
VCFG = glob.glob("/tmp/qenv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/utils/configs")[0]
for f in glob.glob(K + "/cfg/*.json"):
    shutil.copy(f, VCFG)
log("tuned FP8 configs installed:", len(glob.glob(VCFG + "/*NVIDIA_L4*")))
env = dict(os.environ, VLLM_ATTENTION_BACKEND="TRITON_ATTN", VLLM_USE_FLASHINFER_SAMPLER="0", PYTORCH_ALLOC_CONF="expandable_segments:True",
           HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1", HF_HOME="/tmp/hf_home")
env.pop("PYTHONPATH", None)
env["LD_LIBRARY_PATH"] = "/usr/local/nvidia/lib64:" + env.get("LD_LIBRARY_PATH", "")
PC = ["--enable-prefix-caching", "--no-async-scheduling", "--mamba-cache-mode", "align", "--enable-prompt-tokens-details"]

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
    log(f"server {tag} up={up} in {(time.time()-t)/60:.1f} min")
    sh(f"grep -cE 'Using configuration from' {lf}; grep -E 'KV cache size|prefix|Prefix|mamba' {lf} | tail -6 | cut -c1-240")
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

for tag, extra in (("OFF", []), ("ON", PC), ("OFF_2", [])):
    if HARD - (time.time() - T0) < 2700:
        log("out of time before", tag); break
    p, up = serve(tag, extra)
    if up:
        sh(f"cd {B} && {PY} -I {K}/bench_pc.py --model-dir {M} --tasks {K}/eval2.json --tag {tag} --out {B}/bench_pc.jsonl",
           timeout=3000, tail=3000)
        sh(f"grep -E 'Prefix cache hit rate|prefix cache' {B}/server_{tag}.log | tail -2 | cut -c1-300")
    stop(p)
sh(f"cat {B}/bench_pc.jsonl")
log("EXPP_DONE")
'''
script = SCRIPT.replace("@BLOB@", blob)
open(os.path.join(HERE, "exp_p.py"), "w", encoding="utf-8", newline="\n").write(script)
pilot = json.load(open(os.path.join(W27, "exp1_pilot_kaggle", "kernel-metadata.json")))
meta = dict(pilot, id="eeshsaxena/arc-expp-prefixcache", title="arc-expp-prefixcache", code_file="exp_p.py")
json.dump(meta, open(os.path.join(HERE, "kernel-metadata.json"), "w"), indent=2)
print("exp_p.py", len(script), "bytes; manifest", {k: v for k, v in manifest.items() if not k.startswith("cfg/")})
