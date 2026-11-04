"""Build the EXP-T Kaggle kernel (eeshsaxena/arc-expt-thinkingcap): ThinkingCap-Qwen3.8-27B-FP8 through the G2c
protocol on the 48 baseline outputs, on 4x L4 with the version-7 server flags. Commit run only, no submission.
The kit is embedded zlib + base64 (Kaggle refuses a 1.6 MB script; EXP-1 pilot lesson).

  python build_kernel.py   -> exp_t.py + kernel-metadata.json + kit_manifest.json
"""
import base64, hashlib, json, os, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
W27 = os.path.join(HERE, "..")
GR = os.path.join(W27, "gold_rental", "kit")
FILES = {
    "g2c.py": os.path.join(W27, "quant", "kit", "g2c.py"),
    "qwen_phase.py": os.path.join(W27, "v7_snapshot", "qwen_phase.py"),
    "g2c_targets.json": os.path.join(W27, "quant", "kit", "g2c_targets.json"),
    "ev2_ch.json": os.path.join(GR, "ev2_ch.json"),
    "ev2_sol.json": os.path.join(GR, "ev2_sol.json"),
    "g2c_baseline_per_output.json": os.path.join(GR, "g2c_baseline_per_output.json"),
    "exp_t_score.py": os.path.join(HERE, "exp_t_score.py"),
}
MODEL = "nischaydnk/thinkingcap-qwen38-27b-fp8/PyTorch/fp8/1"

kit, manifest = {}, {}
for name, path in FILES.items():
    b = open(path, "rb").read()
    if name == "g2c.py":
        old = b'sys.path.insert(0, "/workspace/kit")'
        assert b.count(old) == 1
        b = b.replace(old, b'sys.path.insert(0, "/kaggle/working/kit")')
    kit[name] = base64.b64encode(b).decode()
    manifest[name] = hashlib.sha256(b).hexdigest()[:16]
blob = base64.b64encode(zlib.compress(json.dumps(kit).encode(), 9)).decode()

SCRIPT = r'''# EXP-T on Kaggle 4xL4 (no submission): ThinkingCap-Qwen3.8-27B-FP8 vs our Qwen3.8-27B-FP8, G2c protocol on the
# same 48 NVARC-failed eval2 outputs (work_2026-10-27/exp_t_kaggle/EXPT_PREREG.md). Version-7 server flags.
import base64, glob, json, os, signal, subprocess, sys, time, urllib.request, zlib
T0 = time.time(); HARD = 6.0 * 3600
def log(*a): print(time.strftime("%H:%M:%S"), f"[expt +{(time.time()-T0)/60:.1f}m]", *a, flush=True)
def sh(c, timeout=None, tail=4000):
    log("$", c[:300])
    try:
        r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (r.stdout + r.stderr); print(out[-tail:], flush=True); return r.returncode
    except subprocess.TimeoutExpired:
        log("TIMEOUT", c[:120]); return 124
K = "/kaggle/working/kit"; B = "/kaggle/working/expt"; os.makedirs(K, exist_ok=True); os.makedirs(B, exist_ok=True)
for k, v in json.loads(zlib.decompress(base64.b64decode("@BLOB@"))).items():
    open(os.path.join(K, k), "wb").write(base64.b64decode(v))
log("kit written:", sorted(os.listdir(K)))
W = os.path.dirname(glob.glob("/kaggle/input/**/wheels312/vllm-0.27.1-*.whl", recursive=True)[0])
TGZ = glob.glob("/kaggle/input/**/python312.tar.gz", recursive=True)[0]
cands = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/config.json", recursive=True)
         if "thinkingcap" in p.lower() and glob.glob(os.path.join(os.path.dirname(p), "*.safetensors"))]
log("model candidates:", cands)
M = cands[0]
sh(f"ls -la {M} | head -40; du -sh {M}", timeout=600)
sh(f"python3 -c \"import json;c=json.load(open('{M}/config.json'));print(c.get('architectures'),c.get('model_type'));"
   f"tc=c.get('text_config') or {{}};print('mtp layers',tc.get('mtp_num_hidden_layers'),c.get('mtp_num_hidden_layers'))\"")
rc = sh(f"env -u PYTHONPATH bash -c '(mkdir -p /tmp/py312 && tar xzf {TGZ} -C /tmp/py312 && $(ls /tmp/py312/cpython-3.12*/bin/python3.12 | head -1) -m venv /tmp/qenv && /tmp/qenv/bin/pip install --no-index --find-links {W} vllm==0.27.1 aiohttp) > /tmp/inst.log 2>&1'; tail -2 /tmp/inst.log", timeout=1200)
PY = "env -u PYTHONPATH /tmp/qenv/bin/python"
env = dict(os.environ, VLLM_ATTENTION_BACKEND="TRITON_ATTN", VLLM_USE_FLASHINFER_SAMPLER="0", PYTORCH_ALLOC_CONF="expandable_segments:True",
           HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1", HF_HOME="/tmp/hf_home")
env.pop("PYTHONPATH", None)
env["LD_LIBRARY_PATH"] = "/usr/local/nvidia/lib64:" + env.get("LD_LIBRARY_PATH", "")
cmd = ["/tmp/qenv/bin/vllm", "serve", M, "--served-model-name", "qwen38", "--tensor-parallel-size", "4", "--kv-cache-dtype", "fp8",
       "--attention-backend", "TRITON_ATTN", "--max-model-len", "81920", "--max-num-seqs", "24", "--gpu-memory-utilization", "0.94",
       "--reasoning-parser", "qwen3", "--port", "8000", "--language-model-only",
       "--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": 2, "attention_backend": "TRITON_ATTN"})]
srv = subprocess.Popen(cmd, stdout=open(B + "/vllm_server.log", "w"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
up = False
while time.time() - T0 < 3600 and srv.poll() is None:
    try:
        urllib.request.urlopen("http://localhost:8000/health", timeout=5); up = True; break
    except Exception:
        time.sleep(5)
log("server up:", up)
if not up:
    sh(f"grep -E 'Error|error|Traceback|KV cache|speculative' {B}/vllm_server.log | tail -40; tail -30 {B}/vllm_server.log")
else:
    sh(f"grep -E 'KV cache size|Maximum concurrency|speculative|mtp|MTP' {B}/vllm_server.log | tail -10")
    left = HARD - (time.time() - T0)
    G = (f"{PY} -I {K}/g2c.py run --model-dir {M} --tasks {K}/ev2_ch.json --solutions {K}/ev2_sol.json "
         f"--targets {K}/g2c_targets.json --traces {B}/g2c_traces_T.jsonl --max-outputs 48 --concurrency 24 "
         f"--admit-minutes {max(30, int(left / 60) - 60)}")
    rc = sh(f"cd {B} && {G}", timeout=int(max(600, left - 900)), tail=12000)
    log("g2c exit", rc)
    sh(f"grep -E 'Avg generation throughput' {B}/vllm_server.log | tail -5 | cut -c1-260")
    sh(f"grep -E 'Mean acceptance length|Draft acceptance' {B}/vllm_server.log | tail -3 | cut -c1-260")
    if os.path.exists(f"{B}/g2c_traces_T.jsonl"):
        sh(f"cd {B} && {PY} -I {K}/exp_t_score.py --traces {B}/g2c_traces_T.jsonl --baseline {K}/g2c_baseline_per_output.json --partial",
           timeout=900, tail=6000)
try:
    os.killpg(srv.pid, signal.SIGTERM); srv.wait(timeout=60)
except Exception:
    pass
log("EXPT_DONE")
'''
script = SCRIPT.replace("@BLOB@", blob)
open(os.path.join(HERE, "exp_t.py"), "w", encoding="utf-8", newline="\n").write(script)
pilot = json.load(open(os.path.join(W27, "exp1_pilot_kaggle", "kernel-metadata.json")))
meta = dict(pilot, id="eeshsaxena/arc-expt-thinkingcap", title="arc-expt-thinkingcap", code_file="exp_t.py",
            model_sources=[MODEL])
json.dump(meta, open(os.path.join(HERE, "kernel-metadata.json"), "w"), indent=2)
json.dump(manifest, open(os.path.join(HERE, "kit_manifest.json"), "w"), indent=1)
print("exp_t.py", len(script), "bytes; model", MODEL, "; manifest", manifest)
