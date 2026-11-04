# CPU check of the hybrid's offline vLLM install with the SAME attachments as the hybrid notebook
# (the unsloth patch utility kernel is on sys.path read-only, which broke the first attempt).
import glob, os, subprocess, sys, time
print("PYTHONPATH =", os.environ.get("PYTHONPATH"))
print("sys.path has kaggle/usr/lib:", [p for p in sys.path if "/kaggle/usr/lib" in p])
whl = glob.glob("/kaggle/input/**/vllm-0.27.1-*.whl", recursive=True)
W = os.path.dirname(whl[0]); print("wheels:", W)
t0 = time.time()
cmd = ("env -u PYTHONPATH bash -c '"
       f"(pip install --no-index --find-links {W} --target /tmp/vtool --ignore-installed virtualenv"
       " && PYTHONPATH=/tmp/vtool python -m virtualenv /tmp/qenv"
       f" && /tmp/qenv/bin/pip install --no-index --find-links {W} vllm==0.27.1 aiohttp"
       " && touch /tmp/qenv_ok) > /tmp/qenv_install.log 2>&1'")
print(cmd)
rc = subprocess.run(cmd, shell=True).returncode
print("rc", rc, "ok-marker", os.path.exists("/tmp/qenv_ok"), f"{time.time()-t0:.0f}s")
print(open("/tmp/qenv_install.log").read()[-2500:])
r = subprocess.run("env -u PYTHONPATH /tmp/qenv/bin/python -c \"import sys, vllm, torch, transformers, aiohttp; "
                   "print('vllm', vllm.__version__, 'torch', torch.__version__, 'tf', transformers.__version__); "
                   "print([p for p in sys.path if 'kaggle' in p])\"", shell=True, capture_output=True, text=True)
print(r.stdout, r.stderr[-1500:])
print("INSTALL_TEST_OK" if r.returncode == 0 and os.path.exists("/tmp/qenv_ok") else "INSTALL_TEST_FAILED")
