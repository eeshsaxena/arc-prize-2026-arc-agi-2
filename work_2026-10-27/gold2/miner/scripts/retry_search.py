# Re-run Kaggle list searches whose JSON came back empty (rate limit). Read-only.
import glob, os, subprocess, sys, time, json
d = sys.argv[1]
TERMS = {}
for f in sorted(glob.glob(os.path.join(d, '*.json'))):
    txt = open(f, encoding='utf-8', errors='replace').read()
    if '[' in txt or 'No datasets found' in txt or 'No models found' in txt:
        continue
    TERMS[f] = os.path.basename(f)
orig = {"cpython":"cpython","dflash":"dflash","dspark":"dspark","flashinfer":"flashinfer","gguf_qwen3_8":"gguf qwen3.8","gsq-rco":"gsq-rco","iq3_xxs":"iq3_xxs","llama-cpp":"llama-cpp","llama_cpp":"llama.cpp","qwen4_exp":"qwen4_exp","sglang":"sglang","swift1_5":"swift1.5","thinkingcap":"thinkingcap","w4a16":"w4a16","wheelhouse":"wheelhouse","vllm_0_32":"vllm 0.32","vllm-0-32":"vllm-0-32","vllm_0_31":"vllm 0.31","vllm-0-31":"vllm-0-31","vllm_0_30":"vllm 0.30","vllm_wheels":"vllm wheels","tabby":"tabby","tabbyapi":"tabbyapi","merlin":"merlin","ple":"ple","engram":"engram","flash-next":"flash-next","flashnext":"flashnext","flash_next":"flash next","qwen3_8_flash":"qwen3.8 flash","qwen38":"qwen38","qwen3-8":"qwen3-8","exl3":"exl3","exllamav3":"exllamav3","exllama":"exllama"}
for f, b in TERMS.items():
    kind, key = b[:2], b[3:-5]
    term = orig.get(key, key)
    cmd = ['kaggle', 'datasets' if kind == 'ds' else 'models', 'list', '-s', term, '--sort-by', 'updated' if kind == 'ds' else 'createTime', '--page-size', '200', '--format', 'json']
    for attempt in range(4):
        time.sleep(4)
        p = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
        out = p.stdout
        if '[' in out or 'No datasets found' in out or 'No models found' in out:
            open(f, 'w', encoding='utf-8').write(out); print('ok', b); break
        print('retry', b, p.stderr.strip()[-200:])
