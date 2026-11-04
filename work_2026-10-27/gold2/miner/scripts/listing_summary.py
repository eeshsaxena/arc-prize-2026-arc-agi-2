# Summarise saved Kaggle file listings (dsfiles_*.txt / mdfiles_*.txt): file count, total bytes, newest file date,
# and for wheelhouses the CPython ABI tags, key package versions (torch/vllm/exllamav3/sglang/flashinfer/triton),
# CUDA flavour and the highest manylinux glibc tag. Pure text parsing of listings already on disk.
# Usage: python -I listing_summary.py OUT.txt listing.txt [listing.txt ...]
import re, sys, os, collections
out = sys.argv[1]
KEY = ('torch', 'vllm', 'exllamav3', 'sglang', 'sglang_kernel', 'sgl_kernel', 'flashinfer_python', 'flashinfer_jit_cache',
       'flashinfer_jit_cache_sm89', 'triton', 'transformers', 'nvidia_cuda_runtime', 'nvidia_cuda_runtime_cu12',
       'compressed_tensors', 'flash_attn', 'llama_cpp_python', 'tilelang', 'tokenspeed_triton')
lines_out = []
for path in sys.argv[2:]:
    files = []
    for line in open(path, encoding='utf-8', errors='replace'):
        m = re.match(r'^(\S.*?)\s+(\d+)\s+(\d{4}-\d\d-\d\d)', line)
        if m and not line.startswith('name'):
            files.append((m.group(1), int(m.group(2)), m.group(3)))
    seen = {}
    for f in files:
        seen[f[0]] = f
    files = list(seen.values())
    tot = sum(f[1] for f in files)
    newest = max((f[2] for f in files), default='-')
    whl = [f for f in files if f[0].endswith('.whl')]
    abis = collections.Counter()
    glibc = []
    keyv = {}
    for name, size, _ in whl:
        base = os.path.basename(name)
        parts = base[:-4].split('-')
        if len(parts) >= 5:
            pkg, ver, py, abi, plat = parts[0], parts[1], parts[-3], parts[-2], parts[-1]
            abis[py] += 1
            for g in re.findall(r'manylinux_(\d+)_(\d+)', plat):
                glibc.append((int(g[0]), int(g[1])))
            if pkg.lower() in KEY:
                keyv[pkg.lower()] = '%s(%s,%s,%.0fMB)' % (ver, py, plat.split('.')[0][:22], size / 1e6)
    gmax = max(glibc) if glibc else None
    lines_out.append('### %s' % os.path.basename(path))
    lines_out.append('    files=%d total_bytes=%d (%.2f GB) newest_file=%s wheels=%d' % (len(files), tot, tot / 1e9, newest, len(whl)))
    if whl:
        lines_out.append('    py_tags=%s  max_manylinux_glibc=%s' % (dict(abis.most_common()), '%d.%d' % gmax if gmax else '-'))
        lines_out.append('    key: ' + '; '.join('%s=%s' % kv for kv in sorted(keyv.items())))
    big = sorted([f for f in files if not f[0].endswith('.whl')], key=lambda f: -f[1])[:4]
    if big:
        lines_out.append('    largest non-wheel: ' + '; '.join('%s %d' % (f[0], f[1]) for f in big))
open(out, 'w', encoding='utf-8').write('\n'.join(lines_out) + '\n')
print('\n'.join(lines_out))
