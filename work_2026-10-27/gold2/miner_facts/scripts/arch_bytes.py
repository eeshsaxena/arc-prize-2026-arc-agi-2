"""[M] Architecture arithmetic, Qwen3.8-Flash-Next vs Qwen3.8-27B, for TP4 decode on 4x L4.
Config facts [V]: FN = work_2026-10-27/gold2/miner_facts/web/fn_config.json (official HF config.json, identical text_config to
kibuna's EXL3 copy); 27B = work_2026-10-23/qwen38_tokenizer/config.json. Memory budget [V]: our v5 commit log
(work_2026-10-23/v4b_v5_commit/vllm_server.log): 7.1 GiB weights + 11.9 GiB KV per GPU at --gpu-memory-utilization 0.94,
KV pool 1,231,485 tokens. Expert coverage uses a uniform-routing UPPER bound (real routing is skewed -> fewer experts)."""
GiB = 2**30
fn = dict(L=48, full=12, gdn=36, kvh=2, hd=256, vh=48, vd=128, kd=128, hidden=2560, E=512, k=10, inter=640, idx_dim=128, idx_r=4)
d27 = dict(L=64, full=16, gdn=48, kvh=4, hd=256, vh=48, vd=128, kd=128, hidden=5120)
def kv_tok(m, b): return m['full'] * 2 * m['kvh'] * m['hd'] * b
def gdn_state(m): return m['gdn'] * m['vh'] * m['vd'] * m['kd'] * 4  # fp32 recurrent state (mamba_ssm_dtype float32)
print('KV bytes/token  FN: %.1f KiB (FP8) %.1f KiB (BF16) + indexer %.2f KiB ; 27B: %.1f KiB (FP8) %.1f KiB (BF16)' % (
    kv_tok(fn, 1) / 1024, kv_tok(fn, 2) / 1024, fn['full'] * fn['idx_dim'] * 1 / fn['idx_r'] / 1024, kv_tok(d27, 1) / 1024, kv_tok(d27, 2) / 1024))
print('GDN recurrent state per sequence  FN: %.0f MB ; 27B: %.0f MB' % (gdn_state(fn) / 1e6, gdn_state(d27) / 1e6))
print('TP all-reduce payload per token (2 per layer x hidden x BF16)  FN: %.2f MB ; 27B: %.2f MB (FN/27B = %.2f; assumes GR writes a hidden-wide block output)' % (
    fn['L'] * 2 * fn['hidden'] * 2 / 1e6, d27['L'] * 2 * d27['hidden'] * 2 / 1e6, (fn['L'] * fn['hidden']) / (d27['L'] * d27['hidden'])))
per_expert = 3 * fn['hidden'] * fn['inter']
expert_params = per_expert * fn['E'] * fn['L']
print('Routed-expert params: %.1fB (of 125B); active per token: %.2fB routed+shared' % (expert_params / 1e9, per_expert * (fn['k'] + 1) * fn['L'] / 1e9))
CTX = 7181 + 52142 / 2  # mean context during stage-1 generation in our traces (prompt + half the mean trace)
for seqs, kspec in ((24, 2), (12, 2), (8, 3)):
    ntok = seqs * (kspec + 1)
    cov = 1 - (1 - fn['k'] / fn['E']) ** ntok
    print('\nDecode step: %d seqs, MTP k=%d -> %d verify tokens/step; uniform expert coverage upper bound %.0f%%' % (seqs, kspec, ntok, 100 * cov))
    rows = []
    # 27B FP8: whole model read once per step (~27.8B params incl lm_head), KV FP8 at CTX, GDN state r+w
    w27 = 27.8e9 * 1.0
    kv27 = seqs * CTX * kv_tok(d27, 1)
    g27 = seqs * gdn_state(d27) * 2
    rows.append(('27B FP8 (ours, vLLM 0.27.1)', w27, kv27, g27))
    for name, bpw_exp, dense_b in (('FN W4A16 (vLLM>=0.32 / Merlin)', 4.25, 4.2e9 * 1.0), ('FN EXL3 3.05 bpw (exllamav3)', 3.05, 4.2e9 * 5 / 8)):
        w = cov * expert_params * bpw_exp / 8 + dense_b
        kv = seqs * min(CTX, 2048) * kv_tok(fn, 1) + seqs * CTX / fn['idx_r'] * fn['full'] * fn['idx_dim']
        g = seqs * gdn_state(fn) * 2
        rows.append((name, w, kv, g))
    for name, w, kv, g in rows:
        print('  %-34s weights %5.1f GB | KV/indexer %5.1f GB | GDN state r+w %4.1f GB | total %5.1f GB/step' % (name, w / 1e9, kv / 1e9, g / 1e9, (w + kv + g) / 1e9))
# KV pool on 4x L4 from our measured per-GPU budget
budget = 4 * (7.1 + 11.9) * GiB
for name, wbytes in (('27B FP8 (measured)', 4 * 7.1 * GiB), ('FN W4A16 + FP8 PLE offloaded (72.6 GB on GPU)', 72.6e9), ('FN EXL3 3.05 (52.3 GB, n-gram table off GPU)', 52.3e9)):
    free = budget - wbytes
    per_tok = kv_tok(d27, 1) if name.startswith('27B') else kv_tok(fn, 1) + fn['full'] * fn['idx_dim'] / fn['idx_r']
    state24 = 24 * (gdn_state(d27) if name.startswith('27B') else gdn_state(fn))
    print('\nKV room %-48s %.1f GiB free -> ~%.2fM tokens after 24 GDN states (%.1f GiB)' % (name, free / GiB, (free - state24) / per_tok / 1e6, state24 / GiB))
print('\n(27B check: measured pool 1,231,485 tokens; the formula gives the attention-only bound above, vLLM also pages GDN state.)')
