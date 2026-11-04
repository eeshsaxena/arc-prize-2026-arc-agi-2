#!/usr/bin/env python3
"""verify-data v3 [M from V]: KV room for Flash-Next EXL3 3.05 bpw on 4x L4 under exllamav3, re-derived from the
engine's own cache layout instead of an FP8 KV assumption (exllamav3 has no FP8 KV: FP16 or k/v_bits 2..8 quant).

Sources [V]:
  - QSA KV: 12 QSA layers x 2 KV heads x 256 dim (fn_config.json via gold2/miner_facts/web/fn_config.json);
  - indexer side planes stay fp16 whatever the KV storage: raw 128 + pooled 32 values per token per layer
    (gold2/miner-engine/raw/exl3/v1.6.3/exllamav3_cache_qsa.py, QSAPlanes docstring);
  - the draft (MTP) cache "Must be same size as main cache" (exllamav3_generator_generator.py docstring, line ~85),
    tabby draft_cache_mode default FP16 (integration/raw/tabby/backends_exllamav3_model.py line 257);
  - MTP = 1 sparse-attention MoE layer (miner_facts); weights 52.33 GB incl. MTP (mtp_bits 3; kibuna file listing);
  - jobs reserve pages for prompt + max_rq_tokens (+ draft window) at start
    (exllamav3_generator_job.py 1286-1330; pagetable.prepare); tabby sets max_rq_tokens = chunk_size only when
    output chunking is on (miner-engine/raw/tabby/8abf805/backends_exllamav3_model.py 627, 865-881).
Per-GPU usable memory: L4 = 22.49 GiB; our vLLM run used 19.0 GiB/GPU for weights + KV [V miner_facts facts.json].
Run: python -X utf8 v3_kv_room.py"""
GiB, KiB = 2 ** 30, 2 ** 10
L_QSA, KVH, HD = 12, 2, 256
IDX = (128 + 32) * 2                    # bytes per token per QSA layer, fp16 side planes
kv = lambda bits: L_QSA * KVH * HD * 2 * bits / 8 + L_QSA * IDX   # K+V + planes, bytes/token
mtp = lambda bits: 1 * KVH * HD * 2 * bits / 8 + IDX
W = 52.33e9 / GiB
GDN_STATE = 24 * 36 * 48 * 128 * 128 * 2 / GiB   # fp16 recurrent state for 24 seqs (tabby default fp16)
for lab, per_gpu in (('our vLLM budget 19.0 GiB/GPU', 19.0), ('aggressive 21.5 GiB/GPU', 21.5)):
    room = 4 * per_gpu - W - GDN_STATE - 4 * 0.5      # 0.5 GiB/GPU workspace + TP buffers [U]
    print(f'{lab}: weights {W:.1f} GiB, GDN state (C24) {GDN_STATE:.1f} GiB -> cache room {room:.1f} GiB')
    for name, b in (('FP16 KV + FP16 MTP cache', kv(16) + mtp(16)), ('8-bit KV (8,8) + FP16 MTP cache', kv(8) + mtp(16)),
                    ('4-bit KV (4,4) + FP16 MTP cache', kv(4) + mtp(16)), ('miner_facts FP8, no MTP cache', 12.0 * KiB + 0.38 * KiB)):
        tok = room * GiB / b
        print(f'   {name:34s} {b / KiB:5.1f} KiB/token -> {tok / 1e6:4.2f}M tokens; '
              f'full-reservation seqs at 61,440 + 7.2K prompt + 2K: {tok / 70700:4.1f}; at mean live 45K: {tok / 45000:4.1f}')
print('\n27B FP8 on vLLM 0.27.1, measured pool 1,231,485 tokens [V HANDOFF/miner_facts]')
