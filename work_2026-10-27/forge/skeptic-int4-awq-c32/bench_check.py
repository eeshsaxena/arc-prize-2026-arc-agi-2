"""Calibrate engine_sim2's overload behaviour on the 10-07 rental bench (qwen38/g2_results/results.jsonl):
FP8 TP4 MTP2, pad 32K, max_tokens 8192, 420-s window: C24 400.1 tok/s (KV .831, running 23.8);
C32 342.7 tok/s (KV .933, running 27.6) => C32/C24 = 0.857. Fresh-prompt prefill at 5,000 tok/s (the rental finished 24 x ~38K prompts inside its 240-s warm-up; 0 requests finished in the window)."""
import random, sys
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/skeptic-int4-awq-c32')
import engine_sim2 as E
FP8 = 1231485
def bench(C, pool, warm=300.0, window=420.0, **kw):
    kw.setdefault('pre_rate', 5000.0)  # fresh 32K-pad prompts: the rental prefilled 24 x ~38K inside its 240-s warm-up
    rnd = random.Random(1)
    src = lambda: (32000 + rnd.choice(E.TR)[0], 8192, False, False)
    # engine() counts after t>240 in bench mode; emulate a longer warm-up by shifting: run warm+window, subtract warm-only run
    a = E.engine(C, pool, src, minutes=(warm + window) / 60, bench=True, **kw)
    rnd = random.Random(1)
    src = lambda: (32000 + rnd.choice(E.TR)[0], 8192, False, False)
    b = E.engine(C, pool, src, minutes=warm / 60, bench=True, **kw)
    gen = a['gen_M'] - b['gen_M']
    return gen * 1e6 / window, a['preempt'] - b['preempt']
for adm in ('full', 'chunk'):
    r24, p24 = bench(24, FP8, admit=adm); r32, p32 = bench(32, FP8, admit=adm)
    i32, pi = bench(32, 1.48e6, admit=adm, g_ms=6.0); i24, _ = bench(24, 1.48e6, admit=adm, g_ms=6.0)
    print(f'admit={adm:5s}: FP8 C24 {r24:5.0f} tok/s | FP8 C32 {r32:5.0f} (ratio {r32/r24:.3f}, obs 0.857; preempt {p32}) | '
          f'INT4 1.48M g6: C24 {i24:5.0f} ({i24/r24:.3f}x), C32 {i32:5.0f} ({i32/r24:.3f}x vs FP8 C24; preempt {pi})')
