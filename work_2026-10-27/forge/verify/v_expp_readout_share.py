"""verify (expp-real-cap-readout): independent fluid estimate of the prefix-caching gain at EXP-P's bench caps
(12,288/2,048) vs the real caps (61,440/6,144), with NO KV-pressure term (G9-like), using a decode-step model fitted
to Kaggle logs instead of el1's rental fit. Also prints el1's step model vs the Kaggle-logged decode rates.
Inputs (read-only): the 104 saved traces (G2c 48 + MEAS-1 holdout 56)."""
import json
B = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/"
TR = []
for p in (B + "gold_rental/kit/g2c_traces.jsonl", B + "meas1/holdout_traces.jsonl"):
    for l in open(p, encoding="utf-8"):
        r = json.loads(l); f = r["mode"] == "forced"
        TR.append((r["prompt_tokens"], r["stage1_tokens"], f, (r.get("stage2_tokens") or 0) if f else 0))
GB = lambda ctx: 24 * ctx * 8192 / 1e9
el1 = lambda ctx: 24 * 2.6 / (0.782 * (70.8 + 11.91 * GB(ctx)) / 1000)
# Kaggle points: v7 commit log 599 tok/s at 24 running, ~7.5K ctx (KV 29.6%); EXP-F v2 391 tok/s at 32K pad + 16K decode (~40K)
a_k = None
s1, s2 = 24 * 2.6 / 599 * 1000, 24 * 2.6 / 391 * 1000
slope = (s2 - s1) / (GB(40000) - GB(7500)); icpt = s1 - slope * GB(7500)
kag = lambda ctx: 24 * 2.6 / ((icpt + slope * GB(ctx)) / 1000)
print(f"Kaggle-fit step = {icpt:.1f} ms + {slope:.2f} ms/GB   (el1 x kappa: {0.782 * 70.8:.1f} + {0.782 * 11.91:.2f})")
for c in (7500, 22000, 40000):
    print(f"  ctx {c / 1e3:4.1f}K: el1-sim {el1(c):5.0f} tok/s vs Kaggle-fit {kag(c):5.0f}  (ratio {el1(c) / kag(c):.2f})")

def per_output(cap, ans, R_PF, tps_fn, hit):
    dec_tok = dec_ctx_w = pf_off = pf_on = 0.0
    for P, s, f, a in TR:
        forced = f or s > cap
        g1 = min(s, cap)
        dec_tok += g1; dec_ctx_w += g1 * (P + g1 / 2)
        pf_off += P; pf_on += P
        if forced:
            g2 = min(max(a, 300), ans)
            dec_tok += g2; dec_ctx_w += g2 * (P + g1 + g2 / 2)
            pf_off += P + g1 + 30; pf_on += (1 - hit) * (P + g1) + 30
    ctx = dec_ctx_w / dec_tok
    t_dec = dec_tok / tps_fn(ctx)
    off, on = t_dec + pf_off / R_PF, t_dec + pf_on / R_PF
    return ctx, (pf_off - pf_on) / R_PF / off, off / on - 1

for R_PF in (1335, 1600):
    for name, fn in (("Kaggle-fit step", kag), ("el1-sim step", el1)):
        cb, sb, gb = per_output(12288, 2048, R_PF, fn, 0.96)
        cr, sr, gr = per_output(61440, 6144, R_PF, fn, 0.98)
        print(f"R_PF {R_PF} {name:16s}: bench ctx {cb / 1e3:4.1f}K saved-share {sb:5.1%} gain {gb:+6.1%} | real ctx {cr / 1e3:4.1f}K "
              f"saved-share {sr:5.1%} gain {gr:+6.1%} | real/bench {gr / gb:.2f}")
