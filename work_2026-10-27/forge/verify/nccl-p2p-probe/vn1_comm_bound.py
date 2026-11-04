"""Skeptic check for lever nccl-p2p-probe (engine-layout). Light CPU only.
Inputs (cited):
 - Kaggle decode operating point: EXP-F v2 bench (exp_f_kaggle/out2/expf/expf_bench.jsonl): C24, 32K pad, 391.3 tok/s, accept 0.795.
 - Step fit 70.8 ms + 11.91 ms/GB KV (forge/engine-layout/el1_output.txt); model facts QUANT_PLAN 3.1
   (hidden 5120, 64 layers -> 128 AR/forward, vocab 248,320, FP8 weights 7.1 GiB/GPU incl. BF16 embed+LM head,
   GDN state 38.5 MB/seq/GPU).
 - Prefill: v7 PROBE_STAGE2 (v4b_v7_commit/arc-agi2-hybrid-v4b.log): 64,740-token prompt+trace, 444 answer tok, 64 s
   total, single request -> pure prefill rate; mixed-window prefill 1,335-1,558 tok/s (HANDOFF / EXP-F v1).
 - Re-prefill share of v7 engine time 17.6-18.3% (forge/outside-in/reprefill_share_output.txt); prefix cache
   (v7.2, EXP-P) removes most of it.
 - Points: 0.020 / 0.028 / 0.038 per +1% Qwen tokens (forge/engine-layout/el7_output.txt).
Comm model: NCCL ring, n=4: AR = 2(n-1)a + 2(n-1)/n*S/B ; AG = (n-1)a + (n-1)/n*S/B  [A = assumption]."""
import json, itertools
B0 = "C:/Users/eeshs/Downloads/arc-prize-2026/"
rows = [json.loads(l) for l in open(B0 + "work_2026-10-27/exp_f_kaggle/out2/expf/expf_bench.jsonl")]
tok = sum(r["gen_tok_per_s"] for r in rows) / len(rows); acc = sum(r["spec_acceptance"] for r in rows) / len(rows)
step_ms = 24 * (1 + 2 * acc) / tok * 1000
print(f"Kaggle decode C24 32K pad: {tok:.1f} tok/s, accept {acc:.3f} -> step {step_ms:.1f} ms (el1 model at 39K: 162.1)")

n = 4
def ar(S, a, B): return 2 * (n - 1) * a + 2 * (n - 1) / n * S / B          # seconds
def ag(S, a, B): return (n - 1) * a + (n - 1) / n * S / B
H, V = 5120, 248320
dec_AR, dft_AR = 72 * H * 2, 24 * H * 2
def decode_comm_ms(a, B):
    return 1000 * (128 * ar(dec_AR, a, B) + 4 * ar(dft_AR, a, B) + ag(72 * V * 2, a, B) + 2 * ag(24 * V * 2, a, B))
def prefill_comm_s(a, B): return 128 * ar(2048 * H * 2, a, B)

# physical floor of the non-comm part of the 70.8 ms intercept (bytes per GPU per MTP2 step)
w_fp8 = 24.35e9 / 4; lm = 1.27e9 * 2 / 4; gdn = 2 * 24 * 38.5e6; mtp = 2 * 0.85e9 / 4
byt = w_fp8 + 3 * lm + gdn + mtp
for eff in (1.0, 0.85, 0.75):
    floor = byt / (300e9 * eff) * 1000
    print(f"non-comm intercept floor at {eff:.0%} of 300 GB/s: {floor:5.1f} ms -> comm <= {70.8 - floor:5.1f} ms/step "
          f"({(70.8 - floor) / step_ms:.0%} of step)")

print("\nDecode comm per step and 2048-tok prefill-chunk AR time by transport scenario [A]:")
chunk_s = 2048 / 1400
scen = {"SHM slow  (a 10us, 6 GB/s)": (10e-6, 6e9), "SHM mid   (a 8us, 10 GB/s)": (8e-6, 10e9),
        "SHM fast  (a 6us, 14 GB/s)": (6e-6, 14e9), "P2P Intel-RC (a 5us, 12 GB/s)": (5e-6, 12e9),
        "P2P good  (a 4us, 20 GB/s)": (4e-6, 20e9)}
res = {}
for k, (a, B) in scen.items():
    d, p = decode_comm_ms(a, B), prefill_comm_s(a, B)
    res[k] = (d, p)
    print(f"  {k:30s} decode {d:5.1f} ms/step ({d / step_ms:5.1%})  prefill AR {p:4.2f} s/chunk ({p / chunk_s:5.1%} of {chunk_s:.2f} s)")

def gain(dec_save_ms, pf_save_frac, pf_share):
    dec_share = 1 - pf_share
    t_new = dec_share * (1 - dec_save_ms / step_ms) + pf_share * (1 - pf_save_frac)
    return 1 / t_new - 1
print("\nToken gain and points (0.020/0.028/0.038 per 1%) per outcome; prefill share v7 0.18 / v7.2 0.05:")
outcomes = []
# SHM world: env tweaks (channels/proto/memcpy) cut 0..20% of comm [A]; P2P world: from SHM-mid to P2P
for base in ("SHM mid   (a 8us, 10 GB/s)", "SHM slow  (a 6us, 14 GB/s)".replace("slow ", "fast ")):
    d0, p0 = res[base]
    for cut in (0.0, 0.10, 0.20):
        for ps in (0.18, 0.05):
            g = gain(d0 * cut, (p0 / chunk_s) * cut, ps)
            outcomes.append(("SHM-tune", base, cut, ps, g))
for tgt in ("P2P Intel-RC (a 5us, 12 GB/s)", "P2P good  (a 4us, 20 GB/s)"):
    for base in ("SHM slow  (a 10us, 6 GB/s)", "SHM mid   (a 8us, 10 GB/s)", "SHM fast  (a 6us, 14 GB/s)"):
        d0, p0 = res[base]; d1, p1 = res[tgt]
        for ps in (0.18, 0.05):
            g = gain(max(0, d0 - d1), max(0, (p0 - p1) / chunk_s), ps)
            outcomes.append(("P2P:" + tgt[:12], base, None, ps, g))
for o in outcomes:
    kind, base, cut, ps, g = o
    print(f"  {kind:18s} from {base[:9]} cut {'' if cut is None else f'{cut:.0%}':4s} pf-share {ps:.2f}: "
          f"{g:+6.1%} tokens -> {g*100*0.020:.2f} / {g*100*0.028:.2f} / {g*100*0.038:.2f} pts")
need = 0.2 / 0.028
print(f"\n>0.2 pts needs >= +{need:.1f}% tokens at the central conversion (+{0.2/0.038:.1f}% at the high one).")
# probability-weighted expectation [A]: P(P2P usable in the GCP passthrough VM) ~0.15; within it 50/50 Intel-RC vs good
pP2P = 0.15
shm = [o[4] for o in outcomes if o[0] == "SHM-tune" and o[3] == 0.18]
p2p = [o[4] for o in outcomes if o[0].startswith("P2P") and o[3] == 0.18]
ev = (1 - pP2P) * sum(shm) / len(shm) + pP2P * sum(p2p) / len(p2p)
pr = pP2P * sum(g >= need / 100 for g in p2p) / len(p2p) + (1 - pP2P) * sum(g >= need / 100 for g in shm) / len(shm)
print(f"EV (v7 prefill share, P(P2P usable)={pP2P}): {ev:+.1%} tokens -> {ev*100*0.028:.3f} pts; P(gain >= 0.2 pts) ~ {pr:.0%}")

# Refinement: drop SHM baselines whose decode comm exceeds the intercept room (comm <= 70.8 - floor at 75-85% eff)
room = 70.8 - byt / (300e9 * 0.80) * 1000
print(f"\nIntercept room for comm at 80% bandwidth efficiency: {room:.1f} ms/step -> plausible SHM baselines:",
      [k for k, (d, p) in res.items() if k.startswith("SHM") and d <= room])
plaus = [k for k, (d, p) in res.items() if k.startswith("SHM") and d <= room]
for pP2P in (0.15, 0.30):
    for ps in (0.18, 0.05):
        shm = [gain(res[b][0] * c, res[b][1] / chunk_s * c, ps) for b in plaus for c in (0.0, 0.10, 0.20)]
        p2p = [gain(max(0, res[b][0] - res[t][0]), max(0, (res[b][1] - res[t][1]) / chunk_s), ps)
               for b in plaus for t in ("P2P Intel-RC (a 5us, 12 GB/s)", "P2P good  (a 4us, 20 GB/s)")]
        ev = (1 - pP2P) * sum(shm) / len(shm) + pP2P * sum(p2p) / len(p2p)
        pr = pP2P * sum(g >= need / 100 for g in p2p) / len(p2p) + (1 - pP2P) * sum(g >= need / 100 for g in shm) / len(shm)
        print(f"  P(P2P usable) {pP2P:.2f}, prefill share {ps:.2f}: EV {ev:+.1%} tokens = {ev*100*0.028:.3f} pts "
              f"(range {ev*100*0.020:.3f}..{ev*100*0.038:.3f}); max outcome {max(shm + p2p):+.1%}; P(>=0.2 pts) {pr:.0%}")
