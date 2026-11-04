"""Adversarial check of the Flash-Next (W4A16) port lever. Read-only; numbers only.
1) G2 per-token stats from our own data.
2) Bandwidth-bound per-step model, 4xL4, Qwen3.8-27B-FP8 vs Flash-Next W4A16, calibrated on our measured 341 tok/s.
3) Monte Carlo of expected gain using budget_math bm6 elasticity (FAST multiplier) and the plan's x0.6 shrink.
"""
import json, math, random, statistics as st
G2='C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/qwen38/g2_results/g2.jsonl'
recs=[json.loads(l) for l in open(G2,encoding='utf-8')]
n=len(recs); sol=sum(r['correct'] for r in recs)
tok=sum(r['stage1_tokens']+r['stage2_tokens'] for r in recs)
pt=[r['prompt_tokens'] for r in recs]; s1=[r['stage1_tokens'] for r in recs]
life_ctx=st.mean(p+s/2 for p,s in zip(pt,s1))  # mean context seen by decode over a sequence's life
print(f"G2: {sol}/{n} solved, {tok/1e6:.2f}M generated tokens, {sol/(tok/1e6):.2f} solves/1M")
print(f"G2: mean prompt {st.mean(pt):.0f}, mean stage1 {st.mean(s1):.0f}, mean decode-life context {life_ctx:.0f}")

# ---- 2) bandwidth model per decode step on 4xL4 (aggregate 4 x 300 GB/s)
BW=4*300e9
def q27(B, L=life_ctx, acc=1.6, k=2):
    w=27.0e9                                  # FP8 dense weights read once/step
    kv=B*L*(16*4*256*2*1)                     # 16 attn layers x 4 KV heads x 256 x K,V x fp8
    gdn=B*2*(48*48*128*128*4)                 # 48 GDN layers fp32 state, read+write
    toks=B*(1+acc)
    return toks, w+kv+gdn
def fn(B, L=life_ctx, acc=2.0, k=3):
    T=B*(k+1)
    frac=1-(1-10/512)**T                      # distinct routed experts touched per layer
    experts=120.8e9*0.53*frac                 # 48 x 512 x 3 x 2560 x 640 params at ~4.25 bit
    other=3.3e9                               # non-expert W4 + BF16 lm_head
    kv=B*12*(2048*2*256*2*1 + L*128)          # QSA reads a 2048-token budget + indexer key scan
    gdn=B*2*(36*48*128*128*4)
    draft=3*2.0e9                             # MTP drafter (4B params, INT4), 3 draft steps, assumed ~2 GB/step
    toks=B*(1+acc)
    return toks, experts+other+kv+gdn+draft
t27,b27=q27(24); eff=341/(t27/(b27/BW))      # calibrate: measured 341 tok/s at C=24
print(f"27B @C24: {b27/1e9:.1f} GB/step, {t27:.0f} tok/step, ideal {t27/(b27/BW):.0f} tok/s, measured 341 -> efficiency {eff:.2f}")
for B in (8,12,16,24):
    t,b=fn(B); t2,b2=q27(B)
    r=(t/b)/(t2/b2)
    print(f"C={B:2d}: FN {b/1e9:5.1f} GB/step {t:4.0f} tok/step | 27B {b2/1e9:5.1f} GB/step {t2:4.0f} tok/step | FN/27B tok-per-byte ratio {r:.2f}; FN tok/s at 27B efficiency {eff*t/(b/BW):.0f}")
# KV capacity: GPU memory left after FN weights at TP4
usable=4*22.49*0.94; w_fn=(69.85+3.79)/1.0737   # GiB
left=usable-w_fn
per_seq_kv=lambda L: L*12*2*256*2/2**30
per_seq_gdn=36*48*128*128*4*2/2**30          # state + one spec buffer
for C in (8,12,16,24):
    need=C*(per_seq_kv(61440+8000)+per_seq_gdn)
    print(f"FN memory: usable {usable:.1f} GiB, weights {w_fn:.1f}, left {left:.1f} (minus ~1.5 graphs/activations) | C={C} at 69K ctx needs {need:.1f} GiB")

# ---- 3) Monte Carlo of expected gain
# bm6 FAST elasticity (alpha cal 0.728): x1.25 +1.54, x1.5 +2.69, x2 +4.88, x3 +7.63 raw; plan shrinks own-model deltas x0.6
pts=[(1.0,0.0),(1.25,1.54),(1.5,2.69),(2.0,4.88),(3.0,7.63)]
def gain_raw(e):
    if e<=1.0: return 6.2*(e-1.0)             # symmetric slope below 1 (only matters if shipped by mistake)
    for (x0,y0),(x1,y1) in zip(pts,pts[1:]):
        if e<=x1: return y0+(y1-y0)*(e-x0)/(x1-x0)
    return 7.63
random.seed(7)
N=200000; out=[]; shipped=0
for _ in range(N):
    works=random.random()<0.35                # port + Kaggle commit pass by the 10-29 freeze
    if not works: out.append(0.0); continue
    r=math.exp(random.gauss(math.log(1.10),0.30))   # tok/s ratio on 4xL4 at our caps (model above ~0.9-1.1; codjjj ran C=8)
    a=math.exp(random.gauss(math.log(0.90),0.25))   # solves-per-token ratio (Hieu Vy 8.61 vs 26.81 LB; no ARC data)
    e=r*a
    # gate on a rental A/B over the 98 G2 outputs: measured e has noise sd ~0.25 (26 solves, Poisson ~20%)
    e_meas=e*math.exp(random.gauss(0,0.22))
    if e_meas<1.3: out.append(0.0); continue
    shipped+=1
    g=0.6*gain_raw(e)
    g-=0.6*0.15                               # extra hidden-run failure risk (new stack, 181 GB load); ~5% x ~12 pts... folded
    out.append(g)
print(f"MC: P(ship)={shipped/N:.3f}  E[gain]={st.mean(out):+.2f}  P(gain>=1)={sum(x>=1 for x in out)/N:.3f}  P(gain<0 | shipped)={sum(x<0 for x in out)/max(1,shipped):.2f}")
# sensitivity: optimistic priors
for pw,mr,ma in ((0.5,1.3,1.0),(0.6,1.6,1.0),(0.35,2.0,1.0)):
    o=[]
    for _ in range(N):
        if random.random()>=pw: o.append(0.0); continue
        e=math.exp(random.gauss(math.log(mr),0.3))*math.exp(random.gauss(math.log(ma),0.25))
        if e*math.exp(random.gauss(0,0.22))<1.3: o.append(0.0); continue
        o.append(0.6*gain_raw(e)-0.09)
    print(f"  sens P(works)={pw} median r={mr} median a={ma}: E[gain]={st.mean(o):+.2f}")
