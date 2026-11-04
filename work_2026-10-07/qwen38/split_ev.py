# Back-of-envelope EV model for NVARC + Qwen3.8-27B hybrid splits on 4xL4 / 720 min.
# All parameters are assumptions; see notes. Points are expected hidden-set score (%).
import itertools
WALL=720; FINAL_RESERVE=12      # final aggregation + kill margin
QSTART=12                        # vLLM install(bg)+load+cudagraph, delong: 5-12 min
NV_FULL_MIN=645-5                # measured full NVARC wall on 4 GPUs minus setup
def run(name, nv_cost, nv_delta, qwen_gpus_parallel=False, R=255, Q=330, tok=44_000,
        p_hi=0.28, p_lo=0.20, conf_frac=0.20, disp=0.04, nv_base=30.0):
    pts=100.0/Q
    if not qwen_gpus_parallel:
        nv_end = 5 + NV_FULL_MIN*nv_cost
        q_min = WALL-FINAL_RESERVE - nv_end - QSTART
        tokens = max(0,q_min)*60*R
    else:
        # NVARC on 2 GPUs, Qwen TP=2 on 2 GPUs for whole run; R is TP=2 rate
        nv_end = 5 + NV_FULL_MIN*nv_cost*2
        q_min = WALL-FINAL_RESERVE-5-QSTART
        tokens = q_min*60*R
    nq = tokens/tok
    pool = Q*(1-conf_frac)
    nq = min(nq, pool)
    # solve prob declines linearly from p_hi to p_lo across the routed pool (EV-ordered)
    frac = nq/pool
    p_avg = p_hi - (p_hi-p_lo)*frac/2
    gain_q = nq*(p_avg - disp*0.9)
    nv = nv_base + nv_delta
    if qwen_gpus_parallel and nv_end > WALL-FINAL_RESERVE:
        nv -= 3.0  # NVARC could not finish all tasks
    return dict(split=name, R=R, Q=Q, nv_end=round(nv_end), qwen_min=round(q_min), Mtok=round(tokens/1e6,1),
                queries=round(nq), p_avg=round(p_avg,3), nvarc=round(nv,1), qwen_gain=round(gain_q*pts,1),
                total=round(nv+gain_q*pts,1))
rows=[]
for Q in (330,259):
    for R in (255,400):
        rows.append(run("A seq lite-A(64seq+ES,16v)",0.62,-1.0,R=R,Q=Q))
        rows.append(run("B seq lite-B(64seq+ES,8v)",0.42,-2.5,R=R,Q=Q))
    for R2 in (110,170):
        rows.append(run("C parallel 2+2 lite-B",0.42,-2.5,qwen_gpus_parallel=True,R=R2,Q=Q))
for r in rows: print(r)
# pessimistic / optimistic Qwen solve-rate for split A and B at R=255,Q=330
for p in ((0.20,0.14),(0.34,0.26)):
    print('p',p, run("A",0.62,-1.0,p_hi=p[0],p_lo=p[1]), run("B",0.42,-2.5,p_hi=p[0],p_lo=p[1]))
