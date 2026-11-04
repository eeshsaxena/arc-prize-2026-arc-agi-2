# Re-implementation of leaderboard/scripts/private_mc.py with exposed knobs:
#   sd_us (our per-draw sd), N_final, herd sd, partner pick (second hybrid vs NVARC N(28.98,1.65)).
import sys, csv, math
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
rows=[]
with open(sys.argv[1], encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        if 'eeshsaxena' in r['TeamMemberUserNames'].split(','): continue
        rows.append(float(r['Score']))
s=np.array(rows)
def sim(mu_h=28.98, sd_h=1.65, d_mean=1.5, d_sd=2.0, hidden_hybrid_frac=0.0, extra_climbers=0, N_final=3500,
        mu_us=31.5, sd_us=1.8, partner='hybrid', R=1500, seed=0):
    rng=np.random.default_rng(seed)
    gold_k=int(10+0.002*N_final); silver_k=int(0.05*N_final); bronze_k=int(0.10*N_final)
    real=s>=33.1; herd=(s>=28)&(s<33.1); low=s<28
    n_new=max(0,N_final-1-len(s))
    L={'silver':[], 'bronze':[], 'top100':[]}; med={'silver':0,'bronze':0,'top100':0}; ys=[]
    h_idx=np.where(herd)[0]
    for _ in range(R):
        p=np.empty_like(s)
        p[real]=s[real]-rng.normal(d_mean,d_sd,real.sum())
        p[h_idx]=rng.normal(mu_h,sd_h,(len(h_idx),2)).max(1)
        if hidden_hybrid_frac>0:
            cand=np.where((s>=31.5)&(s<33.1))[0]
            pick=cand[rng.random(len(cand))<hidden_hybrid_frac]
            p[pick]=rng.normal((s[pick]-0.8)[:,None],1.8,(len(pick),2)).max(1)
        if extra_climbers>0:
            pick=rng.choice(h_idx,extra_climbers,replace=False)
            pub=33.1+np.abs(rng.normal(0,4.0,extra_climbers))
            p[pick]=pub-rng.normal(d_mean,d_sd,extra_climbers)
        p[low]=s[low]+rng.normal(0,1.0,low.sum())
        if n_new>0:
            u=rng.random(n_new)
            newp=np.where(u<0.45,rng.uniform(0,10,n_new),np.where(u<0.55,rng.uniform(10,28,n_new),rng.normal(mu_h,sd_h,n_new)))
            allp=np.concatenate([p,newp])
        else: allp=p
        srt=np.sort(allp)[::-1]
        L['silver'].append(srt[silver_k-1]); L['bronze'].append(srt[bronze_k-1]); L['top100'].append(srt[99])
        a=rng.normal(mu_us,sd_us)
        b=rng.normal(mu_us,sd_us) if partner=='hybrid' else rng.normal(28.98,1.65)
        y=max(a,b); ys.append(y)
        rk=1+(allp>y).sum()
        med['silver']+=rk<=silver_k; med['bronze']+=rk<=bronze_k; med['top100']+=rk<=100
    return {k:float(np.median(v)) for k,v in L.items()}, {k:v/R for k,v in med.items()}, float(np.mean(ys))
SC=[("base",dict()),("herd29.5",dict(mu_h=29.5)),("regress0.5",dict(d_mean=0.5)),("regress2.5",dict(d_mean=2.5)),
    ("hidden15",dict(hidden_hybrid_frac=0.15)),("climb60",dict(extra_climbers=60)),
    ("pess",dict(mu_h=29.5,hidden_hybrid_frac=0.15,extra_climbers=60,d_mean=0.5))]
mode=sys.argv[2] if len(sys.argv)>2 else 'grid'
if mode=='repro':
    # same knobs as private_mc.py (sd 1.8, N 3500) but per-scenario fresh seed -> checks MC stability
    for name,kw in SC:
        for mu in (31.5,33.5):
            ln,pr,ey=sim(mu_us=mu,**kw)
            print(f"{name:10s} mu {mu}: lines bronze {ln['bronze']:.2f} silver {ln['silver']:.2f} top100 {ln['top100']:.2f} | P(br) {pr['bronze']:.2f} P(si) {pr['silver']:.2f}")
elif mode=='grid':
    for N in (3500,3300):
        for sd in (1.8,2.2,3.0):
            for partner in ('hybrid','nvarc'):
                for mu in (31.5,33.5,33.8,36.0):
                    res=[sim(mu_us=mu,sd_us=sd,N_final=N,partner=partner,**kw) for name,kw in SC]
                    br=[r[1]['bronze'] for r in res]; si=[r[1]['silver'] for r in res]; ey=np.mean([r[2] for r in res])
                    lb=[r[0]['bronze'] for r in res]; ls=[r[0]['silver'] for r in res]; lt=[r[0]['top100'] for r in res]
                    print(f"N {N} sd {sd} partner {partner:6s} mu {mu}: E[max] {ey:.2f} | P(bronze) {min(br):.2f}-{max(br):.2f} (base {br[0]:.2f}) | P(silver) {min(si):.2f}-{max(si):.2f} (base {si[0]:.2f})" + (f" | lines br {min(lb):.2f}-{max(lb):.2f} si {min(ls):.2f}-{max(ls):.2f} t100 {min(lt):.2f}-{max(lt):.2f}" if (sd==1.8 and partner=='hybrid' and mu==31.5) else ""))
elif mode=='herdstress':
    for (mh,sh) in ((28.98,1.65),(29.5,1.9),(30.4,2.2)):
        for mu in (31.5,33.5):
            ln,pr,ey=sim(mu_h=mh,sd_h=sh,mu_us=mu,sd_us=2.2,N_final=3300)
            print(f"herd N({mh},{sh}) N 3300 sd_us 2.2 mu {mu}: lines br {ln['bronze']:.2f} si {ln['silver']:.2f} t100 {ln['top100']:.2f} | P(br) {pr['bronze']:.2f} P(si) {pr['silver']:.2f}")
