# Tie sensitivity: round all private draws to a score grid and break ties AGAINST us (we submit late).
import sys, numpy as np, importlib.util
spec=importlib.util.spec_from_file_location('m', sys.argv[0].replace('ties_check.py','mc_verify.py'))
sys.argv=[sys.argv[0], sys.argv[1], 'none']
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
s=m.s
def sim(grid, mu_us, sd_us, R=1500, N_final=3300, seed=0, mu_h=28.98, sd_h=1.65, d_mean=1.5, d_sd=2.0):
    rng=np.random.default_rng(seed)
    silver_k=int(0.05*N_final); bronze_k=int(0.10*N_final)
    real=s>=33.1; herd=(s>=28)&(s<33.1); low=s<28; h_idx=np.where(herd)[0]
    n_new=max(0,N_final-1-len(s)); br=si=br_t=si_t=0
    for _ in range(R):
        p=np.empty_like(s)
        p[real]=s[real]-rng.normal(d_mean,d_sd,real.sum())
        p[h_idx]=rng.normal(mu_h,sd_h,(len(h_idx),2)).max(1)
        p[low]=s[low]+rng.normal(0,1.0,low.sum())
        u=rng.random(n_new)
        newp=np.where(u<0.45,rng.uniform(0,10,n_new),np.where(u<0.55,rng.uniform(10,28,n_new),rng.normal(mu_h,sd_h,n_new)))
        allp=np.concatenate([p,newp]); y=rng.normal(mu_us,sd_us,2).max()
        rk=1+(allp>y).sum(); br+=rk<=bronze_k; si+=rk<=silver_k
        if grid:
            # snap herd/newcomer NVARC-like draws AND ours to a grid; real teams too
            ag=np.round(allp/grid)*grid; yg=np.round(y/grid)*grid
            rk2=1+(ag>=yg-1e-9).sum()   # ties lost (we are later submitters)
            br_t+=rk2<=bronze_k; si_t+=rk2<=silver_k
    return br/R, si/R, br_t/R, si_t/R
for grid in (100/240, 100/720):
    for sd in (1.8,2.2,3.0):
        for mu in (31.5,33.5):
            a,b,c,d=sim(grid,mu,sd)
            print(f"grid {grid:.3f} sd {sd} mu {mu}: continuous P(br) {a:.2f} P(si) {b:.2f} | gridded+ties-lost P(br) {c:.2f} P(si) {d:.2f}")
