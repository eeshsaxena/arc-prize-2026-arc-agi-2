# Monte Carlo of the PRIVATE leaderboard implied by the public LB (rough model, see notes in output)
import sys, csv
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
rows=[]
with open(sys.argv[1], encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        if 'eeshsaxena' in r['TeamMemberUserNames'].split(','): continue
        rows.append((float(r['Score']), int(r['SubmissionCount'])))
s = np.array([x[0] for x in rows]); n = np.array([x[1] for x in rows])
rng = np.random.default_rng(0)
SD_H = 1.65
def sim(mu_h=28.98, d_mean=1.5, d_sd=2.0, hidden_hybrid_frac=0.0, extra_climbers=0, N_final=3500, mu_us=31.5, sd_us=1.8, R=4000):
    gold_k = int(10 + 0.002*N_final); silver_k = int(0.05*N_final); bronze_k = int(0.10*N_final)
    lines = {'gold':[], 'silver':[], 'bronze':[], 'top100':[], 'top250':[]}
    med = {'gold':0,'silver':0,'bronze':0,'top100':0,'top250':0}
    ranks=[]
    real = s >= 33.1
    herd = (s >= 28) & (s < 33.1)
    low = s < 28
    n_new = max(0, N_final - 1 - len(s))
    for _ in range(R):
        p = np.empty_like(s)
        p[real] = s[real] - rng.normal(d_mean, d_sd, real.sum())
        h_idx = np.where(herd)[0]
        draws = rng.normal(mu_h, SD_H, (len(h_idx), 2)).max(1)
        p[h_idx] = draws
        if hidden_hybrid_frac > 0:
            cand = np.where((s >= 31.5) & (s < 33.1))[0]
            pick = cand[rng.random(len(cand)) < hidden_hybrid_frac]
            p[pick] = rng.normal((s[pick] - 0.8)[:, None], 1.8, (len(pick), 2)).max(1)
        if extra_climbers > 0:
            pick = rng.choice(h_idx, extra_climbers, replace=False)
            pub = 33.1 + np.abs(rng.normal(0, 4.0, extra_climbers))
            p[pick] = pub - rng.normal(d_mean, d_sd, extra_climbers)
        p[low] = s[low] + rng.normal(0, 1.0, low.sum())
        # newcomers: mostly low scorers (observed single-sub newcomers since 10-08: 30% in 28-31.5, 1% >31.5)
        if n_new > 0:
            u = rng.random(n_new)
            newp = np.where(u < 0.45, rng.uniform(0, 10, n_new), np.where(u < 0.55, rng.uniform(10, 28, n_new), rng.normal(mu_h, SD_H, n_new)))
            allp = np.concatenate([p, newp])
        else:
            allp = p
        srt = np.sort(allp)[::-1]
        lines['gold'].append(srt[gold_k-1]); lines['silver'].append(srt[silver_k-1]); lines['bronze'].append(srt[bronze_k-1])
        lines['top100'].append(srt[99]); lines['top250'].append(srt[249])
        y = rng.normal(mu_us, sd_us, 2).max()
        rk = 1 + (allp > y).sum()
        ranks.append(rk)
        med['gold'] += rk <= gold_k; med['silver'] += rk <= silver_k; med['bronze'] += rk <= bronze_k
        med['top100'] += rk <= 100; med['top250'] += rk <= 250
    out = {k: (np.percentile(v,10), np.median(v), np.percentile(v,90)) for k,v in lines.items()}
    pr = {k: v/R for k,v in med.items()}
    return out, pr, np.median(ranks), (gold_k, silver_k, bronze_k)
scen = [
 ("base: herd mu 28.98, real teams regress 1.5", dict()),
 ("herd mu 29.5", dict(mu_h=29.5)),
 ("real teams regress 0.5", dict(d_mean=0.5)),
 ("real teams regress 2.5", dict(d_mean=2.5)),
 ("15% of 31.5-33 teams are hidden hybrids", dict(hidden_hybrid_frac=0.15)),
 ("end-state: +60 climbers to >=33 by 11-02", dict(extra_climbers=60)),
 ("pessimistic: herd 29.5 + 15% hidden + 60 climbers + regress 0.5", dict(mu_h=29.5, hidden_hybrid_frac=0.15, extra_climbers=60, d_mean=0.5)),
]
for name, kw in scen:
    print("==", name)
    for mu_us in (30.5, 31.5, 32.5, 33.5, 35.0):
        out, pr, mr, ks = sim(mu_us=mu_us, R=1500, **kw)
        if mu_us == 30.5:
            print("   ranks (gold,silver,bronze) at N=3500:", ks)
            for k,v in out.items(): print(f"   private line {k:7s}: p10 {v[0]:.2f}  median {v[1]:.2f}  p90 {v[2]:.2f}")
        print(f"   our mu {mu_us}: median private rank {mr:.0f}; P(bronze+) {pr['bronze']:.2f}  P(silver+) {pr['silver']:.2f}  P(top250) {pr['top250']:.2f}  P(top100) {pr['top100']:.2f}")
