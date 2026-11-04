# Skeptic re-run of leaderboard/scripts/private_mc.py (C6). Same crowd model, plus knobs the original lacks:
#   sd_us (our per-pick sd), rho_us (correlation between our 2 picks: shared private-task-sampling component),
#   pick2 = 'hyb' (2 hybrid draws) or 'nv' (hybrid + 1 NVARC draw ~ N(28.98,1.65)),
#   lattice (round every private score to the 100/240 = 0.4167 grid seen on the public LB; ties broken AGAINST us,
#   i.e. Kaggle's earlier-submission-wins rule with our pick submitted later than the tied herd),
#   N_final, herd mu/sd, herd selection bias (picks chosen by public score carry +sel on private).
import sys, csv, math
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
rows = []
with open(sys.argv[1], encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        if 'eeshsaxena' in r['TeamMemberUserNames'].split(','):
            continue
        rows.append((float(r['Score']), int(r['SubmissionCount'])))
s = np.array([x[0] for x in rows])
LAT = 100 / 240


def sim(mu_h=28.98, sd_h=1.65, d_mean=1.5, d_sd=2.0, hidden_hybrid_frac=0.0, extra_climbers=0, N_final=3500,
        mu_us=31.5, sd_us=1.8, rho_us=0.0, pick2='hyb', lattice=False, sel=0.0, R=1500, seed=0):
    rng = np.random.default_rng(seed)
    gold_k = int(10 + 0.002 * N_final); silver_k = int(0.05 * N_final); bronze_k = int(0.10 * N_final)
    lines = {'silver': [], 'bronze': [], 'top100': []}
    med = {'silver': 0, 'bronze': 0, 'top100': 0}
    real = s >= 33.1; herd = (s >= 28) & (s < 33.1); low = s < 28
    n_new = max(0, N_final - 1 - len(s))
    ys = []
    for _ in range(R):
        p = np.empty_like(s)
        p[real] = s[real] - rng.normal(d_mean, d_sd, real.sum())
        h_idx = np.where(herd)[0]
        p[h_idx] = rng.normal(mu_h + sel, sd_h, (len(h_idx), 2)).max(1)
        if hidden_hybrid_frac > 0:
            cand = np.where((s >= 31.5) & (s < 33.1))[0]
            pick = cand[rng.random(len(cand)) < hidden_hybrid_frac]
            p[pick] = rng.normal((s[pick] - 0.8)[:, None], 1.8, (len(pick), 2)).max(1)
        if extra_climbers > 0:
            pick = rng.choice(h_idx, extra_climbers, replace=False)
            pub = 33.1 + np.abs(rng.normal(0, 4.0, extra_climbers))
            p[pick] = pub - rng.normal(d_mean, d_sd, extra_climbers)
        p[low] = s[low] + rng.normal(0, 1.0, low.sum())
        if n_new > 0:
            u = rng.random(n_new)
            newp = np.where(u < 0.45, rng.uniform(0, 10, n_new),
                            np.where(u < 0.55, rng.uniform(10, 28, n_new), rng.normal(mu_h, sd_h, n_new)))
            allp = np.concatenate([p, newp])
        else:
            allp = p
        # our two picks
        c = rng.normal(0, 1)
        e = rng.normal(0, 1, 2)
        a = math.sqrt(max(rho_us, 0)); b = math.sqrt(1 - max(rho_us, 0))
        y1 = mu_us + sd_us * (a * c + b * e[0])
        if pick2 == 'hyb':
            y2 = mu_us + sd_us * (a * c + b * e[1])
        else:
            y2 = rng.normal(28.98, 1.65)
        y = max(y1, y2)
        if lattice:
            allp = np.round(allp / LAT) * LAT
            y = round(y / LAT) * LAT
            rk = 1 + (allp >= y - 1e-9).sum()     # ties lost
        else:
            rk = 1 + (allp > y).sum()
        ys.append(y)
        srt = np.sort(allp)[::-1]
        lines['silver'].append(srt[silver_k - 1]); lines['bronze'].append(srt[bronze_k - 1]); lines['top100'].append(srt[99])
        med['silver'] += rk <= silver_k; med['bronze'] += rk <= bronze_k; med['top100'] += rk <= 100
    out = {k: np.median(v) for k, v in lines.items()}
    pr = {k: v / R for k, v in med.items()}
    return out, pr, float(np.mean(ys))


def show(tag, **kw):
    out, pr, ey = sim(**kw)
    print(f"{tag:70s} E[ours] {ey:5.2f} | lines B {out['bronze']:.2f} S {out['silver']:.2f} T100 {out['top100']:.2f}"
          f" | P(bronze+) {pr['bronze']:.2f} P(silver+) {pr['silver']:.2f} P(top100) {pr['top100']:.2f}")


if __name__ == '__main__':
    PESS = dict(mu_h=29.5, hidden_hybrid_frac=0.15, extra_climbers=60, d_mean=0.5)
    print('### A. "How to check": original 7 scenarios, sd_us 3.0, mu in {31.5, 33.8, 36}')
    scen = [("base", dict()), ("herd mu 29.5", dict(mu_h=29.5)), ("regress 0.5", dict(d_mean=0.5)),
            ("regress 2.5", dict(d_mean=2.5)), ("15% hidden hybrids", dict(hidden_hybrid_frac=0.15)),
            ("+60 climbers", dict(extra_climbers=60)), ("pessimistic", PESS)]
    for name, kw in scen:
        for mu in (31.5, 33.8, 36.0):
            show(f"{name} | mu {mu} sd 3.0", mu_us=mu, sd_us=3.0, **kw)
    print('### B. sd_us and correlation between our 2 picks (base / pessimistic), mu 31.5 and 33.5')
    for sc, kw in (("base", dict()), ("pess", PESS)):
        for mu in (31.5, 33.5):
            for sd, rho in ((1.8, 0), (2.4, 0), (3.0, 0), (3.0, 0.5), (2.4, 0.5)):
                show(f"{sc} mu {mu} sd {sd} rho {rho}", mu_us=mu, sd_us=sd, rho_us=rho, **kw)
    print('### C. pick policy: 2 hybrids vs hybrid + NVARC draw (base / pessimistic)')
    for sc, kw in (("base", dict()), ("pess", PESS)):
        for mu in (30.5, 31.5, 33.5):
            for sd in (1.8, 3.0):
                for pk in ('hyb', 'nv'):
                    show(f"{sc} mu {mu} sd {sd} picks={pk}", mu_us=mu, sd_us=sd, pick2=pk, **kw)
    print('### D. crowd-model knobs at mu 31.5 sd 1.8 and sd 3.0')
    for sd in (1.8, 3.0):
        for tag, kw in (("base", dict()), ("N_final 3350", dict(N_final=3350)), ("N_final 3250", dict(N_final=3250)),
                        ("herd 29.15/1.34 (current single-sub teams)", dict(mu_h=29.15, sd_h=1.34)),
                        ("herd 30.0/1.65", dict(mu_h=30.0)), ("herd 30.4/2.2 (lux reruns)", dict(mu_h=30.4, sd_h=2.2)),
                        ("herd public-selection bias +0.5", dict(sel=0.5)),
                        ("lattice 0.4167, ties lost", dict(lattice=True)),
                        ("lattice + N3350 + sel 0.5", dict(lattice=True, N_final=3350, sel=0.5))):
            show(f"mu 31.5 sd {sd} | {tag}", mu_us=31.5, sd_us=sd, **kw)
