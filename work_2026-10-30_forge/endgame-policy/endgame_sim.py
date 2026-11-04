"""Endgame policy Monte Carlo (forge 2, endgame-policy miner, 2026-10-30). CPU-light: numpy, ~1-2 min total.

Questions: (1) S1 wait-for-v7.4 vs v7.3-first under 24 h+ turnaround, (2) S2 config, (3) final-pick rule under a
run-level degradation term shared by public and private, (4) S3, (5) X1-T-K quota (separate, see NOTES.md).

Time axis: hours after Sat 10-31 00:00 UTC. Deadline 72.0 (Mon 11-02 23:59 UTC). Picks need a LANDED, non-error
submission (forum 751292: a submission still scoring at the deadline does not count; no checkbox while pending).

Model (all [M], inputs cited in NOTES.md):
  config true effect over v7 (public pts) = h * (TB + r1 [+ rows8]), h ~ N(1, 0.25) model-optimism factor
    TB ~ N(0.43, 0.15), r1 ~ N(0.10, 0.10), rows8 | G-R pass ~ N(0.45, 0.25)
  private effect = public effect + kappa_c, kappa_c ~ N(0, 0.15) per config (task-set interaction)
  run r: public  x = delta_c + D_r + e_pub,  private q = delta_c + kappa_c + D_r * (1 + 0.1 z) + e_priv
    D_r = 0, or -U(0.5, FMAX) with prob P_DEG (shared: same run makes both)
    e_pub, e_priv ~ N(0, SD) independent (different task sets)
  error: persistent code failure of a config on the scorer (P_CODE) or an infra error (P_ERR); no score
  v7 anchors: 57592836 (34.72) and 57675966 (34.86); public mean M = 34.79; their private = e_priv only
  turnaround T = U(TLO, THI) + DRIFT * (submit time / 24)   (congestion rising toward the deadline)
"""
import argparse
import numpy as np

EV = np.array([0.0, 0.53, 0.98, 0.10, 0.55])          # offline EV over v7: v7, v73, v74, v73notb, v74notb (runbook 7)
NAMES = ["v7", "v73", "v74", "v73notb", "v74notb", "v74t", "v73t"]
EVX = np.concatenate([EV, [0.98 + 0.45, 0.53 + 0.45]])  # twins booked at +0.70 x (rho_adj - 1) / 0.25, ~+0.45
P_CODE = np.array([0.0, 0.03, 0.05, 0.02, 0.04])      # persistent scorer-only code failure per config
M = 34.79
V7X = np.array([34.72 - M, 34.86 - M])


def scen(**kw):
    d = dict(TLO=20.0, THI=30.0, DRIFT=1.5, P_DEG=0.15, FMAX=4.0, SD=0.35, P_ERR=0.07, PQ=0.2,
             P_GR=0.6, P_TBF=0.10, CC74=0.90, CC73=0.93, PICK=65.5, ASK_LAG=(0.5, 4.0), PREAPPROVE_UNHEALTHY=False)
    d.update(kw)
    return d


def simulate(N, S, policy, s2rule="same", seed=1):
    """policy: 'wait9' | 'wait6' | 'wait45' | 'fast' | 'reorder9'"""
    rng = np.random.default_rng(seed)
    U = lambda a, b: rng.uniform(a, b, N)
    dly = lambda: np.where(rng.random(N) < S["PQ"], U(1.0, 8.0), 0.0)
    cron = lambda: U(0.0, 0.5)
    T0 = 0.12
    GR = rng.random(N) < S["P_GR"]
    TBF = rng.random(N) < S["P_TBF"]
    cc74 = rng.random(N) < S["CC74"]
    cc73 = rng.random(N) < S["CC73"]
    W = lambda base: base + U(-0.2, 0.4) + dly()
    if policy.startswith("reorder"):           # rows8 + v74 first, v73 into the first free slot
        t74 = T0 + W(2.1)
        tR = T0 + W(1.8)
        t73 = np.minimum(t74, tR) + cron() + W(2.1)
    else:                                       # pre-registered order: v73 + v74, then rows8
        t73 = T0 + W(2.1)
        t74 = T0 + W(2.1)
        tR = np.minimum(t73, t74) + cron() + W(1.8)
    tau1 = np.maximum(t74, tR) + cron()         # row 1 (v7.4) resolved
    t73d = t73 + cron()
    row1 = GR & cc74 & ~TBF
    row2 = cc73 & ~TBF
    cut = {"wait9": 9.0, "wait6": 6.0, "wait45": 4.5, "wait12": 12.0, "wait99": 99.0, "reorder9": 9.0,
           "reorder6": 6.0, "reorder12": 12.0, "fast": 0.0}[policy]
    s1c = np.zeros(N, int)
    s1t = np.full(N, np.inf)
    if policy == "fast":
        a = row1 & (~row2 | (tau1 < t73d))
        s1c[a], s1t[a] = 2, tau1[a]
        b = row2 & ~a
        s1c[b], s1t[b] = 1, t73d[b]
    else:
        C = T0 + cut
        early = tau1 <= C
        a = early & row1
        s1c[a], s1t[a] = 2, tau1[a]
        b = early & ~row1 & row2
        s1c[b], s1t[b] = 1, np.maximum(tau1, t73d)[b]
        late = ~early
        c = late & row2
        s1c[c], s1t[c] = 1, np.maximum(C + cron(), t73d)[c]
        d = late & ~row2 & row1
        s1c[d], s1t[d] = 2, tau1[d]
    # TB_ONLY branch: noTB build pushed when both TB builds are read, G-C ~2.1 h, needs G-R for v74notb
    tb = TBF
    tn = np.maximum(t73d, t74 + 0.25) + W(2.1) + cron()
    e = tb & GR & cc74
    s1c[e], s1t[e] = 4, np.maximum(tn, tau1)[e]
    f = tb & ~(GR & cc74) & cc73
    s1c[f], s1t[f] = 3, np.maximum(tn, tau1)[f] + np.where(GR[f], W(2.1)[f], 0.0)
    s1t = np.where(s1c > 0, s1t + U(0.0, 0.33), np.inf)          # poller

    # true effects
    h = rng.normal(1.0, 0.25, N)
    tbv = rng.normal(0.43, 0.15, N)
    r1v = rng.normal(0.10, 0.10, N)
    r8v = rng.normal(0.45, 0.25, N)
    delta = np.stack([np.zeros(N), h * (tbv + r1v), h * (tbv + r1v + r8v), h * r1v, h * (r1v + r8v)], 1)
    # T 1.0 twins (X1-T-K): true token ratio rho ~ {0.8, 1.0, 1.25, 1.5} w.p. {.15, .5, .25, .1}; GO by the AB-48
    # power table (X1TK_PREREG.md); points = 2.8 x (rho x Q - 1), Q = MTP speed ratio U(0.89, 0.96)
    rho = rng.choice([0.8, 1.0, 1.25, 1.5], N, p=[0.15, 0.5, 0.25, 0.10])
    pgo = np.select([rho == 0.8, rho == 1.0, rho == 1.25], [0.03, 0.16, 0.45], 0.68)
    GO = (rng.random(N) < pgo) & bool(S.get("X1T", False))
    g = 2.8 * (rho * U(0.89, 0.96) - 1.0)
    delta = np.concatenate([delta, (delta[:, 2] + g)[:, None], (delta[:, 1] + g)[:, None]], 1)  # 5 = v74t, 6 = v73t
    kappa = np.concatenate([np.zeros((N, 1)), rng.normal(0, 0.15, (N, 6))], 1)
    codef = rng.random((N, 7)) < np.concatenate([P_CODE, [0.06, 0.04]])
    # twin timeline: x1t into the 2nd free slot after v73 + v74 (rows8 takes the 1st), ~5.8 h; twin G-C ~2.1 h
    tx = np.maximum(t73, t74) + cron() + W(5.8)
    tw = tx + cron() + W(2.1) + cron()
    twin_ok = GO & ~TBF & (rng.random(N) < 0.85 * 0.95)          # own G-C PASS x T SPEED PASS

    def submit(c, t):
        """-> land time, err, public x, private q (nan when no submission)"""
        ok = (c > 0) & (t < 72.0)
        T = U(S["TLO"], S["THI"]) + S["DRIFT"] * np.clip(t, 0, 72) / 24.0
        land = np.where(ok, t + T, np.inf)
        idx = np.clip(c, 0, 6)
        err = codef[np.arange(N), idx] | (rng.random(N) < S["P_ERR"])
        D = np.where(rng.random(N) < S["P_DEG"], -U(0.5, S["FMAX"]), 0.0)
        dl = delta[np.arange(N), idx]
        x = dl + D + rng.normal(0, S["SD"], N)
        q = dl + kappa[np.arange(N), idx] + D * (1 + 0.1 * rng.normal(0, 1, N)) + rng.normal(0, S["SD"], N)
        return land, err & ok, np.where(ok, x, np.nan), np.where(ok, q, np.nan), ok

    L1, E1, X1, Q1, O1 = submit(s1c, s1t)
    healthy1 = O1 & ~E1 & (X1 + M >= 31.0)
    # S2
    lag = U(0.0, 0.8) + np.where(~healthy1 & O1 & (not S["PREAPPROVE_UNHEALTHY"]), U(*S["ASK_LAG"]), 0.0)
    s2t = np.where(O1, np.maximum(np.floor(np.nan_to_num(s1t, posinf=0.0) / 24.0) * 24.0 + 24.0, L1) + lag, np.inf)
    s2c = s1c.copy()
    if s2rule in ("same", "switch_low"):
        bad = O1 & ~healthy1
        s2c = np.where(bad & (s1c == 2) & row2, 1, s2c)           # runbook 4.4 fallback v7.4 -> v7.3
        if s2rule == "switch_low":
            low = healthy1 & (s1c == 2) & (X1 < 0.0) & row2       # S1 v7.4 healthy but below v7's mean
            s2c = np.where(low, 1, s2c)
    elif s2rule == "diversify":
        s2c = np.where((s1c == 2) & row2, 1, s2c)
        s2c = np.where((s1c == 1) & row1, 2, s2c)
    # 'retry': S2 = S1's config even after an unhealthy S1 (s2c already equals s1c)
    if s2rule == 'upgrade':                                       # S1 = v7.3 by the cutoff, v7.4 passed later: S2 = v7.4
        s2c = np.where((s1c == 1) & row1 & (tau1 < s2t) & healthy1, 2, s2c)
    if policy == "fast":                                          # fast needs a rule change: S2 = v7.4 once it passed
        s2c = np.where((s1c == 1) & row1 & (tau1 < s2t) & healthy1, 2, s2c)
    # rule 2 (10-28): the T twin of S1's config takes S2 if X1TK GO + its own G-C + T SPEED passed by S2
    use_tw = twin_ok & healthy1 & (tw <= s2t) & ((s2c == 2) | (s2c == 1)) & (s2c == s1c)
    s2c = np.where(use_tw, np.where(s2c == 2, 5, 6), s2c)
    L2, E2, X2, Q2, O2 = submit(np.where(O1, s2c, 0), s2t)
    healthy2 = O2 & ~E2 & (X2 + M >= 31.0)
    # S3: the next UTC day, after S2 lands; best healthy config by EV, else S1's
    s3t = np.where(O2, np.maximum(np.floor(s2t / 24.0) * 24.0 + 24.0, L2) + U(0.0, 0.8), np.inf)
    s3c = np.where(healthy2 & (EVX[np.clip(s2c, 0, 6)] >= EVX[np.clip(s1c, 0, 6)] - 1e-9), s2c, s1c)
    L3, E3, X3, Q3, O3 = submit(np.where(O2, s3c, 0), s3t)

    subs = [(s1c, L1, E1, X1, Q1), (s2c, L2, E2, X2, Q2), (s3c, L3, E3, X3, Q3)]
    anchors_q = rng.normal(0, S["SD"], (N, 2))
    out = dict(s1t=s1t, s1c=s1c, s2t=s2t, L1=L1, L2=L2, L3=L3, O2=O2, O3=O3)
    for pick_t in (S["PICK"], 72.0):
        cand_x, cand_q, cand_ev = [], [], []
        for c, L, E, X, Q in subs:
            land = (L <= pick_t) & ~E
            cand_x.append(np.where(land, X, np.nan))
            cand_q.append(np.where(land, Q, np.nan))
            cand_ev.append(np.where(land, EVX[np.clip(c, 0, 6)], np.nan))
        cx, cq, cev = (np.stack(v, 1) for v in (cand_x, cand_q, cand_ev))
        ax = np.broadcast_to(V7X, (N, 2))
        for rule, val in pick_rules(cx, cq, cev, ax, anchors_q, S).items():
            out[f"{rule}@{pick_t:.1f}"] = val
    out["base"] = anchors_q.max(1)
    # K6: Eesh picks by K2 at his bedtime if S2 has landed; if S2 is still scoring then, he leaves the selection empty
    # so Kaggle's auto-pick (best 2 public) applies at the deadline [U: confirm the wording on the Submissions page]
    pend = O2 & (L2 > S["PICK"])
    out["K6_adapt"] = np.where(pend, out["K3_top2pub@72.0"], out[f"K2_F34.0@{S['PICK']:.1f}"])
    out["twin_used"] = (s2c >= 5)
    out["GO"] = GO
    return out


def posterior_mean(x, ev, S, PL=None):
    """E[delta + D | public x] for a new run: delta ~ N(ev, s2), D mixture, e_pub ~ N(0, SD). Planner params PL."""
    P = PL or S
    s2 = (0.25 * np.maximum(ev, 0.1)) ** 2 + 0.18 ** 2 + 0.15 ** 2 * (ev > 0.6)
    v = s2 + P["SD"] ** 2
    w = s2 / v
    fs = np.linspace(0.5, P["FMAX"], 15)
    lik0 = (1 - P["P_DEG"]) * np.exp(-(x - ev) ** 2 / (2 * v))
    m0 = ev + w * (x - ev)
    num, den = lik0 * m0, lik0.copy()
    for f in fs:
        lk = P["P_DEG"] / len(fs) * np.exp(-(x + f - ev) ** 2 / (2 * v))
        num += lk * (ev + w * (x + f - ev) - f)
        den += lk
    return num / np.maximum(den, 1e-300)


def pick_rules(cx, cq, cev, ax, aq, S):
    """Each rule returns the realized max private of its 2 picks (relative to v7's private mean)."""
    N = cx.shape[0]
    allx = np.concatenate([cx, ax], 1)                 # 3 new + 2 anchors
    allq = np.concatenate([cq, aq], 1)
    alle = np.concatenate([cev, np.zeros((N, 2))], 1)
    isnew = np.array([1, 1, 1, 0, 0], bool)
    res = {}

    def by_score(score):
        sc = np.where(np.isnan(score), -np.inf, score)
        o = np.argsort(-sc, axis=1, kind="stable")[:, :2]
        return np.take_along_axis(allq, o, 1).max(1)

    def floor_ev(fl):
        ok = ~np.isnan(allx) & ((allx + M >= fl) | ~isnew)
        # new healthy draws by EV (ties: earlier); anchors after every new draw, 34.86 first
        score = np.where(isnew, alle * 10 + np.array([0.3, 0.2, 0.1, 0, 0]), np.array([0, 0, 0, -1.0, -0.9]))
        return by_score(np.where(ok, score, np.nan))

    res["K1_GH31"] = floor_ev(31.0)
    res["K2_F34.0"] = floor_ev(34.0)
    res["K2b_F34.5"] = floor_ev(34.5)
    res["K3_top2pub"] = by_score(allx)
    pm = np.where(isnew, posterior_mean(np.nan_to_num(allx), np.nan_to_num(alle), S), 0.0)
    pm = np.where(np.isnan(allx), np.nan, pm)
    res["K4_bayes"] = by_score(pm)
    PL = dict(SD=0.35, FMAX=4.0, P_DEG=0.15)              # one fixed planner prior for every scenario
    pm2 = np.where(isnew, posterior_mean(np.nan_to_num(allx), np.nan_to_num(alle), S, PL), 0.0)
    res["K4f_bayesfix"] = by_score(np.where(np.isnan(allx), np.nan, pm2))
    # K5: hedge = best new by the EV floor-34.0 rule + always the best v7 anchor
    ok = ~np.isnan(cx) & (cx + M >= 34.0)
    sc = np.where(ok, cev * 10 + np.array([0.3, 0.2, 0.1]), -np.inf)
    j = np.argmax(sc, 1)
    has = np.isfinite(sc.max(1))
    qbest = np.where(has, np.take_along_axis(cq, j[:, None], 1)[:, 0], -np.inf)
    res["K5_hedge"] = np.maximum(qbest, aq[:, 1])
    res["oracle"] = np.nanmax(allq, 1)
    return res


def summarize(out, S):
    s1 = np.isfinite(out["s1t"])
    r = {"P(S1)": s1.mean(), "S1 med h": np.median(out["s1t"][s1]) if s1.any() else np.nan,
         "P(S1=v74)": (out["s1c"] == 2).mean(),
         "P(S2 lands<=pick)": (out["L2"] <= S["PICK"]).mean(), "P(S2 lands<=72)": (out["L2"] <= 72).mean(),
         "P(S3 lands<=72)": (out["L3"] <= 72).mean(), "P(S3 sub<60)": 0.0}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60000)
    a = ap.parse_args()
    N = a.n
    rules = ["K1_GH31", "K2_F34.0", "K2b_F34.5", "K3_top2pub", "K4_bayes", "K4f_bayesfix", "K5_hedge", "oracle"]
    m = lambda o, k: float(np.mean(o[k]))
    tdists = {"T18-27 +1/d (this week)": dict(TLO=18, THI=27, DRIFT=1.0), "T20-30 +1.5/d (central)": dict(),
              "T24-34 +3/d (worse)": dict(TLO=24, THI=34, DRIFT=3.0), "T28-38 +3/d (bad)": dict(TLO=28, THI=38, DRIFT=3.0)}

    print("=" * 118)
    print("Q1: S1 policy x turnaround. S2 rule 'same', X1-T-K off. E[max private of the 2 picks] - v7 private mean (pts);")
    print("    K2 = floor 34.0 + offline EV; @17:30 = Eesh picks at his Mon bedtime, @23:59 = picks at the deadline;")
    print("    K6 = K2 at bedtime unless S2 is still scoring, then an empty selection (auto top-2 public at the deadline)")
    for tn, tk in tdists.items():
        S = scen(**tk)
        print(f"-- {tn}")
        for pol in ("fast", "wait45", "wait6", "wait9", "wait12", "wait99", "reorder6", "reorder9", "reorder12"):
            o = simulate(N, S, pol, "same", seed=11)
            s1 = np.isfinite(o["s1t"])
            print(f"   {pol:9s} S1 med {np.median(o['s1t'][s1]):5.2f}h P(S1) {s1.mean():.3f} P(v74) {np.mean(o['s1c'] == 2):.2f}"
                  f" | S2<=17:30 {np.mean(o['L2'] <= 65.5):.3f} <=23:59 {np.mean(o['L2'] <= 72):.3f} | S3<=23:59 "
                  f"{np.mean(o['L3'] <= 72):.3f} | K2 {m(o, 'K2_F34.0@65.5'):.3f}/{m(o, 'K2_F34.0@72.0'):.3f}"
                  f" K6 {m(o, 'K6_adapt'):.3f} K1 {m(o, 'K1_GH31@65.5'):.3f}/{m(o, 'K1_GH31@72.0'):.3f}")
    print(f"   (base: keep the two v7 draws = {m(o, 'base'):.3f})")

    print("=" * 118)
    print("Q2: S2 rule (S1 policy wait9). Columns: K2@17:30 / K2@23:59 / K6")
    for sk in [dict(), dict(P_DEG=0.30, FMAX=6.0), dict(SD=0.8), dict(P_ERR=0.15), dict(TLO=24, THI=34, DRIFT=3.0),
               dict(TLO=24, THI=34, DRIFT=3.0, PREAPPROVE_UNHEALTHY=True), dict(P_ERR=0.15, PREAPPROVE_UNHEALTHY=True),
               dict(PREAPPROVE_UNHEALTHY=True)]:
        S = scen(**sk)
        print(f"-- {sk or 'central'}")
        for s2r in ("same", "retry", "upgrade", "switch_low", "diversify"):
            o = simulate(N, S, "wait9", s2r, seed=12)
            print(f"   {s2r:10s} {m(o, 'K2_F34.0@65.5'):.3f} / {m(o, 'K2_F34.0@72.0'):.3f} / {m(o, 'K6_adapt'):.3f}")

    print("=" * 118)
    print("Q3: pick rules (wait9, S2 'same', X1-T-K off), E[max private]; rows at Mon 17:30 and at the deadline")
    grid = [("central", dict()), ("no degradation", dict(P_DEG=0.0)), ("deg .30 fmax 6", dict(P_DEG=0.30, FMAX=6.0)),
            ("deg .30 fmax 10", dict(P_DEG=0.30, FMAX=10.0)), ("SD 0.20", dict(SD=0.20)), ("SD 0.80", dict(SD=0.8)),
            ("SD 1.65", dict(SD=1.65)), ("SD .8 deg .3 f6", dict(SD=0.8, P_DEG=0.3, FMAX=6.0)),
            ("T24-34 +3/d", dict(TLO=24, THI=34, DRIFT=3.0)), ("T18-27 +1/d", dict(TLO=18, THI=27, DRIFT=1.0))]
    print("   " + " " * 21 + "".join(f"{r:>13s}" for r in rules) + "     K6_adapt")
    for gn, gk in grid:
        S = scen(**gk)
        o = simulate(N, S, "wait9", "same", seed=13)
        for t in (65.5, 72.0):
            print(f"   {gn:15s}@{t:4.1f} " + "".join(f"{m(o, f'{r}@{t:.1f}'):13.3f}" for r in rules)
                  + (f"   {m(o, 'K6_adapt'):10.3f}" if t == 65.5 else ""))
    print("-- implied break-even public score of ONE new draw vs a v7 anchor (posterior mean = 0)")
    xs = np.linspace(-3, 2, 5001)
    for nm, ev in (("v7.4", 0.98), ("v7.3", 0.53), ("v7.4-noTB", 0.55), ("v7.3-noTB", 0.10), ("v7.4 T twin", 1.43)):
        row = []
        for sd in (0.2, 0.35, 0.8):
            pmv = posterior_mean(xs, np.full_like(xs, ev), None, dict(SD=sd, FMAX=4.0, P_DEG=0.15))
            row.append(f"{M + xs[np.argmax(pmv > 0)]:.2f} (SD {sd})")
        print(f"   {nm:12s} EV +{ev:.2f}: " + " | ".join(row))

    print("=" * 118)
    print("Q1b: commit-queue sensitivity (central T). PQ = P(a commit kernel waits 1-8 h). K2@17:30 / K2@23:59 / K6, P(S1=v74)")
    for pq in (0.0, 0.2, 0.4):
        S = scen(PQ=pq)
        row = []
        for pol in ("fast", "wait9", "wait12", "reorder9", "reorder12"):
            o = simulate(N, S, pol, "same", seed=16)
            row.append(f"{pol} {m(o, 'K2_F34.0@65.5'):.3f}/{m(o, 'K2_F34.0@72.0'):.3f}/{m(o, 'K6_adapt'):.3f} p{np.mean(o['s1c'] == 2):.2f}")
        print(f"   PQ {pq:.1f}: " + " | ".join(row))
    print("=" * 118)
    print("Q5: X1-T-K on vs off (wait9, S2 'same' + rule 2 twin), same seeds. E[max]: K2@17:30 / K2@23:59 / K6")
    for tn, tk in [("central", dict()), ("T18-27", dict(TLO=18, THI=27, DRIFT=1.0)), ("T24-34 +3/d", dict(TLO=24, THI=34, DRIFT=3.0)),
                   ("SD 0.8", dict(SD=0.8)), ("deg .3 f6", dict(P_DEG=0.3, FMAX=6.0))]:
        res = {}
        for x1t in (False, True):
            o = simulate(N, scen(X1T=x1t, **tk), "wait9", "same", seed=15)
            res[x1t] = o
        on, off = res[True], res[False]
        d = [m(on, k) - m(off, k) for k in ("K2_F34.0@65.5", "K2_F34.0@72.0", "K6_adapt")]
        print(f"   {tn:12s} P(GO) {np.mean(on['GO']):.3f} P(twin = S2) {np.mean(on['twin_used']):.3f} | off "
              f"{m(off, 'K2_F34.0@65.5'):.3f}/{m(off, 'K2_F34.0@72.0'):.3f}/{m(off, 'K6_adapt'):.3f} | on "
              f"{m(on, 'K2_F34.0@65.5'):.3f}/{m(on, 'K2_F34.0@72.0'):.3f}/{m(on, 'K6_adapt'):.3f} | delta "
              + "/".join(f"{x:+.3f}" for x in d))


if __name__ == "__main__":
    main()
