"""Same-seed check: S1 cutoff / order x S2 rule (central and worse turnaround, PQ 0.2 and 0.4)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import endgame_sim as E
m = lambda o, k: float(np.mean(o[k]))
for tn, tk in [("central", dict()), ("T24-34 +3/d", dict(TLO=24, THI=34, DRIFT=3.0)), ("central PQ .4", dict(PQ=0.4))]:
    print(f"-- {tn}: K2@17:30 / K2@23:59 / K6")
    for pol in ("wait9", "wait12", "reorder9", "reorder12"):
        row = []
        for s2r in ("same", "retry", "upgrade"):
            o = E.simulate(60000, E.scen(**tk), pol, s2r, seed=21)
            row.append(f"{s2r} {m(o, 'K2_F34.0@65.5'):.3f}/{m(o, 'K2_F34.0@72.0'):.3f}/{m(o, 'K6_adapt'):.3f}")
        print(f"   {pol:9s} " + " | ".join(row))
