"""Skeptic bound for lever nccl-p2p-probe: how much engine time can NCCL env tuning return, in LB points.
Inputs (cited): step fit 70.8 ms + 11.91 ms/GB (forge/engine-layout/el1_output.txt), 24 x 39K step 162.1 ms;
prefill cost 0.295 decode-tok per prefilled tok (v7 log 515->121 tok/s at 1,335 prompt tok/s, HANDOFF);
prefix-cache real-cap gain +13..18% (el9) => re-prefill share; points 0.020..0.038 per +1% tokens (el7, central 0.028)."""
STEP = 162.1
dec_comm_ms = [(10, "low"), (16, "mid"), (25, "high incl. logits gathers")]
prefill_share = {"v7 (no prefix cache)": 0.19, "v7.2 (prefix cache ships)": 0.05}
prefill_comm_frac = [0.2, 0.3, 0.5]
cuts = {"SHM tune realistic": (0.15, 0.25), "SHM tune optimistic": (0.30, 0.40), "P2P works (unlikely)": (0.50, 0.60)}
for base, ps in prefill_share.items():
    print(f"== {base}: prefill share of engine time {ps:.0%}")
    for cname, (cd, cp) in cuts.items():
        out = []
        for dc, _ in dec_comm_ms:
            for pf in prefill_comm_frac:
                g = (1 - ps) * (dc * cd / STEP) + ps * pf * cp
                out.append(g)
        lo, hi = min(out), max(out)
        print(f"  {cname:24s} decode cut {cd:.0%} prefill-AR cut {cp:.0%}: +{lo*100:.1f}%..+{hi*100:.1f}% tokens"
              f" -> {lo*100*0.020:.2f}..{hi*100*0.038:.2f} pts (central {((lo+hi)/2)*100*0.028:.2f})")
print("gate check: probe gate 4 ms/step = %.1f%% decode -> %.2f pts; A/B ship gate +3%% -> %.2f pts; >0.2 pts needs >= +%.1f%% tokens"
      % (4 / STEP * 100, 4 / STEP * 100 * 0.028, 3 * 0.028, 0.2 / 0.028))
