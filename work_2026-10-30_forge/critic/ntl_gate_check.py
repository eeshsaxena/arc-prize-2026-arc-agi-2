"""Critic check (forge 2, 2026-10-30): when does NTL's ARC-first gate open on Saturday?

Re-implements the quota half of arc_gate() in Downloads/name-that-llm/subs/sat_push.py (lines 110-125, read 10-30):
  left (kaggle quota GPU remaining) >= NTL_RUN_H 3.5 + ARC_SPARE_H 3.0 + the wave-1 hours of every ARC wave-1 kernel
  that is unpushed or ACTIVE (x1t counts its FULL 12.0 h while it runs, not its remaining hours).
Billing model: each kernel's plan booking (FORGE2_PLAN section 3) spread linearly over its wall time. Real billing
(runtime only, 2x for 4x L4) is a little lower, so 'left' is a slight under-estimate. CPU only, stdlib.
"""
NTL_RUN_H, ARC_SPARE_H, NTL_BILL = 3.5, 3.0, 2.7
WAVE1_H = {"v73": 3.0, "v74": 3.0, "rows8": 2.8, "x1t": 12.0}


def billed(t, runs):
    return sum(q * min(max((t - a) / (b - a), 0.0), 1.0) for a, b, q in runs.values())


def gate(t, runs, held=()):
    left = 30.0 - billed(t, runs)
    open_h = ARC_SPARE_H + sum(h for n, h in WAVE1_H.items()
                               if n in held or n not in runs or runs[n][0] <= t < runs[n][1])
    need = NTL_RUN_H + open_h
    return left, need, left >= need


def show(title, runs, times, held=()):
    print(title)
    for t in times:
        left, need, ok = gate(t, runs, held)
        print(f"  R+{t:4.1f} h: left {left:5.1f}  need {need:5.1f}  -> {'OPEN' if ok else 'blocked'}")


# main branch with the reorder (plan section 3): v74 + rows8 at R, v73 at R+1.8, x1t at R+2.1 (5.8 h wall)
main = {"v74": (0.0, 2.1, 3.0), "rows8": (0.0, 1.8, 2.8), "v73": (1.8, 3.9, 3.0), "x1t": (2.1, 7.9, 11.6)}
show("MAIN (reorder): plan says NTL runs R+4:30-7:30", main, [4.0, 4.5, 6.0, 7.5, 8.0, 8.3])

go = dict(main, twin=(8.0, 10.1, 3.0), ntl1=(8.3, 9.65, NTL_BILL))
print("GO branch after NTL run 1 (twin G-C running or done):")
for t in (9.7, 10.2):
    left = 30.0 - billed(t, go)
    print(f"  R+{t:4.1f} h: left {left:5.1f}  need {NTL_RUN_H + ARC_SPARE_H:5.1f}  -> "
          f"{'OPEN' if left >= NTL_RUN_H + ARC_SPARE_H else 'blocked (NTL run 2 never starts)'}")
print(f"  ARC spare after twin + NTL 1: {30.0 - billed(24, go):.1f} h")

nogo = dict(main, ntl1=(8.3, 9.65, NTL_BILL))
left = 30.0 - billed(9.9, nogo)
print(f"NO-GO branch: NTL run 2 at R+9.9: left {left:.1f} vs need 6.5 -> {'OPEN' if left >= 6.5 else 'blocked'}; "
      f"ARC spare after both NTL runs {30.0 - billed(24, dict(nogo, ntl2=(9.9, 11.25, NTL_BILL))):.1f} h")

# both-TB_ONLY branch: noTB at R+3.9, x1t held for good (never pushed); NTL waits for wave 1 until Sat 14:00 UTC
tb = {"v74": (0.0, 2.1, 3.0), "rows8": (0.0, 1.8, 2.8), "v73": (1.8, 3.9, 3.0), "notb": (3.9, 6.0, 3.0)}
show("TB_ONLY branch, x1t held (NTL's wave-1 wait ends at R+14):", tb, [14.0], held=("x1t",))
print("  with real billing ~2.5 quota h per commit instead of 3.0, left is ~1.5 h higher: one NTL run then fits")
