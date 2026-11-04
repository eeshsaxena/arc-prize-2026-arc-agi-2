"""V4 (verify-admission-data): qb_engine assumes every sequence decodes exactly ACC = 2.5 tokens per step, so a first
wave of 24 starts and grows in lockstep. Real per-request MTP acceptance differs by task (EXP-T first-wave natural
outputs: 906-1,000 tokens/min, about +-5%; first-wave forced completions spread over 11.5 min, 07:07-07:18). Lockstep
growth maximises the KV cliff, which is the case FOR C22 and staggering. This test builds a copy of qb_engine with a
per-output speed factor (mean-preserving, tied to the output's position in the seeded queue so variants stay paired)
and re-runs the key comparisons.

The copy is made by exact text substitution of the 4 lines that use `acc` (each asserted to match once); nothing else
in qb_engine.py changes. Factor f ~ U(1 - w, 1 + w), w = 0.10 and 0.20; per-request acc = ACC x f.
Usage: python v4_het_speed.py [n_seeds]
"""
import math, random, statistics as st, sys, time, types

SRC = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/tbx/qb-admission/qb_engine.py"
code = open(SRC, encoding="utf-8").read()
SUBS = [
    ('__slots__ = ("P", "gen", "target", "computed", "blocks", "out", "stage", "pre")',
     '__slots__ = ("P", "gen", "target", "computed", "blocks", "out", "stage", "pre", "acc")'),
    ("self.computed, self.blocks, self.pre = 0.0, 0, 0",
     "self.computed, self.blocks, self.pre = 0.0, 0, 0\n        self.acc = ACC * HET(out.idx)"),
    ("nf = min(int(((r.blocks - G) * BLK - (1 + NSPEC) - LOOK - r.computed) // acc) + 1 for r in running)",
     "nf = min(int(((r.blocks - G) * BLK - (1 + NSPEC) - LOOK - r.computed) // (r.acc * acc / ACC)) + 1 for r in running)"),
    ("fin = min(int(math.ceil((r.target - r.gen) / acc)) for r in running)",
     "fin = min(int(math.ceil((r.target - r.gen) / (r.acc * acc / ACC))) for r in running)"),
    ("g = min(r.target - r.gen, n * acc)", "g = min(r.target - r.gen, n * r.acc * acc / ACC)"),
    ("g = min(r.target - r.gen, acc)", "g = min(r.target - r.gen, r.acc * acc / ACC)"),
]
for a, b in SUBS:
    assert code.count(a) == 1, a
    code = code.replace(a, b)
# Out.idx must be set before the Req is built: in submit_new the Req is created after o.idx is assigned (checked).
assert code.index("o.idx = nsub[0]") < code.index("r = Req(P, tgt, o, 1)")
W = [0.0]


def HET(idx):
    if W[0] <= 0 or idx is None or idx < 0:
        return 1.0
    return 1.0 + W[0] * (2 * random.Random(1_000_003 * idx + 17).random() - 1)


E = types.ModuleType("qbx_engine_het")
E.__dict__["HET"] = HET
exec(compile(code, "qbx_engine_het", "exec"), E.__dict__)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
TR = E.load_traces()


def lin(per_slot_s, first=1, C=24):
    return lambda t: min(C, first + int(t // per_slot_s))


def two(first, after_min, C=24):
    return lambda t: first if t < after_min * 60 else C


VARS = [("C22", dict(conc=22)), ("C20", dict(conc=20)), ("stagger 60 s", dict(limit=lin(60))),
        ("16->24 @10", dict(limit=two(16, 10))), ("16->24 @20", dict(limit=two(16, 20)))]


def run(seed, **kw):
    return E.simulate(E.random_source(TR, seed), mode="tb", nblocks=917, t_sweep=E.T_SWEEP,
                      sweep_window=E.SWEEP_WINDOW, step_penalty=0.02, **kw)


if __name__ == "__main__":
    t0 = time.time()
    print(f"{N} paired seeds; TB; cells = mean token delta vs C24 no stagger (sd of the paired difference)")
    for w in (0.0, 0.10, 0.20):
        W[0] = w
        base = [run(s) for s in range(N)]
        cells = []
        for vn, vk in VARS:
            rs = [run(s, **vk) for s in range(N)]
            d = [a["gen"] / b["gen"] - 1 for a, b in zip(rs, base)]
            cells.append(f"{vn} {st.mean(d):+6.2%} (sd {st.pstdev(d):4.2%})")
        print(f"speed spread +-{w:.0%}: base {st.mean(b['pre'] for b in base):4.1f} preemptions, "
              f"{st.mean(b['recompute'] for b in base) / 1e3:4.0f}K recompute, "
              f"{st.mean(b['gen'] for b in base) / (E.T_SWEEP + E.SWEEP_WINDOW):4.0f} tok/s | " + " | ".join(cells), flush=True)
    print(f"({time.time() - t0:.0f} s)")
