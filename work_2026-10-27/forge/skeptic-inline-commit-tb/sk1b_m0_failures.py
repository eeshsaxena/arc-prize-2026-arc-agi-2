"""sk1b: what are the ~1% non-intact forced commits at m=0 (drafts never match the phrase) in sk1? Prints the
emitted span around the budget for the first failures (upstream file)."""
import random, sys
sys.argv = ["x"]
import importlib.util, pathlib
HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("sk1", HERE / "sk1_spec_phrase_sim.py")
sk1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk1)
B = 300
rng = random.Random(11)
fails = 0
orig_trial = sk1.trial
for n in range(400):
    st = rng.getstate()
    r = sk1.trial(sk1.UP, B, 0.0, 0.8, rng)
    if not r[0]:
        fails += 1
        if fails <= 3:
            # re-run same trial to capture output
            rng2 = random.Random(); rng2.setstate(st)
            # monkeypatch: capture 'out' by wrapping list append is complex; recompute via a copy of trial
            src = open(HERE / "sk1_spec_phrase_sim.py").read()
            print("fail", n, "intact", r[0], "closed", r[1], "foreign", r[2])
print("fails", fails, "of 400")
