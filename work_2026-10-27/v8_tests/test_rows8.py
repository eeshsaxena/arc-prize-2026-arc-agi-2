"""(i) v7.3 ROWS8 and ROUTE_ORDER in build_hybrid.py, plus the R2 bench and its readout. CPU only, nothing pushed;
scratch builds only (hybrid_nb/ is not touched), all with one frozen copy of the current qwen_phase.py.
  * builds: ROWS8 unset == ROWS8=0 == the default build byte for byte, == version 7 apart from cell 9 (qwen_phase.py);
    ROWS8=1 changes cell 5 only: it compiles, and ignoring indentation it replaces exactly 3 version-7 lines (the two
    signatures, the 540 s loop test; the DFS call stays as the else branch); ROUTE_ORDER=r1 changes the run cell only, by "--route-order r1" at
    the end of both qwen_extra strings (which parse with qwen_phase's argparse); the flags compose; bad values refused;
  * the ROWS8=1 arc_solver.py and version 7's, imported with unsloth / peft / datasets / transformers stubbed, a fake
    tokenizer (1 token per digit / newline / role tag) and a deterministic fake model whose logits depend only on a
    row's own tokens (so 4x4 and 2x8 must agree exactly):
    - rows8_batches: 8 rows only for a (output, prompt length) lane of <= 3600 tokens (A+D, B+C, one length each, every
      view once, the merged batch where its first half was); > 3600 keeps version 7's batches in order; mixed tasks;
      the boundary max_ctx = L merges and L - 1 does not;
    - turbo-DFS: 2x8 == 4x4 (candidates and scores per view), calls between max and sum of the halves; the patched
      inference_turbo_dfs with its default window == version 7's;
    - OOM split (at the prefill, mid-DFS), the per-task oom flag; the window rule (135 s per view capped at 1740 s);
    - worker(): ROWS8 == version 7 dumps byte for byte on 4 eval2 tasks; per-task fallback after an 8-row failure in
      the first or a later merged batch, and after a rows8_batches failure; a failure on every path still raises;
  * the bench (kaggle_bench/bench_rows8.run_rank, fake model with 2 ms per call) writes records that rows8_readout.py
    reads: both arms complete, kgmon top-2 identical on every output, 0 errors, merged calls <= the halves' calls.
Prints RESULT ALL PASS or RESULT FAILED: [...].  Run: python v8_tests/test_rows8.py
"""
import argparse, bz2, contextlib, difflib, glob, importlib, io, json, os, pickle, queue, random, re, shutil, subprocess
import sys, tempfile, time, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v8_common as C  # noqa: E402

import torch  # noqa: E402

BENCH = C.ROOT + "/work_2026-10-27/forge/nvarc-stage/kaggle_bench"
NB7 = C.V7 + "/hybrid_nb_b_v7/arc-agi2-hybrid-v4.ipynb"
src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])  # noqa: E731
rb = lambda p: open(p, "rb").read()  # noqa: E731
TD = tempfile.mkdtemp(prefix="rows8_test_")

# ------------------------------------------------------------------ builds
shutil.copytree(C.ROOT + "/work_2026-10-07/v3_push", os.path.join(TD, "w", "v3_push"))
HD = os.path.join(TD, "w", "hybrid")
os.makedirs(HD)
shutil.copy(C.HY + "/build_hybrid.py", HD)
shutil.copy(C.QP_V8, os.path.join(HD, "qwen_phase.py"))  # frozen: another track edits qwen_phase.py
QP = open(os.path.join(HD, "qwen_phase.py"), encoding="utf-8").read()


def build(**flags):
    env = {k: v for k, v in os.environ.items() if k not in ("HARNESS", "FP8CFG", "PREFIX_CACHE", "ROUTE_ORDER", "ROWS8")}
    env.update(T_SWITCH_MIN="420", MAX_BATCHED="0", **flags)
    r = subprocess.run([sys.executable, os.path.join(HD, "build_hybrid.py")], env=env, capture_output=True, text=True)
    p = os.path.join(HD, "hybrid_nb", "arc-agi2-hybrid-v4.ipynb")
    return r, (rb(p) if r.returncode == 0 else None)


r0, b_def = build()
_, b_r0 = build(ROWS8="0")
_, b_r1 = build(ROWS8="1")
_, b_ro = build(ROUTE_ORDER="r1")
_, b_both = build(ROWS8="1", ROUTE_ORDER="r1")
r_bad8, b_bad8 = build(ROWS8="2")
r_badro, b_badro = build(ROUTE_ORDER="r2")
nb_def, nb_r1, nb_ro, nb_both = (json.loads(b) for b in (b_def, b_r1, b_ro, b_both))
nb7 = json.load(open(NB7, encoding="utf-8"))
cd, c1, co, cb, c7 = nb_def["cells"], nb_r1["cells"], nb_ro["cells"], nb_both["cells"], nb7["cells"]
C.check("ROWS8 unset == ROWS8=0, byte for byte", b_def is not None and b_def == b_r0, r0.stderr[-300:])
C.check("default build == version 7 apart from cell 9 (the current qwen_phase.py)",
        len(cd) == len(c7) == 11 and all(cd[i] == c7[i] for i in range(11) if i != 9)
        and src(cd[9]) == "%%writefile qwen_phase.py\n" + QP
        and {k: v for k, v in nb_def.items() if k != "cells"} == {k: v for k, v in nb7.items() if k != "cells"})
C.check("ROWS8=1: only cell 5 differs from the default build", len(c1) == 11 and
        [i for i in range(11) if c1[i] != cd[i]] == [5] and {k: v for k, v in nb_r1.items() if k != "cells"}
        == {k: v for k, v in nb_def.items() if k != "cells"})
s5, s5_7 = src(c1[5]), src(cd[5])
C.check("ROWS8=1 cell 5: %%writefile arc_solver.py, compiles, cell metadata unchanged",
        s5.startswith("%%writefile arc_solver.py\n") and compile(s5.split("\n", 1)[1], "c5", "exec") is not None
        and {k: v for k, v in c1[5].items() if k != "source"} == {k: v for k, v in cd[5].items() if k != "source"})
d = list(difflib.ndiff([l.strip() for l in s5_7.split("\n")], [l.strip() for l in s5.split("\n")]))
removed = [l[2:] for l in d if l.startswith("- ")]
C.check("ROWS8=1 cell 5: ignoring indentation exactly 3 version-7 lines are replaced (the DFS call stays, as the "
        "else branch)", sorted(removed) == sorted([
            "def turbo_dfs(model, logits, max_new_tokens, max_score, scores, pos, cache, start_time, end_time) -> dict:",
            "while time.time() - start_time < 540 and time.time() < end_time:",
            "def inference_turbo_dfs(model, prefix_tokens, max_new_tokens, max_score, end_time):"]), removed)
added = [l[2:] for l in d if l.startswith("+ ")]
C.check("ROWS8=1 cell 5: no em dash and no tab added", all(s5.count(x) == s5_7.count(x) for x in (chr(0x2014), chr(9)))
        and all(chr(0x2014) not in l for l in added), len(added))
s10, s10d = src(co[10]), src(cd[10])
rer = re.search(r'global_end_time - 600, "([^"]*)"', s10).group(1)
com = re.search(r'40 \* 60\), "([^"]*)"', s10).group(1)
rerd = re.search(r'global_end_time - 600, "([^"]*)"', s10d).group(1)
comd = re.search(r'40 \* 60\), "([^"]*)"', s10d).group(1)
C.check("ROUTE_ORDER=r1: only cell 10 differs from the default build", [i for i in range(11) if co[i] != cd[i]] == [10])
C.check("ROUTE_ORDER=r1: both qwen_extra strings end with --route-order r1, nothing else changed",
        rer == (rerd + " " if rerd else "") + "--route-order r1" and com == comd.rstrip() + " --route-order r1"
        and s10.replace('"' + rer + '"', '"' + rerd + '"', 1).replace('"' + com + '"', '"' + comd + '"', 1) == s10d,
        (rer, com))
C.check("ROWS8=1 + ROUTE_ORDER=r1: cell 5 of the ROWS8 build, cell 10 of the ROUTE_ORDER build, rest default",
        cb[5] == c1[5] and cb[10] == co[10] and all(cb[i] == cd[i] for i in range(11) if i not in (5, 10)))
C.check("ROWS8=2 and ROUTE_ORDER=r2 are refused", r_bad8.returncode != 0 and "ROWS8 must be 0 or 1" in r_bad8.stderr
        and r_badro.returncode != 0 and "ROUTE_ORDER must be v7 or r1" in r_badro.stderr)
if "--route-order" in QP:
    qp = C.load(os.path.join(HD, "qwen_phase.py"), "qp_rows8")

    class Stop(Exception):
        pass

    def parsed(argv):
        orig = argparse.ArgumentParser.parse_args

        def grab(self, *a, **k):
            raise Stop(orig(self, *a, **k))
        argparse.ArgumentParser.parse_args = grab
        old = sys.argv
        sys.argv = ["qwen_phase.py"] + argv
        try:
            qp.main()
        except Stop as e:
            return vars(e.args[0])
        finally:
            argparse.ArgumentParser.parse_args = orig
            sys.argv = old
    pr, pc = parsed(["--end-time", "0"] + rer.split()), parsed(["--end-time", "0"] + com.split())
    C.check("ROUTE_ORDER=r1 strings parse with qwen_phase's argparse: route_order r1 in both",
            pr["route_order"] == "r1" and pc["route_order"] == "r1" and pc["max_outputs"] == 24)
else:
    C.check("qwen_phase.py has --route-order (another track adds it)", False, "not in the current qwen_phase.py")

# ------------------------------------------------------------------ stubs, fake tokenizer, fake model
FAKE = {}


class FakeTok:
    MAP = {"<|im_start|>": 14, "<|im_end|>": 15, "user": 11, "assistant": 12, "\n": 10}
    INV = {v: k for k, v in MAP.items()}
    RX = re.compile(r"<\|im_start\|>|<\|im_end\|>|user|assistant|\n|\d")

    def encode(self, text):
        return [int(t) if t.isdigit() else self.MAP[t] for t in self.RX.findall(text)]

    def decode(self, ids):
        return "".join(str(i) if i < 10 else self.INV.get(i, "") for i in ids)


def g_logits(h, k):
    """Deterministic logits of one row from its own state: a 2x2 grid 'ab\\ncd' then EOS, with frequent close
    alternatives so the DFS branches."""
    rng = random.Random((h * 31 + k) & 0xFFFFFFFFFFFF)
    lg = [-4.0] * 16
    pref = 15 if k >= 5 else 10 if k == 2 else rng.randrange(10)
    lg[pref] = 8.0
    if rng.random() < 0.45:
        lg[rng.choice([t for t in range(10) if t != pref])] = 8.0 - rng.uniform(0.1, 1.3)
    return lg


def step(s, t):
    h, k = s
    return ((h * 1000003 + t + 1) % (2 ** 61 - 1), -1 if t == 12 else k + 1)


class FakeCache:
    def __init__(self, states):
        self.states = states


class FakeModel:
    """Logits of a row depend only on that row's own tokens (rolling hash + tokens since the last 'assistant')."""

    def __init__(self, sleep=0.0):
        self.device, self.sleep, self.log, self.fail = torch.device("cpu"), sleep, [], None

    def named_parameters(self):
        return []

    def __call__(self, input_ids=None, position_ids=None, past_key_values=None, return_dict=True, use_cache=True):
        n, L = input_ids.shape
        kind = "decode" if past_key_values is not None else ("prefill" if use_cache else "score")
        self.log.append((kind, n, L))
        if self.fail is not None:
            self.fail(kind, n, self)
        if self.sleep:
            time.sleep(self.sleep)
        ids = input_ids.tolist()
        if kind == "decode":
            states = [step(s, row[0]) for s, row in zip(past_key_values.states, ids)]
            return types.SimpleNamespace(logits=torch.tensor([[g_logits(*s)] for s in states]),
                                         past_key_values=FakeCache(states))
        states, out = [], []
        for row in ids:
            s, rowl = (0, 0), []
            last12 = max([i for i, t in enumerate(row) if t == 12] or [0])
            for i, t in enumerate(row):
                s = step(s, t)
                if kind == "score":
                    rowl.append(g_logits(*s) if i >= last12 else [0.0] * 16)
            states.append(s)
            out.append(rowl if kind == "score" else [g_logits(*s)])
        return types.SimpleNamespace(logits=torch.tensor(out), past_key_values=FakeCache(states))


def stubs():
    class FastLanguageModel:
        @staticmethod
        def from_pretrained(**kw):
            return FAKE["model"], FAKE["tok"]

        @staticmethod
        def get_peft_model(model, **kw):
            return model

        @staticmethod
        def for_training(model):
            return model

        @staticmethod
        def for_inference(model):
            return model

    class UnslothTrainer:
        def __init__(self, model=None, **kw):
            self.model = model
            self.accelerator = types.SimpleNamespace(unwrap_model=lambda m, keep_fp32_wrapper=False: m, num_processes=1)

        def train(self):
            return "fake-stats"

    class DataCollatorForLanguageModeling:
        def __init__(self, tokenizer=None, mlm=False):
            self.tokenizer = tokenizer

    mods = {"unsloth": dict(FastLanguageModel=FastLanguageModel, UnslothTrainer=UnslothTrainer,
                            UnslothTrainingArguments=lambda **kw: types.SimpleNamespace(**kw)),
            "peft": dict(get_peft_model_state_dict=lambda model, adapter_name=None: {},
                         set_peft_model_state_dict=lambda model, w, adapter_name=None: None),
            "datasets": dict(Dataset=types.SimpleNamespace(from_list=lambda rows: rows)),
            "transformers": dict(DataCollatorForLanguageModeling=DataCollatorForLanguageModeling, AutoTokenizer=object)}
    for name, attrs in mods.items():
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
    torch.cuda.reset_peak_memory_stats = lambda *a, **k: None
    torch.cuda.max_memory_allocated = lambda *a, **k: 0


stubs()
MOD = os.path.join(TD, "mods")
os.makedirs(MOD)
for name, cell in (("arc_loader.py", c1[3]), ("arc_decoder.py", c1[4]), ("arc_solver.py", c1[5]),
                   ("arc_solver_v7.py", c7[5])):
    s = src(cell)
    open(os.path.join(MOD, name), "w", encoding="utf-8").write(s.split("\n", 1)[1])
sys.path.insert(0, MOD)
S8 = importlib.import_module("arc_solver")
S7 = importlib.import_module("arc_solver_v7")
CHJ = json.load(open(C.CH))


class LocalDS(S8.ArcDataset):  # worker() reads /kaggle/input/...: the local copy of the competition file instead
    @classmethod
    def from_file(cls, queries_file, keys=None):
        return super().from_file(C.CH, keys)


S8.ArcDataset = S7.ArcDataset = LocalDS
sys.path.insert(0, BENCH)
import bench_rows8 as BR  # noqa: E402
import rows8_readout as RO  # noqa: E402

BLK = BR.blocks(open(S8.__file__, encoding="utf-8").read())
C.check("bench blocks() cut worker()'s setup / ttt / prep / score from the ROWS8 arc_solver.py", all(BLK.values())
        and BR.blocks(open(S7.__file__, encoding="utf-8").read())["prep"] == BLK["prep"])
FAKE["tok"], FAKE["model"] = FakeTok(), FakeModel()
NS = dict(vars(S8))
NS.update(cfg=dict(S8.PASS_A_CFG), rank=0)
with contextlib.redirect_stdout(io.StringIO()):
    exec(BLK["setup"], NS)
ARC = LocalDS.from_file("x")


def views_of(task):
    """eval views + version 7's batches of a task, through worker()'s own code (the bench's prep block)."""
    NS["key"], NS["arc_test_set"] = task, ARC
    with contextlib.redirect_stdout(io.StringIO()):
        exec(BLK["ttt"], NS)
        exec(BLK["prep"], NS)
    return NS["eval_ds"], [list(b) for b in NS["batches"]]


def ntok(eval_ds, sk):
    return len(FAKE["tok"].encode(eval_ds.get(sk, NS["formatter"])["input"]))


# ------------------------------------------------------------------ rows8_batches
ok_all, info = True, {}
for task in ("36a08778", "4a21e3da", "221dfab4", "62593bfd", "aa4ec2a5", "1818057f"):
    eval_ds, v7 = views_of(task)
    merged, halves = S8.rows8_batches(v7, eval_ds, NS["formatter"], FAKE["tok"])
    flat = [sk for b in merged for sk in b]
    ok = sorted(flat) == sorted(sk for b in v7 for sk in b) and len(flat) == len(set(flat))
    pos = {tuple(b): i for i, b in enumerate(v7)}
    expect, used = [], set()
    for b in merged:
        n1 = halves.get(tuple(b))
        lens = {ntok(eval_ds, sk) for sk in b}
        if n1 is None:
            ok &= tuple(b) in pos and len(b) <= 4
        else:
            h1, h2 = tuple(b[:n1]), tuple(b[n1:])
            ok &= h1 in pos and h2 in pos and pos[h2] > pos[h1] and len(b) == 8 and len(lens) == 1 and max(lens) <= 3600
            ok &= len({sk.split(".")[0] for sk in b}) == 1
            geo = lambda sk: ".".join(x for x in sk.split(".")[1:] if not x.startswith(("permute", "ex")))  # noqa: E731
            ok &= {geo(sk) for sk in b} in ({"", "rot90.rot90", "transpose.rot90", "transpose.rot90.rot90.rot90"},
                                             {"rot90", "rot90.rot90.rot90", "transpose", "transpose.rot90.rot90"})
            used.add(pos[h2])
    # order: version 7's order with each second half removed and its views appended to the first half
    rebuilt = []
    for b in v7:
        if pos[tuple(b)] in used:
            continue
        m = next((x for x in merged if x[:len(b)] == b), None)
        rebuilt.append(m)
    ok &= rebuilt == merged
    # the lanes that must merge: per output and prompt length, both halves <= 3600
    lanes = {}
    for b in v7:
        lanes.setdefault((b[0].split(".")[0], ntok(eval_ds, b[0])), []).append(b)
    want = sum(1 for (o, L), bs in lanes.items() if L <= 3600 for _ in range(len(bs) // 2))
    ok &= len(halves) == want
    info[task] = (len(v7), len(merged), len(halves), sorted({L for (_, L) in lanes}))
    ok_all &= ok
C.check("rows8_batches: 8 rows only for lanes <= 3600 (A+D / B+C, one output, one length), every view once, "
        "version 7's order with each merged batch at its first half", ok_all, info)
C.check("rows8_batches: > 3600 (aa4ec2a5) keeps version 7's batches; mixed tasks merge only their short lanes",
        info["aa4ec2a5"][2] == 0 and 0 < info["221dfab4"][2] < info["221dfab4"][0] // 2
        and 0 < info["62593bfd"][2] < info["62593bfd"][0] // 2 and info["36a08778"][2] == 4 and info["4a21e3da"][2] == 4)
eval_ds, v7 = views_of("1818057f")
L = ntok(eval_ds, v7[0][0])
m_at, h_at = S8.rows8_batches(v7, eval_ds, NS["formatter"], FAKE["tok"], max_ctx=max(ntok(eval_ds, b[0]) for b in v7))
m_below, h_below = S8.rows8_batches(v7, eval_ds, NS["formatter"], FAKE["tok"],
                                    max_ctx=min(ntok(eval_ds, b[0]) for b in v7) - 1)
C.check("rows8_batches boundary: max_ctx = the lane length merges, one token less keeps 4-row batches",
        len(h_at) == 2 and h_below == {} and m_below == v7, (L, len(h_at)))
_, v7sq = views_of("4a21e3da")
m_sq, _ = S8.rows8_batches(v7sq, NS["eval_ds"], NS["formatter"], FAKE["tok"])
C.check("rows8_batches on a square task (one length for all 16 views) still pairs A+D and B+C",
        m_sq[0] == v7sq[0] + v7sq[5] and m_sq[1] == v7sq[1] + v7sq[4], [len(b) for b in m_sq])


# ------------------------------------------------------------------ turbo-DFS identity, calls, OOM, window
def toks(eval_ds, b):
    return [FAKE["tok"].encode(eval_ds.get(sk, NS["formatter"])["input"]) for sk in b]


def dfs4(mod, model, eval_ds, b):
    return {b[r]: beams for r, beams in mod.inference_turbo_dfs(model, toks(eval_ds, b), NS["max_new_tokens"],
                                                                 NS["max_score"], time.time() + 600)}


ident, calls_ok, branchy, same_window, n_pairs = True, True, 0, True, 0
for task in ("36a08778", "4a21e3da", "221dfab4", "1818057f"):
    eval_ds, v7 = views_of(task)
    merged, halves = S8.rows8_batches(v7, eval_ds, NS["formatter"], FAKE["tok"])
    ref, c4 = {}, {}
    for i, b in enumerate(v7):
        fm = FakeModel()
        r7 = dfs4(S7, fm, eval_ds, b)
        c4[i] = sum(1 for k, *_ in fm.log if k == "decode")
        same_window &= r7 == dfs4(S8, FakeModel(), eval_ds, b)
        ref.update(r7)
        branchy += sum(1 for v in r7.values() if len(v) >= 2)
    got = {}
    for b in merged:
        n1 = halves.get(tuple(b))
        fm = FakeModel()
        if n1 is None:
            got.update(dfs4(S8, fm, eval_ds, b))
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            res = S8.rows8_dfs(fm, toks(eval_ds, b), n1, NS["max_new_tokens"], NS["max_score"], time.time() + 600,
                               time.time() - 100, [False])
        got.update({b[r]: beams for r, beams in res})
        c8 = sum(1 for k, *_ in fm.log if k == "decode")
        i, j = v7.index(b[:n1]), v7.index(b[n1:])
        calls_ok &= max(c4[i], c4[j]) <= c8 <= c4[i] + c4[j] and all(n == 8 for _, n, _ in fm.log)
        n_pairs += 1
    ident &= got == ref
C.check("turbo-DFS 2x8 == 4x4: the same candidates and scores for every view (deterministic fake model)",
        ident and branchy > 20, f"{branchy} views with >= 2 beams")
C.check("merged calls between max and sum of the two halves', every call 8 rows", calls_ok and n_pairs >= 10, n_pairs)
C.check("patched inference_turbo_dfs with its default window == version 7's", same_window)

eval_ds, v7 = views_of("36a08778")
merged, halves = S8.rows8_batches(v7, eval_ds, NS["formatter"], FAKE["tok"])
b = next(x for x in merged if tuple(x) in halves)
n1 = halves[tuple(b)]
ref = {**dfs4(S7, FakeModel(), eval_ds, b[:n1]), **dfs4(S7, FakeModel(), eval_ds, b[n1:])}


def oom_at(kind, nth):
    seen = {"n": 0}

    def fail(k, n, m):
        if n > 4 and (kind is None or k == kind):
            seen["n"] += 1
            if seen["n"] == nth:
                raise torch.cuda.OutOfMemoryError("fake CUDA out of memory")
    return fail


for name, kind, nth in (("prefill", "prefill", 1), ("mid-DFS (6th 8-row call)", None, 6)):
    fm, oom = FakeModel(), [False]
    fm.fail = oom_at(kind, nth)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = S8.rows8_dfs(fm, toks(eval_ds, b), n1, NS["max_new_tokens"], NS["max_score"], time.time() + 600,
                           time.time() - 100, oom)
    C.check(f"OOM split at the {name}: the two 4-row halves give the 4x4 result, oom flag set, logged",
            {b[r]: v for r, v in res} == ref and oom == [True] and "rows8: CUDA OOM on 8 rows" in buf.getvalue()
            and [n for k, n, _ in fm.log if k == "prefill"][-2:] == [4, 4])
fm = FakeModel()
with contextlib.redirect_stdout(io.StringIO()):
    res = S8.rows8_dfs(fm, toks(eval_ds, b), n1, NS["max_new_tokens"], NS["max_score"], time.time() + 600,
                       time.time() - 100, [True])
C.check("after an OOM in the task (oom[0]): no 8-row call is tried, halves only, same result",
        {b[r]: v for r, v in res} == ref and all(n == 4 for _, n, _ in fm.log))
win, real = [], S8.inference_turbo_dfs
S8.inference_turbo_dfs = lambda model, tokens, mnt, ms, end_time, window=540: win.append((len(tokens), window)) or []
try:
    with contextlib.redirect_stdout(io.StringIO()):
        t8 = toks(eval_ds, b)
        for spend in (100, 1000, 1500):
            S8.rows8_dfs(None, t8, n1, 1, 1.0, time.time() + 600, time.time() - spend, [False])
        S8.rows8_dfs(None, t8, n1, 1, 1.0, time.time() + 600, time.time() - 1500, [True])
finally:
    S8.inference_turbo_dfs = real
exp = [(8, 1080), (8, 740), (8, 240), (4, 240), (4, 240)]
C.check("window rule: min(135 s x 8 rows, 1740 s - task clock); after an OOM min(540, 1740 - clock) per half",
        [n for n, _ in win] == [n for n, _ in exp] and all(abs(w - e) < 2 for (_, w), (_, e) in zip(win, exp)), win)


# ------------------------------------------------------------------ worker(): ROWS8 vs version 7, fallbacks
def run_worker(mod, tasks, model, tag, patch=None):
    out = os.path.join(TD, "dumps_" + tag)
    shutil.rmtree(out, ignore_errors=True)
    FAKE["model"] = model
    q = queue.Queue()
    for t in tasks:
        q.put(t)
    q.put(None)
    buf, err = io.StringIO(), None
    old = {}
    for k, v in (patch or {}).items():
        old[k] = getattr(mod, k)
        setattr(mod, k, v)
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            mod.worker(0, q, time.time() + 3600, {"out_dir": out})
    except Exception as e:
        err = e
    finally:
        for k, v in old.items():
            setattr(mod, k, v)
    files = {f: rb(os.path.join(out, f)) for f in sorted(os.listdir(out))} if os.path.isdir(out) else {}
    return files, buf.getvalue(), err


WT = ["36a08778", "4a21e3da", "221dfab4", "aa4ec2a5"]
d7, log7, e7 = run_worker(S7, WT, FakeModel(), "v7")
d8, log8, e8 = run_worker(S8, WT, FakeModel(), "r8")
n8 = log8.count("rows8: 8 rows")
C.check("worker(): ROWS8 dumps == version 7 dumps, byte for byte (4 eval2 tasks)", e7 is None and e8 is None and
        len(d7) > 40 and d7 == d8, (len(d7), len(d8), repr(e7), repr(e8)))
C.check("worker(): ROWS8 decoded merged 8-row batches (logged) and no fallback ran", n8 >= 10 and "rows8 failed" not in log8
        and "rows8 batching failed" not in log8, n8)
_ = [pickle.load(bz2.BZ2File(io.BytesIO(v))) for v in d8.values()]  # every dump loads


def fail_8row(nth):
    seen = {"n": 0}

    def fail(k, n, m):
        if n == 8 and k == "prefill":
            seen["n"] += 1
            if seen["n"] == nth:
                raise RuntimeError("fake failure in an 8-row batch")
    return fail


for nth, what in ((1, "the first merged batch"), (2, "a later merged batch")):
    fm = FakeModel()
    fm.fail = fail_8row(nth)
    df, lg, ef = run_worker(S8, WT, fm, f"fb{nth}")
    after = lg.split("rows8 failed for puzzle", 1)
    redo = after[1].split("finished", 1)[0].count("decoding") if len(after) > 1 else -1
    C.check(f"per-task fallback after a failure in {what}: same dumps as version 7, the rest on version 7 batches",
            ef is None and df == d7 and "rows8 failed for puzzle 36a08778" in lg and redo == (8 if nth == 1 else 6)
            and lg.count("rows8 failed") == 1, (repr(ef), redo))
df, lg, ef = run_worker(S8, WT, FakeModel(), "fbb",
                        patch={"rows8_batches": lambda *a, **k: (_ for _ in ()).throw(ValueError("fake"))})
C.check("rows8_batches failure: version 7 batches for that task, same dumps", ef is None and df == d7
        and lg.count("rows8 batching failed") == len(WT), repr(ef))


def always(k, n, m):
    raise RuntimeError("fails everywhere")


fa7, fa8 = FakeModel(), FakeModel()
fa7.fail = fa8.fail = always
_, _, x7 = run_worker(S7, ["36a08778"], fa7, "all7")
_, lg, x8 = run_worker(S8, ["36a08778"], fa8, "all8")
C.check("a failure on the version 7 path too still raises, as in version 7 (after one fallback attempt)",
        isinstance(x7, RuntimeError) and isinstance(x8, RuntimeError) and "rows8 failed for puzzle 36a08778" in lg)

# ------------------------------------------------------------------ the bench on the fake model + its readout
FAKE["model"] = FakeModel(sleep=0.002)
OUT = os.path.join(TD, "bench_out")
lg = BR.Log(OUT, 0)
with contextlib.redirect_stdout(io.StringIO()):
    BR.run_rank(0, [("1818057f", "AB", None), ("221dfab4", "BA", None)], time.time() + 900, lg, C.CH, "", S8)
lg.f.close()
recs = RO.load(OUT)
kinds = {}
for r in recs:
    kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
buf = []
res = RO.readout(recs, out=buf.append)
bb = [r for r in recs if r["kind"] == "batch"]
by = {(r["task"], r["arm"], r["idx"]): r for r in bb}
pairs_ok = all(r["calls"] <= sum(by[(r["task"], "4x4", i)]["calls"] for i in r["pair"]) for r in bb
               if r["arm"] == "2x8" and r["merged"])
C.check("bench run_rank (CPU, fake model): records of every kind, both tasks and arms complete, 0 errors",
        kinds.get("error", 0) == 0 and kinds.get("task") == 2 and kinds.get("arm") == 4 and kinds.get("warmup") == 1
        and kinds.get("done") == 1 and all(r["complete"] for r in recs if r["kind"] == "arm"), kinds)
C.check("bench: 4x4 arm = version 7's batches (4 rows each), 2x8 arm merged where rows8_batches merges",
        all(r["rows"] == 4 for r in bb if r["arm"] == "4x4") and any(r["rows"] == 8 for r in bb if r["arm"] == "2x8")
        and any(r["rows"] == 4 for r in bb if r["arm"] == "2x8" and r["task"] == "221dfab4"))
C.check("readout reads the bench records: top-2 identical on every output, 0 OOM / errors, merged calls <= halves'",
        res["top2"] == 1.0 and res["oom"] == 0 and res["errors"] == 0 and pairs_ok and res["ratio"] is not None
        and res["ratio"] < 1.0 and any("tasks with both arms complete" in l or "both arms complete 2" in l for l in buf),
        {k: res[k] for k in ("ratio", "c8c4", "top2", "fails")})
C.check("readout: 2 tasks is insufficient data (FAIL, drop), as the gate requires >= 6", res["verdict"] == "FAIL" and
        any(f.startswith("data:") for f in res["fails"]) and res["booking"] == "drop rows8")
st = subprocess.run([sys.executable, BENCH + "/rows8_readout.py", "--selftest"], capture_output=True, text=True)
C.check("rows8_readout.py --selftest", st.returncode == 0 and "SELFTEST ALL PASS" in st.stdout, st.stdout[-300:])
shutil.rmtree(TD, ignore_errors=True)
print("RESULT", "ALL PASS" if not C.FAILS else f"FAILED: {C.FAILS}")
sys.exit(1 if C.FAILS else 0)
