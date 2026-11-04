"""(i) step 1b of TRACK R: the merged-LoRA arms of the R2 bench (kaggle_bench/bench_rows8.py). CPU only, nothing pushed.
A fake model with PEFT-shaped LoRA layers (lora_A / lora_B ModuleDicts, a lora_embedding_A / B pair, scaling, merged,
disable_adapters) whose forward follows unsloth's get_lora_parameters (the LoRA term unless disable_adapters or
merged, a plain layer has neither), and two adversarial forwards: one that adds the LoRA term whenever lora_A exists
(ignores the flags, as a fast kernel might) and one that keeps its own references to the LoRA layers (ignores the
module tree).
  * Merger / merge_check / restore_checked, float32 and bf16: the merged, swapped model equals the unmerged one, the
    check is OK, the restore is bit for bit with every LoRA layer back; the flag-ignoring forward still matches (the
    swap leaves no LoRA layer in the tree); the stale-reference forward double-counts and is a MERGE_MISMATCH; a
    flag-only bypass (merged / disable_adapters, no swap) is caught under the flag-ignoring forward; a module the
    trainer replaced is found again by name; a corrupted copy is RestoreError after 2 attempts; a merge that dies
    half way is restored exactly; tied base weights are refused;
  * setup_merger: the host RAM rule (MemAvailable, the cgroup limit when lower, the margin, the workers still to come),
    the exact copy size (one buffer, 64-byte aligned views);
  * run_rank on the ROWS8 arc_solver.py (stubs as test_rows8.py): MAB and ABM tasks give pin / merge_check / restore
    records, 4x4m with the same batches and the same calls as 4x4, kgmon top-2 identical, drift 0, 0 errors, the
    base weights bit for bit afterwards; a MERGE_MISMATCH task, a budget skip, a refused pin and --merged 0 leave the
    G-R arms complete; the G-R readout ignores the merged records; readout_merged reads them.
Prints RESULT ALL PASS or RESULT FAILED: [...].  Run: python v8_tests/test_rows8_merged.py
"""
import contextlib, copy, io, math, os, random, re, shutil, sys, tempfile, time, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v8_common as C  # noqa: E402

import torch  # noqa: E402

BENCH = C.ROOT + "/work_2026-10-27/forge/nvarc-stage/kaggle_bench"
TD = tempfile.mkdtemp(prefix="rows8m_test_")
sys.path.insert(0, BENCH)
import build_kernel as BK  # noqa: E402

KIT = os.path.join(TD, "kit")
os.makedirs(KIT)
for name, s in BK.rows8_build().items():  # cells 3-5 of a scratch ROWS8=1 build (hybrid_nb/ is not touched)
    open(os.path.join(KIT, name), "w", encoding="utf-8").write(s)


# ------------------------------------------------------------------ stubs, fake tokenizer (as test_rows8.py)
class FakeTok:
    MAP = {"<|im_start|>": 14, "<|im_end|>": 15, "user": 11, "assistant": 12, "\n": 10}
    INV = {v: k for k, v in MAP.items()}
    RX = re.compile(r"<\|im_start\|>|<\|im_end\|>|user|assistant|\n|\d")

    def encode(self, text):
        return [int(t) if t.isdigit() else self.MAP[t] for t in self.RX.findall(text)]

    def decode(self, ids):
        return "".join(str(i) if i < 10 else self.INV.get(i, "") for i in ids)


FAKE = {"tok": FakeTok()}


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
sys.path.insert(0, KIT)
import arc_solver as S  # noqa: E402
import bench_rows8 as BR  # noqa: E402
import rows8_readout as RO  # noqa: E402


# ------------------------------------------------------------------ PEFT-shaped LoRA layers, unsloth-style forward
class LoraLinear(torch.nn.Module):
    def __init__(self, base, r, gen):
        super().__init__()
        self.base_layer = base
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(base.in_features, r, bias=False)})
        self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(r, base.out_features, bias=False)})
        with torch.no_grad():  # a trained adapter: B is not zero
            for p in (self.lora_A["default"].weight, self.lora_B["default"].weight):
                p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float64) * 0.5)
        self.scaling, self.active_adapters = {"default": 32 / math.sqrt(256)}, ["default"]
        self.merged, self.disable_adapters, self.fan_in_fan_out = False, False, False
        self.use_dora, self.lora_bias = {"default": False}, {"default": False}


class LoraEmbedding(torch.nn.Module):
    def __init__(self, base, r, gen):
        super().__init__()
        self.base_layer = base
        n, d = base.weight.shape
        self.lora_embedding_A = torch.nn.ParameterDict(
            {"default": torch.nn.Parameter(torch.randn(r, n, generator=gen, dtype=torch.float64) * 0.5)})
        self.lora_embedding_B = torch.nn.ParameterDict(
            {"default": torch.nn.Parameter(torch.randn(d, r, generator=gen, dtype=torch.float64) * 0.5)})
        self.scaling, self.active_adapters = {"default": 2.0}, ["default"]
        self.merged, self.disable_adapters, self.fan_in_fan_out = False, False, False
        self.use_dora, self.lora_bias = {"default": False}, {"default": False}


def lora_on(proj, mode):
    """unsloth's get_lora_parameters: no LoRA term when disable_adapters (default True: a plain layer) or merged."""
    if mode == "ignore_flags":
        return hasattr(proj, "lora_A") or hasattr(proj, "lora_embedding_A")
    return not (getattr(proj, "disable_adapters", True) or proj.merged)


def lin(proj, X, mode):
    base = getattr(proj, "base_layer", proj)
    out = X.to(base.weight.dtype) @ base.weight.t()
    if lora_on(proj, mode):
        a = proj.active_adapters[0]
        A, B = proj.lora_A[a].weight, proj.lora_B[a].weight
        out = out + proj.scaling[a] * (X.to(A.dtype) @ A.t()) @ B.t()
    return out


def emb(proj, ids, mode):
    base = getattr(proj, "base_layer", proj)
    out = torch.nn.functional.embedding(ids, base.weight)
    if lora_on(proj, mode):
        a = proj.active_adapters[0]
        out = out + proj.scaling[a] * torch.nn.functional.embedding(ids, proj.lora_embedding_A[a].t()) @ \
            proj.lora_embedding_B[a].t()
    return out


def g_logits(h, k):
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


class LoraModel(torch.nn.Module):
    """test_rows8's fake model (logits of a row depend only on its own tokens) plus a weight-dependent bias: two LoRA
    linears on 8 features of the row state and a LoRA embedding of the current token, through a plain head, rounded
    to 1/64 so that merged and unmerged float64 math gives the same float32 logits. mode: "unsloth" (respects the
    flags), "ignore_flags", or "cached" (its own references to the LoRA layers, fixed at construction)."""

    def __init__(self, mode="unsloth", dtype=torch.float64, seed=0, sleep=0.0, rnd=True):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        mk = lambda i, o: torch.nn.Linear(i, o, bias=False).to(dtype)  # noqa: E731
        self.blocks = torch.nn.ModuleDict({"q_proj": LoraLinear(mk(8, 8), 4, g), "down_proj": LoraLinear(mk(8, 8), 4, g)})
        self.embed = LoraEmbedding(torch.nn.Embedding(16, 8).to(dtype), 4, g)
        self.head = mk(8, 16)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float64).to(p.dtype) * 0.5)
        self.to(dtype)
        self.mode, self.sleep, self.rnd, self.device = mode, sleep, rnd, torch.device("cpu")
        self.cached = [self.blocks["q_proj"], self.blocks["down_proj"], self.embed] if mode == "cached" else None

    def layer(self, i):
        if self.cached is not None:
            return self.cached[i]
        return (self.blocks["q_proj"], self.blocks["down_proj"], self.embed)[i]

    def bias(self, states, toks):
        m = "ignore_flags" if self.mode == "ignore_flags" else "unsloth"
        F = torch.tensor([[((h >> (5 * j)) & 31) / 31 - 0.5 for j in range(8)] for h, _ in states], dtype=torch.float64)
        y = torch.tanh(lin(self.layer(0), F, m))
        y = lin(self.layer(1), y, m) + emb(self.layer(2), torch.tensor(toks, dtype=torch.long), m)
        b = (y.to(self.head.weight.dtype) @ self.head.weight.t()).double()
        return (torch.round(b * 64) / 64 if self.rnd else b).float()

    def forward(self, input_ids=None, position_ids=None, past_key_values=None, return_dict=True, use_cache=True):
        n, L = input_ids.shape
        kind = "decode" if past_key_values is not None else ("prefill" if use_cache else "score")
        if self.sleep:
            time.sleep(self.sleep)
        ids = input_ids.tolist()
        if kind == "decode":
            states = [step(s, row[0]) for s, row in zip(past_key_values.states, ids)]
            lg = torch.tensor([[g_logits(*s)] for s in states]) + self.bias(states, [r[0] for r in ids]).unsqueeze(1)
            return types.SimpleNamespace(logits=lg, past_key_values=FakeCache(states))
        states, out = [], []
        for row in ids:
            s, rowl, sts = (0, 0), [], []
            last12 = max([i for i, t in enumerate(row) if t == 12] or [0])
            for i, t in enumerate(row):
                s = step(s, t)
                if kind == "score":
                    sts.append(s)
                    rowl.append(g_logits(*s) if i >= last12 else [0.0] * 16)
            states.append(s)
            if kind == "score":
                out.append(torch.tensor(rowl) + self.bias(sts, row) * torch.tensor(
                    [[float(i >= last12)] for i in range(len(row))]))
            else:
                out.append(torch.tensor([g_logits(*s)]) + self.bias([s], [row[-1]]))
        return types.SimpleNamespace(logits=torch.stack(out), past_key_values=FakeCache(states))


def snapshot(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


class Sink:
    def __init__(self):
        self.recs = []

    def write(self, kind, **rec):
        self.recs.append(dict(kind=kind, **rec))

    def error(self, task, arm, where, e):
        self.write("error", task=task, arm=arm, where=where, error=repr(e))

    def of(self, kind):
        return [r for r in self.recs if r["kind"] == kind]


MEM = dict(mem_total_mb=192000, mem_avail_mb=180000, cg_limit_mb=None, cg_avail_mb=None)
REAL_MEMINFO = BR.meminfo
BR.meminfo = lambda: dict(MEM)  # no /proc/meminfo on this laptop
TOKS = [[14, 11, 10, 1, 2, 10, 3, 4, 15, 14, 12, 10], [14, 11, 10, 5, 6, 10, 7, 8, 15, 14, 12, 10],
        [14, 11, 10, 9, 0, 10, 1, 3, 15, 14, 12, 10], [14, 11, 10, 2, 2, 10, 4, 4, 15, 14, 12, 10]]


def run_check(model, mg=None):
    lg = Sink()
    mg = mg or BR.setup_merger(0, 1, model, lg, None)
    ok = BR.merge_check(mg, {"model": model}, S, TOKS, lg, "t", "first")
    return mg, ok, lg


# ------------------------------------------------------------------ Merger, merge_check, restore
for dtype, tol in ((torch.float64, 1e-12), (torch.float32, 1e-5), (torch.bfloat16, None)):
    model = LoraModel(dtype=dtype, rnd=False)
    ref = snapshot(model)
    before = BR.probe(model, S, TOKS, 4)
    mg, ok, lg = run_check(model)
    pin, chk = lg.of("pin")[0], lg.of("merge_check")[0]
    after = BR.probe(model, S, TOKS, 4, before)
    d = max(float((a - b).abs().max()) for a, b in zip(after["rows"], before["rows"]))
    tree_plain = not BR.lora_sites(model) and mg.swapped and mg.dirty
    C.check(f"{dtype}: pin ok, 3 LoRA layers (2 linear + 1 embedding), one exact buffer of 64-byte aligned copies, "
            "pageable on CPU", pin["ok"] and pin["sites"] == 3 and mg.pinned is False
            and mg.buf.numel() == sum(-(-w.numel() * w.element_size() // 64) * 64 for w in mg.weights())
            and all(torch.equal(c, ref[n + ".base_layer.weight"]) for c, n in zip(mg.copy, mg.names)),
            {k: pin.get(k) for k in ("ok", "sites", "copy_mb", "pinned", "why")})
    C.check(f"{dtype}: merge_check OK, model left merged with no LoRA layer in the tree, merged == unmerged "
            + ("within bf16 tolerance" if tol is None else f"within {tol}"),
            ok and chk["verdict"] == "OK" and chk["agree"] >= 0.99 and tree_plain and chk["pre_drift"] == 0
            and chk["pre_bad"] == 0 and (d <= tol if tol else chk["rel_first"] < 0.2 and chk["rel_decode"] < 0.2)
            and chk["eff_first"] > 0.01,
            {k: chk[k] for k in ("agree", "agree_strict", "rel_first", "rel_decode", "logit_max_d", "logit_mean_d",
                                 "first_max_d", "eff_first", "bu_agree")} | {"d": d})
    BR.restore_checked(mg, lg, "t", "first")
    rs = lg.of("restore")[0]
    C.check(f"{dtype}: restore bit for bit, every LoRA layer back in place, forward identical to before the merge",
            rs["drift"] == 0 and rs["n_bad"] == 0 and rs["placed"] and rs["n_tensors"] == 3 and same(snapshot(model), ref)
            and not mg.dirty and not mg.swapped and len(BR.lora_sites(model)) == 3
            and all(torch.equal(a, b) for a, b in zip(BR.probe(model, S, TOKS, 4)["rows"], before["rows"])), rs)

# the bypass: a forward that ignores merged / disable_adapters still sees no LoRA term after the swap
model = LoraModel(mode="ignore_flags", rnd=False)
before = BR.probe(model, S, TOKS, 4)
mg, ok, lg = run_check(model)
after = BR.probe(model, S, TOKS, 4, before)
C.check("flag-ignoring forward: merge + swap == unmerged (the swap leaves no lora_A in the tree), check OK",
        ok and max(float((a - b).abs().max()) for a, b in zip(after["rows"], before["rows"])) < 1e-12,
        lg.of("merge_check")[0]["rel_first"])
BR.restore_checked(mg, lg, "t", "first")


class FlagMerger(BR.Merger):
    """The bypass the task warns about: fold, then decode with the adapter merely flagged off (no swap)."""

    def swap(self, out):
        for _, _, child, _ in self.sites:
            child.disable_adapters = out
        self.swapped = out


for mode, want in (("unsloth", True), ("ignore_flags", False)):
    model = LoraModel(mode=mode, rnd=False)
    ref = snapshot(model)
    lg = Sink()
    fm = FlagMerger(model)
    fm.pin()
    ok = BR.merge_check(fm, {"model": model}, S, TOKS, lg, "t", "first")
    chk = lg.of("merge_check")[0]
    fm.restore()
    fm.swap(False)
    C.check(f"flag-only bypass under the {mode} forward: check {'OK' if want else 'MERGE_MISMATCH'}"
            + ("" if want else " (B == U, so the adapter effect is 0: nothing to verify against)"),
            ok is want and chk["verdict"] == ("OK" if want else "MERGE_MISMATCH") and same(snapshot(model), ref),
            {k: chk[k] for k in ("agree", "rel_first", "eff_first")})

# a forward with its own references to the LoRA layers double-counts after the fold: MERGE_MISMATCH
model = LoraModel(mode="cached", rnd=False)
ref = snapshot(model)
mg, ok, lg = run_check(model)
chk = lg.of("merge_check")[0]
BR.restore_checked(mg, lg, "t", "first")
C.check("stale-reference forward: the swap changes nothing (B == U) and the fold counts the adapter twice: "
        "MERGE_MISMATCH, restore exact", not ok and chk["verdict"] == "MERGE_MISMATCH" and chk["eff_first"] == 0
        and chk["rel_first"] > 0.5 and same(snapshot(model), ref) and lg.of("restore")[0]["drift"] == 0,
        {k: chk[k] for k in ("agree", "rel_first", "rel_decode", "eff_first")})

# a LoRA layer object replaced after pin (same name, same weights): refresh() finds it, the old object is untouched
model = LoraModel(rnd=False)
lg = Sink()
mg = BR.setup_merger(0, 1, model, lg, None)
old = model.blocks["q_proj"]
model.blocks["q_proj"] = copy.deepcopy(old)
old_w = old.base_layer.weight.detach().clone()
ok = BR.merge_check(mg, {"model": model}, S, TOKS, lg, "t", "last")
BR.restore_checked(mg, lg, "t", "last")
C.check("a LoRA layer replaced after pin is found again by name: check OK, restore placed, old object untouched",
        ok and lg.of("restore")[0]["placed"] and lg.of("restore")[0]["drift"] == 0 and model.blocks["q_proj"] is not old
        and torch.equal(old.base_layer.weight, old_w)
        and next(c for _, _, c, n in mg.sites if n == "blocks.q_proj") is model.blocks["q_proj"])
model.blocks["extra"] = LoraLinear(torch.nn.Linear(8, 8, bias=False).double(), 2, torch.Generator().manual_seed(5))
try:
    mg.refresh()
    refused = False
except AssertionError:
    refused = True
C.check("refresh() refuses a model whose LoRA layers changed since the copy", refused)

# a copy that no longer matches the base: COPY_MISMATCH, nothing merged, no more merges on this rank
model = LoraModel(rnd=False)
ref = snapshot(model)
lg = Sink()
mg = BR.setup_merger(0, 1, model, lg, None)
mg.copy[1].view(-1)[0] += 1.0
ok = BR.merge_check(mg, {"model": model}, S, TOKS, lg, "t", "first")
BR.restore_checked(mg, lg, "t", "first")
chk = lg.of("merge_check")[0]
C.check("a CPU copy that differs from the base before the merge: COPY_MISMATCH, no fold, no restore, rank stops merging",
        not ok and chk["verdict"] == "COPY_MISMATCH" and chk["pre_bad"] == 1 and mg.copy_bad and not mg.dirty
        and not lg.of("restore") and same(snapshot(model), ref) and len(BR.lora_sites(model)) == 3, chk)

# a restore that does not come back bit for bit: RestoreError after 2 attempts, the rank is marked broken
model = LoraModel(rnd=False)
mg, ok, lg = run_check(model)
mg.drift = lambda: (1.0, [["blocks.q_proj", 1.0]])
try:
    BR.restore_checked(mg, lg, "t", "first")
    raised = False
except BR.RestoreError:
    raised = True
C.check("a restore that is not bit for bit: 2 restore records with n_bad 1, RestoreError, rank broken",
        raised and mg.broken and [r["n_bad"] for r in lg.of("restore")] == [1, 1] and lg.of("restore")[0]["drift"] == 1.0)

# a fold that dies half way: the weights it already changed come back exactly
model = LoraModel(rnd=False)
ref = snapshot(model)
lg = Sink()
mg = BR.setup_merger(0, 1, model, lg, None)
real_addmm, calls = torch.addmm, [0]


def dying_addmm(*a, **k):
    calls[0] += 1
    if calls[0] == 2:
        raise RuntimeError("CUDA out of memory (simulated)")
    return real_addmm(*a, **k)


torch.addmm = dying_addmm
try:
    BR.merge_check(mg, {"model": model}, S, TOKS, lg, "t", "first")
    died = False
except RuntimeError:
    died = True
finally:
    torch.addmm = real_addmm
changed = not same(snapshot(model), ref)
BR.restore_checked(mg, lg, "t", "first")
C.check("a fold that dies after the first layer: weights changed, then restored bit for bit, layers in place",
        died and changed and mg.dirty is False and same(snapshot(model), ref) and lg.of("restore")[0]["placed"])

# tied base weights are refused (no merged arms), not merged twice
model = LoraModel(rnd=False)
model.blocks["down_proj"].base_layer.weight = model.blocks["q_proj"].base_layer.weight
lg = Sink()
C.check("a base weight shared by two LoRA layers: setup_merger refuses (pin ok false, why says so)",
        BR.setup_merger(0, 1, model, lg, None) is None and not lg.of("pin")[0]["ok"]
        and "shared" in lg.of("pin")[0]["why"], lg.of("pin")[0].get("why"))

# ------------------------------------------------------------------ setup_merger: the host RAM rule, meminfo()
model = torch.nn.ModuleDict({"a": LoraLinear(torch.nn.Linear(1024, 1024, bias=False).double(), 2,
                                             torch.Generator().manual_seed(3))})
nb = BR.Merger(model).nbytes
mib = nb // 2 ** 20
mk = os.path.join(TD, "mk_")


def pin_with(mem, n_ranks=4, rank=0, done=()):
    for r in range(n_ranks):
        if os.path.exists(f"{mk}pin{r}"):
            os.remove(f"{mk}pin{r}")
    for r in done:
        open(f"{mk}pin{r}", "w").write("Ok")
    BR.meminfo = lambda: dict(mem)
    lg = Sink()
    mg = BR.setup_merger(rank, n_ranks, model, lg, mk)
    BR.meminfo = lambda: dict(MEM)
    return mg, lg.of("pin")[0], os.path.exists(f"{mk}pin{rank}")


old_margin = BR.RAM_MARGIN
BR.RAM_MARGIN = 10 * 2 ** 20  # a 10 MiB margin at this size
cases = [("RAM for 4 copies + margin", dict(MEM, mem_total_mb=10, mem_avail_mb=4 * mib + 10), (), True, None),
         ("1 MiB short", dict(MEM, mem_total_mb=10, mem_avail_mb=4 * mib + 9), (), False, "host RAM"),
         ("the cgroup limit leaves less than MemAvailable", dict(MEM, mem_total_mb=10, mem_avail_mb=1000,
                                                                 cg_limit_mb=1000, cg_avail_mb=4 * mib + 9), (), False,
          "host RAM"),
         ("15% of the RAM is the margin when larger", dict(MEM, mem_total_mb=1000, mem_avail_mb=4 * mib + 149), (),
          False, "host RAM"),
         ("3 workers pinned already: only this copy counts", dict(MEM, mem_total_mb=10, mem_avail_mb=mib + 10),
          (1, 2, 3), True, None),
         ("none pinned yet, the same RAM: refused", dict(MEM, mem_total_mb=10, mem_avail_mb=mib + 10), (), False,
          "4 workers"),
         ("/proc/meminfo unreadable", dict(MEM, mem_total_mb=None, mem_avail_mb=None), (), False, "unreadable")]
for name, mem, done, want, why in cases:
    mg, rec, marker = pin_with(mem, done=done)
    C.check(f"setup_merger ({mib} MiB copy): {name} -> {'pin' if want else 'no merged arms'}, marker left",
            (mg is not None) is want and rec["ok"] is want and marker and (why is None or why in rec.get("why", ""))
            and rec["copy_mb"] == mib, {k: rec.get(k) for k in ("ok", "why", "need_mb", "avail_mb", "margin_mb")})
BR.RAM_MARGIN = old_margin
CG = os.path.join(TD, "cg")
os.makedirs(CG)


def cg_files(**files):
    for f in os.listdir(CG):
        os.remove(os.path.join(CG, f))
    for k, v in files.items():
        open(os.path.join(CG, k), "w").write(v)


V2 = (os.path.join(CG, "v2max"), os.path.join(CG, "v2cur"), os.path.join(CG, "v2stat"), "inactive_file")
V1 = (os.path.join(CG, "v1lim"), os.path.join(CG, "v1use"), os.path.join(CG, "v1stat"), "total_inactive_file")
saved = BR.CGROUPS
BR.CGROUPS = (V2, V1)
got = []
for files in (dict(v2max="8589934592\n", v2cur="4294967296\n", v2stat="anon 1\ninactive_file 1073741824\nfile 9\n"),
              dict(v2max="max\n", v2cur="1\n", v2stat="inactive_file 1\n", v1lim="1048576\n", v1use="1\n", v1stat=""),
              dict(v1lim="4294967296\n", v1use="3221225472\n", v1stat="total_inactive_file 536870912\n"),
              dict(v1lim="9223372036854771712\n", v1use="1\n", v1stat=""), dict()):
    cg_files(**files)
    m = REAL_MEMINFO()
    got.append((m["cg_limit_mb"], m["cg_avail_mb"]))
BR.CGROUPS = saved
C.check("meminfo(): cgroup v2 limit / usage / inactive_file, v2 'max' = no limit, v1 limit, v1 'unlimited', none",
        got == [(8192, 5120), (None, None), (4096, 1536), (None, None), (None, None)]
        and set(REAL_MEMINFO()) == {"mem_total_mb", "mem_avail_mb", "cg_limit_mb", "cg_avail_mb"}, got)


# ------------------------------------------------------------------ run_rank with merged arms on the ROWS8 solver
def bench(tasks, model, deadline_s=900, merged=True):
    FAKE["model"] = model
    out = tempfile.mkdtemp(dir=TD)
    lg = BR.Log(out, 0)
    with contextlib.redirect_stdout(io.StringIO()):
        BR.run_rank(0, tasks, time.time() + deadline_s, lg, C.CH, "", S, 1, merged, os.path.join(out, "mk_"))
    lg.f.close()
    return RO.load(out)


EST = {"train": 1.0, "dfs": 5.0, "sc": 1.0, "n": 1, "nout": 1}
model = LoraModel(sleep=0.001)
ref = snapshot(model)
recs = bench([("1818057f", "MAB", None, EST), ("221dfab4", "ABM", None, EST)], model)
K = lambda k: [r for r in recs if r["kind"] == k]  # noqa: E731
bt = K("batch")
arms = {(r["task"], r["arm"]): r for r in K("arm")}


def batch_sig(task, arm):
    return [(tuple(b["subkeys"]), b["rows"], b["calls"]) for b in bt if b["task"] == task and b["arm"] == arm]


C.check("run_rank MAB / ABM: pin ok, 2 merge_checks OK, 2 restores bit for bit and placed, 0 errors, 0 skips",
        len(K("pin")) == 1 and K("pin")[0]["ok"] and [c["verdict"] for c in K("merge_check")] == ["OK", "OK"]
        and [(r["drift"], r["n_bad"], r["placed"]) for r in K("restore")] == [(0.0, 0, True)] * 2 and not K("error")
        and not K("skip"), [r for r in recs if r["kind"] in ("error", "skip")][:3])
C.check("run_rank: every arm complete (4x4, 2x8, 4x4m, 2x8m) on both tasks, merged block first in MAB, last in ABM",
        all(arms.get((t, a), {}).get("complete") for t in ("1818057f", "221dfab4") for a in ("4x4", "2x8", "4x4m", "2x8m"))
        and arms[("1818057f", "4x4m")]["mpos"] == "first" and arms[("221dfab4", "4x4m")]["mpos"] == "last"
        and min(b["t"] for b in bt if b["task"] == "1818057f" and b["arm"] == "4x4m")
        < min(b["t"] for b in bt if b["task"] == "1818057f" and b["arm"] in ("4x4", "2x8"))
        and min(b["t"] for b in bt if b["task"] == "221dfab4" and b["arm"] == "4x4m")
        > max(b["t"] for b in bt if b["task"] == "221dfab4" and b["arm"] in ("4x4", "2x8")),
        sorted(arms))
C.check("run_rank: 4x4m = the 4x4 batches with the same calls, 2x8m = the 2x8 batches with the same calls",
        all(batch_sig(t, "4x4m") == batch_sig(t, "4x4") and batch_sig(t, "2x8m") == batch_sig(t, "2x8")
            and batch_sig(t, "4x4") for t in ("1818057f", "221dfab4")))
outs = {(r["task"], r["out"], r["arm"]): r for r in K("output")}
C.check("run_rank: kgmon top-2 of 4x4m and 2x8m == 4x4 on every output, all scored",
        all(outs[(t, o, a)]["top2"] == outs[(t, o, "4x4")]["top2"] and outs[(t, o, a)]["scored"]
            for (t, o, arm) in outs if arm == "4x4" for a in ("4x4m", "2x8m")) and len(outs) >= 8, len(outs))
C.check("run_rank: the base weights and LoRA layers after the run == before, bit for bit", same(snapshot(model), ref)
        and len(BR.lora_sites(model)) == 3)
buf = []
gr = RO.readout(recs, out=buf.append)
C.check("G-R readout ignores the merged records: 0 errors, top-2 identical (data FAIL with 2 tasks only)",
        gr["errors"] == 0 and gr["top2"] == 1.0 and gr["oom"] == 0, {k: gr[k] for k in ("fails", "top2")})
mbuf = []
mr = RO.readout_merged(recs, out=mbuf.append)
mfail = {f.split()[0].rstrip(":") for f in mr["fails"]}
C.check("readout_merged reads them: 2 tasks counted, top-2 1.0, drift 0, 0 MERGE_MISMATCH, 0 errors (only data / M-1 "
        "may fail on a CPU fake)", mr["tasks"] == 2 and mr["top2"] == 1.0 and mr["drift"] == 0 and mr["mismatch"] == 0
        and mr["errors"] == 0 and mfail <= {"data", "M-1"}, mr["fails"])

# a stale-reference model: MERGE_MISMATCH, no merged arm, G-R arms complete, weights restored
model = LoraModel(mode="cached", sleep=0.001)
ref = snapshot(model)
recs = bench([("1818057f", "MAB", None, EST)], model)
K = lambda k: [r for r in recs if r["kind"] == k]  # noqa: E731
C.check("run_rank, stale-reference model: MERGE_MISMATCH, no 4x4m batch, both G-R arms complete, restore exact",
        [c["verdict"] for c in K("merge_check")] == ["MERGE_MISMATCH"]
        and not [b for b in K("batch") if b["arm"] in BR.MERGED_ARMS]
        and all(a["complete"] for a in K("arm") if a["arm"] in ("4x4", "2x8")) and len(K("arm")) == 2
        and K("restore")[0]["drift"] == 0 and same(snapshot(model), ref) and not K("error"))
mr = RO.readout_merged(recs, out=[].append)
C.check("readout_merged: that MERGE_MISMATCH fails M-4", any(f.startswith("M-4") for f in mr["fails"]), mr["fails"])

# budget skip (n3 seconds far beyond the deadline), no estimate, a refused pin, --merged 0: G-R arms unaffected
BIG = dict(EST, dfs=1e6)
for name, tasks, kw, mem, want in (
        ("budget too small", [("1818057f", "MAB", None, BIG)], {}, MEM, "budget"),
        ("no time estimate", [("1818057f", "ABM", None, None)], {}, MEM, "no time estimate"),
        ("pin refused (host RAM)", [("1818057f", "MAB", None, EST)], {}, dict(MEM, mem_avail_mb=1), "pin"),
        ("--merged 0", [("1818057f", "MAB", None, EST)], dict(merged=False), MEM, "off")):
    BR.meminfo = lambda m=mem: dict(m)
    model = LoraModel(sleep=0.001)
    ref = snapshot(model)
    recs = bench(tasks, model, **kw)
    BR.meminfo = lambda: dict(MEM)
    K = lambda k: [r for r in recs if r["kind"] == k]  # noqa: E731
    gr_ok = all(a["complete"] for a in K("arm")) and {a["arm"] for a in K("arm")} == {"4x4", "2x8"} and not K("error")
    if want == "pin":
        why = not K("pin")[0]["ok"] and "host RAM" in K("pin")[0]["why"]
    elif want == "off":
        why = not K("pin")
    else:
        why = any(want in (s.get("why") or "") and s.get("arm") == "4x4m" for s in K("skip"))
    C.check(f"run_rank, {name}: no merged arm (logged), G-R arms complete, no merge_check, weights unchanged",
            gr_ok and why and not K("merge_check") and same(snapshot(model), ref),
            [(r["kind"], r.get("why")) for r in recs if r["kind"] in ("skip", "pin", "error")])

shutil.rmtree(TD, ignore_errors=True)
print("RESULT", "ALL PASS" if not C.FAILS else f"FAILED: {C.FAILS}")
sys.exit(1 if C.FAILS else 0)
