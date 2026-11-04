"""Offline test of vLLM 0.27.1's ThinkingBudgetStateHolder (the real upstream file, imported with tiny stubs for
vllm.platforms / torch_utils / logits_processor.interface) against the patched copy from make_tb_patch.py (and the
first, scan-only patch thinking_budget_state_patched_v1.py for reference). Gate G-TB0 (FORGE_PLAN section 3).

T0 sha256 of the vendored upstream file == bench_tb.py's UPSTREAM_SHA (what install_tb_patch checks on the box).
T1 equivalence: single-token end string ('</think>' only), non-spec decode, 24 requests whose prompt ends in
   '<think>\\n' (as our completions prompt does; that newline counts as thinking token 1, so the forced end starts
   at output index B-1), random natural ends before/after the budget, forced ends at the budget. The emitted token
   streams of upstream and patched must be identical.
T2 multi-token end string (FORCE_COMMIT-like phrase ending in '</think>'), non-spec: (a) forced commits emit exactly
   the phrase right at the budget in both; (b) a natural '</think>' followed by an answer that crosses the budget:
   upstream injects the phrase into the answer, patched does not.
T3 CPU cost of one update_state() call at 24 requests x L output tokens (no end yet), upstream vs patched.
T4-T8 run an emulation of vLLM V1's persistent batch + MTP k=2 spec decode (Engine below; the call order and the
   rejection rule of forge/verify/tb_skeptic/tb_spec_sim.py, async scheduling ON = the holder sees the real outputs
   and drafts of the previous step, as after update_async_output_token_ids / update_async_spec_token_ids):
T4 forced commits over tb_spec_sim's m/p grid (m = P(MTP draft = next phrase token), p = P(target keeps an UNFORCED
   matching draft)), 4 seeds x 24 requests = 96 per cell; plus the '</think>'-only end (arm C).
T5 natural '</think>' before the budget, early and inside the last draft window (1-5 tokens before it), answers that
   run past the budget: nothing may be injected.
T6 max_tokens ending mid-phrase (0..19 phrase tokens emitted), each finished row reused by a fresh request.
T7 preempt / re-add (sync_batch removed, later added with a copy of the output): before the budget, in the last
   window, mid-phrase, after the forced end, and in the answer of a natural end.
T8 mixed batch: tracked + untracked (no thinking_token_budget) requests, condense moves, SWAPs between tracked and
   untracked rows, and steps in which no row has drafts (plain sampler call): no phrase token may reach an untracked
   row or a tracked row outside its budget positions.
"""
import enum, hashlib, importlib.util, pathlib, random, re, sys, time, types
import torch

HERE = pathlib.Path(__file__).resolve().parent

# ---- stubs for the three vllm imports the module needs
class MoveDirectionality(enum.Enum):
    UNIDIRECTIONAL = 0
    SWAP = 1
m_iface = types.ModuleType("vllm.v1.sample.logits_processor.interface")
m_iface.BatchUpdate = object
m_iface.MoveDirectionality = MoveDirectionality
m_plat = types.ModuleType("vllm.platforms")
m_plat.current_platform = types.SimpleNamespace(is_rocm=lambda: False)
m_tu = types.ModuleType("vllm.utils.torch_utils")
m_tu.async_tensor_h2d = lambda data, dtype, device, pin_memory=False: torch.tensor(data, dtype=dtype, device=device)
for name in ["vllm", "vllm.v1", "vllm.v1.sample", "vllm.v1.sample.logits_processor", "vllm.utils"]:
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["vllm.v1.sample.logits_processor.interface"] = m_iface
sys.modules["vllm.platforms"] = m_plat
sys.modules["vllm.utils.torch_utils"] = m_tu


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

UPSTREAM_FILE = HERE / "vllm_src" / "vllm_v1_sample_thinking_budget_state.py"
UP = load(UPSTREAM_FILE, "tb_upstream")
V1 = load(HERE / "thinking_budget_state_patched_v1.py", "tb_patched_v1")
PA = load(HERE / "thinking_budget_state_patched.py", "tb_patched")

START, NL, THINK_END, EOS = 1, 3, 2, 0
V = 1000
PHRASE = [500 + i for i in range(19)] + [THINK_END]          # 20-token transition phrase ending in </think>
PHRASE_TOKS = set(PHRASE[:-1])
FAIL = []

# ---- T0
up_sha = hashlib.sha256(UPSTREAM_FILE.read_bytes()).hexdigest()
bench_sha = re.search(r'UPSTREAM_SHA = "([0-9a-f]{64})"', (HERE / "bench_tb.py").read_text(encoding="utf-8")).group(1)
pa_sha = hashlib.sha256((HERE / "thinking_budget_state_patched.py").read_bytes()).hexdigest()
print(f"T0 upstream v0.27.1 sha256 {up_sha}  == bench_tb.UPSTREAM_SHA: {up_sha == bench_sha};  patched file sha256 "
      f"{pa_sha[:16]}..., {len((HERE / 'thinking_budget_state_patched.py').read_bytes())} bytes")
if up_sha != bench_sha:
    FAIL.append("T0 sha")


def run(mod, end_ids, budget, scripts, max_tokens):
    """scripts[i] = (natural_end_step or None, answer_len). Model: random tokens 10..499 while thinking,
    emits </think> at natural_end_step (if not forced before), then answer_len tokens, then EOS."""
    cfg = types.SimpleNamespace(reasoning_start_token_ids=[START], reasoning_end_token_ids=list(end_ids))
    h = mod.ThinkingBudgetStateHolder(cfg, max_num_seqs=len(scripts), num_spec_tokens=0,
                                      device=torch.device("cpu"), is_pin_memory=False)
    rng = random.Random(7)
    outs = [[] for _ in scripts]
    added = []
    for i in range(len(scripts)):
        prompt = [rng.randrange(10, 500) for _ in range(30)] + [START, NL]
        added.append((i, types.SimpleNamespace(thinking_token_budget=budget), prompt, outs[i]))
    h.sync_batch(types.SimpleNamespace(removed=[], added=added, moved=[]))
    done = [False] * len(scripts)
    closed_at = [None] * len(scripts)   # step at which the model's own (or forced) </think> appeared
    ans_left = [s[1] for s in scripts]
    for step in range(max_tokens):
        if all(done):
            break
        h.update_state(outs, None)
        logits = torch.zeros(len(scripts), V)
        logits = h.apply_to_logits(logits, False, None)
        for i, (nat, alen) in enumerate(scripts):
            if done[i]:
                continue
            if logits[i].max().item() > 1e8:
                tok = int(logits[i].argmax())
            elif closed_at[i] is None and nat is not None and len(outs[i]) == nat:
                tok = THINK_END
            elif closed_at[i] is not None:
                if ans_left[i] > 0:
                    ans_left[i] -= 1
                    tok = rng.randrange(600, 700)       # answer tokens
                else:
                    tok = EOS
            else:
                tok = rng.randrange(10, 500)
            outs[i].append(tok)
            if tok == THINK_END and closed_at[i] is None:
                closed_at[i] = len(outs[i])
            if tok == EOS or len(outs[i]) >= max_tokens:
                done[i] = True
    return outs


def phrase_positions(o):
    return [i for i in range(len(o) - len(PHRASE) + 1) if o[i:i + len(PHRASE)] == PHRASE]


B = 400
rng = random.Random(1)
scripts = []
for i in range(24):
    r = rng.random()
    if r < 0.35:
        scripts.append((rng.randrange(50, B - 60), rng.randrange(5, 40)))      # natural, short answer
    elif r < 0.5:
        scripts.append((rng.randrange(B - 40, B - 5), rng.randrange(60, 120)))  # natural late, answer crosses B
    else:
        scripts.append((None, rng.randrange(20, 60)))                           # never ends: forced at B

# T1: single-token end -> identical streams
o_up = run(UP, [THINK_END], B, scripts, B + 300)
o_pa = run(PA, [THINK_END], B, scripts, B + 300)
same = sum(a == b for a, b in zip(o_up, o_pa))
forced_ok = all(o[B - 1] == THINK_END for o, s in zip(o_pa, scripts) if s[0] is None)
print(f"T1 single-token end: identical streams {same}/24; forced '</think>' exactly at budget for never-ending: {forced_ok}")
if same != 24 or not forced_ok:
    FAIL.append("T1")

# T2: multi-token phrase
o_up = run(UP, PHRASE, B, scripts, B + 300)
o_pa = run(PA, PHRASE, B, scripts, B + 300)
def summarize(outs, tag):
    forced_ok = inj = 0
    n_forced = sum(1 for s in scripts if s[0] is None)
    n_late = 0
    for o, (nat, alen) in zip(outs, scripts):
        pos = phrase_positions(o)
        if nat is None:
            forced_ok += pos == [B - 1]
        else:
            if nat + 1 + alen > B:
                n_late += 1
            inj += len(pos) > 0
    print(f"T2 {tag}: forced phrase exactly at budget {forced_ok}/{n_forced}; natural-end traces with the phrase "
          f"injected {inj} (natural ends whose answer crosses the budget: {n_late})")
    return forced_ok == n_forced, inj
summarize(o_up, "upstream")
ok2, inj2 = summarize(o_pa, "patched ")
if not ok2 or inj2:
    FAIL.append("T2")

# T3: CPU cost of update_state at long outputs
def cost(mod, L, end_ids, n=24, reps=5):
    cfg = types.SimpleNamespace(reasoning_start_token_ids=[START], reasoning_end_token_ids=list(end_ids))
    h = mod.ThinkingBudgetStateHolder(cfg, n, 2, torch.device("cpu"), False)
    rr = random.Random(3)
    outs = [[rr.randrange(10, 500) for _ in range(int(rr.uniform(0, 2 * L)))] for _ in range(n)]
    added = [(i, types.SimpleNamespace(thinking_token_budget=61440), [9, 9, START, NL], outs[i]) for i in range(n)]
    h.sync_batch(types.SimpleNamespace(removed=[], added=added, moved=[]))
    h.update_state(outs, [[] for _ in range(n)])          # first call scans everything once (both versions)
    ts = []
    for _ in range(reps):
        for o in outs:
            o.append(rr.randrange(10, 500)); o.append(rr.randrange(10, 500))
        t = time.perf_counter()
        h.update_state(outs, [[11, 12] for _ in range(n)])
        ts.append(time.perf_counter() - t)
    ts.sort()
    return ts[len(ts) // 2] * 1000

for L in (15000, 30000, 45000):
    for tag, ends in (("1-tok end", [THINK_END]), ("20-tok phrase", PHRASE)):
        print(f"T3 C=24 mean output {L:6d}, {tag:13s}: upstream {cost(UP, L, ends):6.1f} ms/step, "
              f"patched {cost(PA, L, ends):5.2f} ms/step")


# ================================================================ V1 persistent batch + MTP k=2 emulation
K = 2


class Req:
    """One request. The target model is deterministic: thinking tokens 10..499 until its natural end (output index
    `nat`, None = never), then `ans` answer tokens 600..699, then EOS. budget None = untracked (no
    thinking_token_budget)."""

    def __init__(self, rid, budget, nat=None, ans=30, max_tokens=None, preempt_at=None):
        r = random.Random(1000 + rid)
        self.rid, self.budget, self.nat, self.ans = rid, budget, nat, ans
        self.max_tokens = max_tokens if max_tokens is not None else 10 ** 9
        self.prompt = [r.randrange(10, 500) for _ in range(30)] + [START, NL]
        self.out = []
        self.closed = None          # output index of the first </think>
        self.salt = r.randrange(1 << 30)
        self.fresh = True           # first step after (re)admission: prefill, no drafts
        self.finished = False
        self.preempt_at, self.preempted_len = preempt_at, None

    def closed_in(self, extra):
        if self.closed is not None:
            return self.closed
        return len(self.out) + extra.index(THINK_END) if THINK_END in extra else None

    def own(self, extra):
        """the target's own token after self.out + extra"""
        q = len(self.out) + len(extra)
        c = self.closed_in(extra)
        if c is not None:
            return 600 + (q * 7 + self.salt) % 100 if q - c - 1 < self.ans else EOS
        if self.nat is not None and q == self.nat:
            return THINK_END
        return 10 + (q * 2654435761 + self.salt) % 490

    def tail(self, extra):
        return (self.out[-len(PHRASE):] + extra)[-len(PHRASE):]

    def extend(self, toks):
        for t in toks:
            if len(self.out) >= self.max_tokens or self.finished:
                self.finished = True
                return
            self.out.append(t)
            if t == THINK_END and self.closed is None:
                self.closed = len(self.out) - 1
            if t == EOS:
                self.finished = True
                return
        if len(self.out) >= self.max_tokens:
            self.finished = True


def prefix_len(tail):
    """longest k with tail[-k:] == PHRASE[:k] (what the MTP head 'knows' it is inside)"""
    for k in range(min(len(PHRASE), len(tail)), 0, -1):
        if tail[-k:] == PHRASE[:k]:
            return k
    return 0


class Engine:
    """vLLM V1 InputBatch row bookkeeping (gpu_input_batch.py: removals free rows, additions take the lowest freed row
    via pop_removed, condense moves the last row into the lowest remaining hole, also popped, so BatchUpdate.removed
    holds only the holes left at the end) + the spec-decode sampling call order of rejection_sampler.py:
      holder.update_state(outputs, drafts)             (Sampler.apply_logits_processors, bonus call)
      bonus  = holder.apply_to_logits(bonus,  True,  drafts)
      target = holder.apply_to_logits(target, False, drafts)
      rejection with NO_DRAFT_PROBS: a draft is kept iff u < p_target(draft); a forced row has p_target 1 on its token.
    A step in which no row has drafts is ONE plain sampler call (predict_bonus_token False, one row per request), as
    gpu_model_runner._sample does when spec_decode_metadata is None."""

    def __init__(self, mod, end_ids, m, p, seed, max_reqs=64):
        cfg = types.SimpleNamespace(reasoning_start_token_ids=[START], reasoning_end_token_ids=list(end_ids))
        self.h = mod.ThinkingBudgetStateHolder(cfg, max_num_seqs=max_reqs, num_spec_tokens=K,
                                               device=torch.device("cpu"), is_pin_memory=False)
        self.end_ids = list(end_ids)
        self.m, self.p, self.rng = m, p, random.Random(seed)
        self.rows, self.removed, self.added, self.moved = [], [], [], []
        self.plain_every, self.swap_mixed, self.steps = 0, False, 0

    def admit(self, req):
        if self.removed:
            idx = min(self.removed)
            self.removed.remove(idx)
            self.rows[idx] = req
        else:
            idx = len(self.rows)
            self.rows.append(req)
        req.out = list(req.out)     # V1 re-admission (async scheduling) builds a new output list
        req.fresh = True
        self.added.append((idx, types.SimpleNamespace(thinking_token_budget=req.budget), list(req.prompt), req.out))

    def evict(self, req):
        idx = self.rows.index(req)
        self.rows[idx] = None
        self.removed.append(idx)

    def _condense(self):
        holes = sorted(self.removed)
        last = len(self.rows) - 1
        while holes:
            while last >= 0 and self.rows[last] is None:
                last -= 1
            if holes[0] >= last:
                break
            empty = holes.pop(0)
            self.rows[empty], self.rows[last] = self.rows[last], None
            self.moved.append((last, empty, MoveDirectionality.UNIDIRECTIONAL))
            last -= 1
        self.removed = holes
        while self.rows and self.rows[-1] is None:
            self.rows.pop()

    def _drafts(self, req):
        d = []
        for _ in range(K):
            k = prefix_len(req.tail(d))
            own = req.own(d)
            if 0 < k < len(PHRASE) and self.rng.random() < self.m:
                t = PHRASE[k]
            elif self.rng.random() < 0.8:
                t = own
            else:
                t = 10 + (own + 1 + self.rng.randrange(480)) % 490
                if t == own:
                    t = 10 + (t - 9) % 490
            d.append(t)
        return d

    def _sample(self, req, extra, draft, row):
        """-> (token, kept). Unforced: the target keeps its own token, keeps an unforced matching phrase draft w.p. p
        (and continues an open phrase itself w.p. p), else emits its own token (the recovered sample)."""
        if row.max().item() > 1e8:
            t = int(row.argmax())
            return t, draft == t
        k = prefix_len(req.tail(extra))
        own = req.own(extra)
        if draft is None:
            return (PHRASE[k], True) if 0 < k < len(PHRASE) and self.rng.random() < self.p else (own, True)
        if draft == own:
            return draft, True
        if 0 < k < len(PHRASE) and draft == PHRASE[k] and self.rng.random() < self.p:
            return draft, True
        return own, False

    def step(self):
        self._condense()
        if self.swap_mixed and len(self.rows) > 1:
            tr = [i for i, r in enumerate(self.rows) if r.budget is not None]
            un = [i for i, r in enumerate(self.rows) if r.budget is None]
            for _ in range(min(3, len(tr), len(un))):
                i, j = self.rng.choice(tr), self.rng.choice(un)
                self.rows[i], self.rows[j] = self.rows[j], self.rows[i]
                self.moved.append((i, j, MoveDirectionality.SWAP))
                tr = [x for x in tr if x != i] + [j]
                un = [x for x in un if x != j] + [i]
        if self.removed or self.added or self.moved:
            self.h.sync_batch(types.SimpleNamespace(removed=sorted(self.removed, reverse=True), added=self.added,
                                                    moved=self.moved))
        self.removed, self.added, self.moved = [], [], []
        self.steps += 1
        rows = self.rows
        plain = self.plain_every and self.steps % self.plain_every == 0
        drafts = [[] if (r.fresh or plain) else self._drafts(r) for r in rows]
        outs = [r.out for r in rows]
        tracked = self.h.has_tracked_requests()
        if not any(drafts):
            logits = torch.zeros(len(rows), V)
            if tracked:
                self.h.update_state(outs, drafts)
                logits = self.h.apply_to_logits(logits, False, drafts)
            emitted = [[self._sample(r, [], None, logits[i])[0]] for i, r in enumerate(rows)]
        else:
            bonus = torch.zeros(len(rows), V)
            target = torch.zeros(sum(len(d) for d in drafts), V)
            if tracked:
                self.h.update_state(outs, drafts)
                bonus = self.h.apply_to_logits(bonus, True, drafts)
                target = self.h.apply_to_logits(target, False, drafts)
            emitted, cu = [], 0
            for i, r in enumerate(rows):
                em, kept_all = [], True
                for j, dt in enumerate(drafts[i]):
                    t, kept = self._sample(r, em, dt, target[cu + j])
                    em.append(t)
                    if not kept:
                        kept_all = False
                        break
                if kept_all:
                    em.append(self._sample(r, em, None, bonus[i])[0])
                cu += len(drafts[i])
                emitted.append(em)
        for r, em in zip(rows, emitted):
            r.extend(em)
            r.fresh = False


def drive(eng, reqs, admit_order=None, stop=None, max_steps=4000, readmit_after=3, refill=None):
    """Admit reqs (all at once, or a list of lists per step), step until every request is finished; finished rows
    are evicted; a request reaching its preempt_at output length is evicted and re-admitted readmit_after steps later
    (with a copy of its output); refill(finished_req) may return a new request to admit into the freed row."""
    for r in reqs:
        eng.admit(r)
    waiting = []
    for _ in range(max_steps):
        live = [r for r in eng.rows if r is not None]
        if not live and not waiting:
            break
        for r in live:
            if r.finished or (stop and stop(r)):
                r.finished = True
                eng.evict(r)
                nr = refill(r) if refill else None
                if nr is not None:
                    reqs.append(nr)
                    eng.admit(nr)
            elif r.preempt_at is not None and r.preempted_len is None and len(r.out) >= r.preempt_at:
                r.preempted_len = len(r.out)
                eng.evict(r)
                waiting.append([readmit_after, r])
        for w in waiting:
            w[0] -= 1
        for w in [w for w in waiting if w[0] <= 0]:
            waiting.remove(w)
            eng.admit(w[1])
        if any(r is not None for r in eng.rows):
            eng.step()
    return reqs


def forced_outcome(r, end_ids, budget):
    """EXACT: the end string starts at output index budget-1 (the prompt's '\\n' after <think> is thinking token 1),
    no earlier </think>, no end-string token anywhere else. CORRUPT: thinking closed otherwise. NO_END: never closed."""
    o, p0, n = r.out, budget - 1, len(end_ids)
    stray = sum(1 for i, t in enumerate(o) if t in PHRASE_TOKS and not (p0 <= i < p0 + n))
    if o[p0:p0 + n] == end_ids and r.closed == p0 + n - 1 and not stray:
        return "EXACT"
    return "CORRUPT" if r.closed is not None else "NO_END"


def natural_ok(r):
    """the model's own </think> at nat, no end-string token anywhere in the output"""
    return r.closed == r.nat and not any(t in PHRASE_TOKS for t in r.out)


def safe(fn, *a):
    try:
        return fn(*a), 0
    except Exception as e:  # counted, reported
        print("   EXCEPTION", repr(e)[:200])
        return None, 1


N_EXC = 0
MODS = (("upstream", UP), ("patched v1", V1), ("patched v2", PA))
after_end = lambda r: r.closed is not None and len(r.out) >= r.closed + 6 or len(r.out) >= B + 120

# ---- T4 forced commits over the m/p grid
print(f"T4 forced commits under MTP k=2, budget {B}, 4 seeds x 24 requests = 96 per cell (EXACT / CORRUPT / NO_END)")
t4_ok = True
for end_ids, tag_end in ((PHRASE, "20-token phrase"), ([THINK_END], "'</think>' only")):
    grid = [(m, p) for m in (0.0, 0.3, 0.6, 0.9) for p in (0.6, 0.9, 0.98)] if len(end_ids) > 1 else [(0.5, 0.8)]
    print(f"   end string: {tag_end}")
    for m, p in grid:
        line = []
        for tag, mod in MODS:
            cnt = {"EXACT": 0, "CORRUPT": 0, "NO_END": 0}
            for s in range(4):
                eng = Engine(mod, end_ids, m, p, 100 + s)
                reqs, e = safe(drive, eng, [Req(100 * s + i, B) for i in range(24)], None, after_end)
                N_EXC += e
                for r in reqs or []:
                    cnt[forced_outcome(r, end_ids, B)] += 1
            line.append(f"{tag} {cnt['EXACT']:3d}/{cnt['CORRUPT']:2d}/{cnt['NO_END']:2d}")
            if mod is PA and cnt["EXACT"] != 96:
                t4_ok = False
        print(f"   m {m:.1f} p {p:.2f}: " + " | ".join(line))
if not t4_ok:
    FAIL.append("T4")

# ---- T5 natural ends before the budget (nothing injected)
print("T5 natural '</think>' before the budget, MTP k=2 (m 0.6, p 0.9), answers of 150 tokens run past the budget")
for tag, mod in MODS:
    good, tot, late_good, late_tot = 0, 0, 0, 0
    for s in range(4):
        rr = random.Random(500 + s)
        reqs = [Req(10 * s + i, B, nat=rr.randrange(40, B - 60), ans=150) for i in range(12)] + \
               [Req(10 * s + 12 + i, B, nat=B - 1 - (1 + i % 5), ans=150) for i in range(12)]
        eng = Engine(mod, PHRASE, 0.6, 0.9, 200 + s)
        out, e = safe(drive, eng, reqs, None, lambda r: r.finished or len(r.out) >= B + 200)
        N_EXC += e
        for r in out or []:
            ok = natural_ok(r)
            tot += 1
            good += ok
            if r.nat >= B - 6:
                late_tot += 1
                late_good += ok
    print(f"   {tag:10s}: untouched {good}/{tot} (in the last 1-5 tokens before the budget: {late_good}/{late_tot})")
    if mod is PA and good != tot:
        FAIL.append("T5")

# ---- T6 max_tokens ending mid-phrase + row reuse
print("T6 max_tokens ends mid-phrase (0..19 phrase tokens emitted); every finished row is reused by a fresh request")
for tag, mod in MODS:
    cut_ok = reuse_ok = n_cut = n_reuse = 0
    for s in range(4):
        reqs = [Req(50 * s + i, B, max_tokens=B - 1 + (i % 20)) for i in range(24)]
        fresh_ids = iter(range(50 * s + 24, 50 * s + 48))
        refill = lambda r, it=fresh_ids: Req(next(it), B) if r.max_tokens < 10 ** 9 else None
        eng = Engine(mod, PHRASE, 0.6, 0.9, 300 + s)
        out, e = safe(drive, eng, reqs, None, after_end, 4000, 3, refill)
        N_EXC += e
        for r in out or []:
            if r.max_tokens < 10 ** 9:
                n_cut += 1
                j = r.max_tokens - (B - 1)
                cut_ok += len(r.out) == r.max_tokens and r.out[B - 1:] == PHRASE[:j] and r.closed is None
            else:
                n_reuse += 1
                reuse_ok += forced_outcome(r, PHRASE, B) == "EXACT"
    print(f"   {tag:10s}: cut outputs = thinking + exact phrase prefix {cut_ok}/{n_cut}; reusing requests exact "
          f"{reuse_ok}/{n_reuse}")
    if mod is PA and (cut_ok != n_cut or reuse_ok != n_reuse or n_reuse != 96):
        FAIL.append("T6")

# ---- T7 preempt / re-add
print("T7 preempt / re-add (removed, re-added 3 steps later with a copy of the output), MTP k=2 (m 0.6, p 0.9)")
pts = [B - 60, B - 4, B - 3, B - 2, B - 1] + [B - 1 + j for j in range(1, 20)] + [B - 1 + len(PHRASE) + 1]
for tag, mod in MODS:
    f_ok = f_tot = n_ok = n_tot = 0
    mid = set()
    for s in range(4):
        reqs = [Req(60 * s + i, B, preempt_at=pt) for i, pt in enumerate(pts)] + \
               [Req(60 * s + 40 + i, B, nat=B - 100, ans=150, preempt_at=B - 80 + 10 * i) for i in range(6)]
        eng = Engine(mod, PHRASE, 0.6, 0.9, 400 + s)
        out, e = safe(drive, eng, reqs, None, lambda r: (r.nat is None and after_end(r)) or r.finished
                      or len(r.out) >= B + 200)
        N_EXC += e
        for r in out or []:
            if r.nat is None:
                f_tot += 1
                f_ok += forced_outcome(r, PHRASE, B) == "EXACT"
                if r.preempted_len is not None and 0 < r.preempted_len - (B - 1) < len(PHRASE):
                    mid.add(r.preempted_len - (B - 1))
            else:
                n_tot += 1
                n_ok += natural_ok(r)
    print(f"   {tag:10s}: forced exact {f_ok}/{f_tot} (preempted after j phrase tokens, j covered: "
          f"{len(mid)}/19); natural untouched {n_ok}/{n_tot}")
    if mod is PA and (f_ok != f_tot or n_ok != n_tot or len(mid) < 15):
        FAIL.append("T7")

# ---- T8 mixed batch: untracked rows, condense, SWAPs, draft-free steps
def t8(mod, m, plain_every, swap_mixed):
    global N_EXC
    f_ok = f_tot = u_bad = u_tot = 0
    for s in range(4):
        rr = random.Random(700 + s)
        reqs = []
        for i in range(32):
            tracked = i % 2 == 0
            reqs.append(Req(100 * s + i, B if tracked else None, ans=20,
                            max_tokens=None if tracked else rr.randrange(150, B + 150)))
        extra = iter(range(100 * s + 32, 100 * s + 64))
        refill = lambda r, it=extra, g=rr: (Req(next(it), B if r.budget is not None else None, ans=20,
                                                max_tokens=None if r.budget is not None else g.randrange(150, B + 150))
                                            if r.rid % 100 < 32 else None)
        eng = Engine(mod, PHRASE, m, 0.9, 800 + s)
        eng.plain_every, eng.swap_mixed = plain_every, swap_mixed
        out, e = safe(drive, eng, reqs, None, after_end, 6000, 3, refill)
        N_EXC += e
        for r in out or []:
            if r.budget is None:
                u_tot += 1
                u_bad += any(t in PHRASE_TOKS or t == THINK_END for t in r.out)
            else:
                f_tot += 1
                f_ok += forced_outcome(r, PHRASE, B) == "EXACT"
    return f_ok, f_tot, u_bad, u_tot


print("T8 mixed batch: 16 tracked + 16 untracked requests, rows refilled as they finish (condense moves), 3 "
      "tracked<->untracked SWAPs per step, every 5th step without drafts, m 0.6 p 0.9")
for tag, mod in MODS:
    f_ok, f_tot, u_bad, u_tot = t8(mod, 0.6, 5, True)
    print(f"   {tag:10s}: tracked exact {f_ok}/{f_tot}; untracked rows that received end-string tokens "
          f"{u_bad}/{u_tot}")
    if mod is PA and (f_ok != f_tot or u_bad):
        FAIL.append("T8")
print("   attribution with m 0.0 (no MTP phrase drafts, so only row-mapping bugs remain), upstream | patched v2:")
for label, pe, sw in (("condense moves only     ", 0, False), ("+ SWAPs                 ", 0, True),
                      ("+ steps without drafts  ", 5, True), ("steps without drafts only", 5, False)):
    a, b = t8(UP, 0.0, pe, sw), t8(PA, 0.0, pe, sw)
    print(f"   {label}: tracked exact {a[0]:3d}/{a[1]} untracked hit {a[2]:3d}/{a[3]} | "
          f"tracked exact {b[0]:3d}/{b[1]} untracked hit {b[2]:3d}/{b[3]}")
    if b[0] != b[1] or b[2]:
        FAIL.append("T8 " + label.strip())


def t8_abort(mod):
    """tracked requests cancelled while still thinking (the deadline sweep's disconnect), rows not refilled, so condense
    moves later rows (untracked ones included) into the freed rows"""
    global N_EXC
    u_bad = u_tot = 0
    for s in range(4):
        rr = random.Random(900 + s)
        reqs = [Req(100 * s + i, B if i % 2 == 0 else None, ans=20,
                    max_tokens=rr.randrange(B // 4, B - 10) if i % 2 == 0 else rr.randrange(B + 50, B + 150))
                for i in range(32)]
        eng = Engine(mod, PHRASE, 0.0, 0.9, 950 + s)
        out, e = safe(drive, eng, reqs, None, None, 6000)
        N_EXC += e
        for r in out or []:
            if r.budget is None:
                u_tot += 1
                u_bad += any(t in PHRASE_TOKS or t == THINK_END for t in r.out)
    return u_bad, u_tot


a, b = t8_abort(UP), t8_abort(PA)
print(f"   tracked cancelled mid-thinking + condense: untracked hit {a[0]:3d}/{a[1]} | untracked hit {b[0]:3d}/{b[1]}")
if b[0]:
    FAIL.append("T8 cancel + condense")

print(f"exceptions: {N_EXC}")
if N_EXC:
    FAIL.append("exceptions")
print("G-TB0", "PASS" if not FAIL else "FAIL " + ", ".join(FAIL))
