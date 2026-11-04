"""skeptic (inline-commit-thinking-budget): does vLLM 0.27.1's ThinkingBudgetStateHolder emit a MULTI-token
reasoning_end_str intact under MTP spec decode (k=2)?  The lens's offline tests (outside-in/tb_patch_test.py T1/T2)
ran num_spec_tokens=0 only.

Reading of the code (vllm_src/vllm_v1_sample_thinking_budget_state.py, the in_end 'else' branch of
_update_think_state, and _apply_forcing_to_logits): while forcing the phrase, a draft token that EQUALS the next
phrase token is NOT forced (end_count just advances); only the first mismatching draft position (or the bonus slot)
gets the 1e9 logit.  The rejection kernel (vllm_v1_sample_rejection_sampler.py ~l.816-829, NO_DRAFT_PROBS ->
draft_prob = 1) then accepts that matched draft only with the target's own probability p_t.  If it is rejected a
recovered token from the residual (p_t minus the draft) is emitted, but end_count has already moved past it, so the
phrase loses tokens and gains a foreign one; if the rejected matched draft was the final '</think>', thinking is
never closed.

This script drives the REAL upstream file and the lens's patched copy through an emulated spec-decode loop
(per step: update_state + bonus apply (predict_bonus_token=True), then target apply (False), then rejection with
NO_DRAFT_PROBS semantics) and measures, per forced commit:
  intact   = output contains exactly the 20-token phrase starting at the budget position
  closed   = a '</think>' was emitted within budget + 60 tokens
  foreign  = mean number of non-phrase tokens inside the forced span
Parameters (unknown, swept): m = P(MTP's argmax draft equals the next phrase token once the phrase has started),
a = target p_t of that phrase token (acceptance of a matched draft).  Our logs: per-position acceptance 0.82 / 0.80
(conditional) on natural drafts (v7 commit + EXP-T server logs), i.e. a ~0.8 for an average draft.
"""
import enum, importlib.util, pathlib, random, sys, types
import torch

HERE = pathlib.Path(__file__).resolve().parent
OI = HERE.parent / "outside-in"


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


UP = load(OI / "vllm_src" / "vllm_v1_sample_thinking_budget_state.py", "tb_up")
PA = load(OI / "thinking_budget_state_patched.py", "tb_pa")

START, NL, THINK_END = 1, 3, 2
V = 1200
PHRASE = [500 + i for i in range(19)] + [THINK_END]   # 20 tokens, last = </think> (as the real TB_PHRASE)
K = 2
ACC_THINK = 0.81                                       # natural-draft acceptance while thinking (logs)


def trial(mod, B, m, a, rng, m0=0.02):
    cfg = types.SimpleNamespace(reasoning_start_token_ids=[START], reasoning_end_token_ids=list(PHRASE))
    h = mod.ThinkingBudgetStateHolder(cfg, 1, K, torch.device("cpu"), False)
    out = []
    prompt = [rng.randrange(10, 500) for _ in range(20)] + [START, NL]
    h.sync_batch(types.SimpleNamespace(removed=[], added=[(0, types.SimpleNamespace(thinking_token_budget=B),
                                                          prompt, out)], moved=[]))
    ps = None          # index in out where the phrase's first token was emitted

    def next_phrase_idx(ctx):
        """if ctx ends inside an intact phrase started at ps, the index of the next phrase token, else None"""
        if ps is None:
            return None
        j = len(ctx) - ps
        if 0 <= j < len(PHRASE) and ctx[ps:] == PHRASE[:j]:
            return j
        return None

    def draft(ctx):
        j = next_phrase_idx(ctx)
        if j is not None and j >= 1:
            return PHRASE[j] if rng.random() < m else rng.randrange(10, 500)
        if len(ctx) == B - 1 and rng.random() < m0:      # very first phrase token ('\n\n')
            return PHRASE[0]
        return rng.randrange(10, 500)

    def natural(ctx, exclude=None):
        j = next_phrase_idx(ctx)
        if j is not None and j >= 1 and PHRASE[j] != exclude and rng.random() < a / max(1e-9, 1.0):
            return PHRASE[j]
        while True:
            t = rng.randrange(10, 500)
            if t != exclude:
                return t

    spec = []
    n_matched_tests = 0
    for step in range(B + 200):
        h.update_state([out], [list(spec)])
        bl = h.apply_to_logits(torch.zeros(1, V), True, [list(spec)])
        tl = h.apply_to_logits(torch.zeros(max(1, len(spec)), V), False, [list(spec)])
        emitted = []
        ctx = list(out)
        ok_all = True
        for pos, d in enumerate(spec):
            if tl[pos].max().item() > 1e8:
                f = int(tl[pos].argmax())
                tok = d if d == f else f
                emitted.append(tok); ctx.append(tok)
                if d != f:
                    ok_all = False
                    break
                continue
            j = next_phrase_idx(ctx)
            if j is not None and j >= 1:          # unforced, in an intact phrase
                if d == PHRASE[j]:
                    n_matched_tests += 1
                    acc = rng.random() < a
                else:
                    acc = False
                if acc:
                    emitted.append(d); ctx.append(d); continue
                tok = natural(ctx, exclude=d)
                emitted.append(tok); ctx.append(tok); ok_all = False
                break
            if rng.random() < ACC_THINK:
                emitted.append(d); ctx.append(d); continue
            tok = natural(ctx, exclude=d)
            emitted.append(tok); ctx.append(tok); ok_all = False
            break
        if ok_all:
            if bl[0].max().item() > 1e8:
                tok = int(bl[0].argmax())
            else:
                tok = natural(ctx)
            emitted.append(tok); ctx.append(tok)
        for t in emitted:
            if ps is None and t == PHRASE[0]:
                ps = len(out)
            out.append(t)
        # drafts for the next step (MTP chains on its own first draft)
        spec = []
        c2 = list(out)
        for _ in range(K):
            d = draft(c2)
            spec.append(d); c2.append(d)
        if len(out) >= B + 120:
            break
    # analysis (budget position: prompt has '\n' after <think> = thinking token 1, so phrase starts at out[B-1])
    st = B - 1
    intact = out[st:st + len(PHRASE)] == PHRASE
    closed = THINK_END in out[:B + 60]
    span = out[st:st + len(PHRASE) + 6]
    foreign = sum(1 for t in span[:span.index(THINK_END) + 1] if t not in PHRASE) if THINK_END in span else len(span)
    return intact, closed, foreign, n_matched_tests


if __name__ == "__main__":
    B, N = 300, 400
    print(f"budget {B}, {N} forced commits per cell, phrase {len(PHRASE)} tokens, MTP k={K}")
    for tag, mod in (("upstream", UP), ("patched ", PA)):
        for m in (0.0, 0.3, 0.6, 0.9):
            for a in (0.8, 0.9, 0.95, 0.99):
                if m == 0.0 and a != 0.8:
                    continue
                rng = random.Random(11)
                res = [trial(mod, B, m, a, rng) for _ in range(N)]
                it = sum(r[0] for r in res) / N
                cl = sum(r[1] for r in res) / N
                fo = sum(r[2] for r in res) / N
                mt = sum(r[3] for r in res) / N
                print(f"{tag} m={m:.1f} a={a:.2f}: phrase intact {it:6.1%}  </think> emitted {cl:6.1%}  "
                      f"foreign tokens in span {fo:4.2f}  matched-draft tests/commit {mt:4.1f}", flush=True)
