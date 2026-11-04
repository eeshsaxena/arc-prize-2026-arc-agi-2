"""tb_skeptic: does the 20-token FORCE_COMMIT phrase come out intact under MTP k=2 spec decode?
Drives the REAL upstream vLLM 0.27.1 ThinkingBudgetStateHolder and the outside-in patched copy (same stubs as
forge/outside-in/tb_patch_test.py) through vLLM V1's spec-decode call order:
  per step: holder.update_state(outputs, drafts)            (bonus path, Sampler.apply_logits_processors)
            bonus  = holder.apply_to_logits(bonus,  True,  drafts)
            target = holder.apply_to_logits(target, False, drafts)
            rejection sampling with NO_DRAFT_PROBS (MTP: draft prob 1 -> accept draft iff u < p_target(draft));
            a forced row puts all target mass on the forced token (accept iff draft == forced, else emit it).
Mock MTP: while thinking, drafts are random and accepted w.p. 0.8 (mean ~2.4 tok/step, cf. EXP-T acceptance ~3.0).
Inside the forced phrase the draft equals the next phrase token w.p. m (the MTP head has seen the forced prefix);
an UNFORCED matching draft is accepted w.p. p (target prob of the phrase token at T=0.6/top-k 20).
Outcome per capped trace: EXACT phrase right at the budget / CORRUPT (</think> emitted, phrase not exact) /
NO_END (no </think> within 300 tokens after the budget: the forcing state machine gave up).
Read-only inputs; light CPU."""
import enum, importlib.util, pathlib, random, sys, types
import torch

OI = pathlib.Path("C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/outside-in")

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

UP = load(OI / "vllm_src" / "vllm_v1_sample_thinking_budget_state.py", "tb_upstream")
PA = load(OI / "thinking_budget_state_patched.py", "tb_patched")

START, NL, THINK_END = 1, 3, 2
V = 1000
PHRASE = [500 + i for i in range(19)] + [THINK_END]
K = 2  # MTP k=2


def phrase_prefix_len(o):
    """longest k with o[-k:] == PHRASE[:k] (what the MTP head 'knows' it is inside)."""
    for k in range(min(len(PHRASE), len(o)), 0, -1):
        if o[-k:] == PHRASE[:k]:
            return k
    return 0


def run(mod, end_ids, B, n_req, m, p, seed, max_after=300):
    cfg = types.SimpleNamespace(reasoning_start_token_ids=[START], reasoning_end_token_ids=list(end_ids))
    h = mod.ThinkingBudgetStateHolder(cfg, max_num_seqs=n_req, num_spec_tokens=K, device=torch.device("cpu"),
                                      is_pin_memory=False)
    rng = random.Random(seed)
    outs = [[] for _ in range(n_req)]
    added = [(i, types.SimpleNamespace(thinking_token_budget=B), [rng.randrange(10, 500) for _ in range(30)] + [START, NL],
              outs[i]) for i in range(n_req)]
    h.sync_batch(types.SimpleNamespace(removed=[], added=added, moved=[]))
    done = [False] * n_req
    for step in range(5 * (B + max_after)):
        if all(done):
            break
        drafts = []
        for o in outs:
            k = phrase_prefix_len(o) if len(o) >= B - 2 else 0
            d = []
            for j in range(K):
                if 0 < k < len(PHRASE) and rng.random() < m:
                    d.append(PHRASE[k]); k += 1
                else:
                    d.append(rng.randrange(10, 500)); k = 0
            drafts.append(d)
        h.update_state(outs, drafts)
        bonus = h.apply_to_logits(torch.zeros(n_req, V), True, drafts)
        target = h.apply_to_logits(torch.zeros(n_req * K, V), False, drafts)
        for i, o in enumerate(outs):
            if done[i]:
                continue
            emitted = []
            all_acc = True
            for j, dtok in enumerate(drafts[i]):
                row = target[i * K + j]
                if row.max().item() > 1e8:
                    t = int(row.argmax())
                    emitted.append(t)
                    if dtok != t:
                        all_acc = False
                        break
                    continue
                in_phrase = dtok >= 500 or dtok == THINK_END
                acc = rng.random() < (p if in_phrase else 0.8)
                if acc:
                    emitted.append(dtok)
                else:
                    rec = rng.randrange(10, 500)
                    emitted.append(rec)
                    all_acc = False
                    break
            if all_acc:
                b = bonus[i]
                emitted.append(int(b.argmax()) if b.max().item() > 1e8 else rng.randrange(10, 500))
            o.extend(emitted)
            if len(o) >= B + max_after:
                done[i] = True
            if THINK_END in o[B - 5:]:
                done[i] = True
    res = {"EXACT": 0, "CORRUPT": 0, "NO_END": 0, "early": 0}
    for o in outs:
        if o[B - 1:B - 1 + len(PHRASE)] == PHRASE:
            res["EXACT"] += 1
        elif THINK_END in o[:B - 1]:
            res["early"] += 1
        elif THINK_END in o[B - 1:]:
            res["CORRUPT"] += 1
        else:
            res["NO_END"] += 1
    return res


if __name__ == "__main__":
    B, N, SEEDS = 400, 24, 4
    print("sanity: 1-token end '</think>' (upstream-tested path), m=0.5 p=0.8")
    for tag, mod in (("upstream", UP), ("patched", PA)):
        tot = {}
        for s in range(SEEDS):
            for k2, v in run(mod, [THINK_END], B, N, 0.5, 0.8, s).items():
                tot[k2] = tot.get(k2, 0) + v
        # with a 1-token end, 'EXACT' means </think> at index B-1
        print(f"   {tag:8s} {tot}  (of {N * SEEDS}; EXACT here = phrase check, see next line)")
    print("20-token phrase under MTP k=2: outcome counts per", N * SEEDS, "capped traces")
    print("   m = P(MTP draft = next phrase token), p = P(target accepts an UNFORCED matching draft)")
    for m in (0.0, 0.3, 0.6, 0.9):
        for p in (0.6, 0.9, 0.98):
            line = []
            for tag, mod in (("up", UP), ("pa", PA)):
                tot = {}
                for s in range(SEEDS):
                    for k2, v in run(mod, PHRASE, B, N, m, p, 100 + s).items():
                        tot[k2] = tot.get(k2, 0) + v
                line.append(f"{tag} exact {tot['EXACT']:3d} corrupt {tot['CORRUPT']:3d} no_end {tot['NO_END']:3d} early {tot['early']}")
            print(f"   m {m:.1f} p {p:.2f}: " + " | ".join(line))
