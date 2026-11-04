"""CPU-only test stub for unsloth + a deterministic fake 16-token "model" (no GPU is touched).

The fake model copies the test input grid (identity task). At the first generated token it
branches so DFS sees several beams; the rule uses the number of cells of the answer, which is
invariant under every view (geometry + colour permutation):
  pass A (lora seed 42):  even #cells -> p = .62 main / .25 alt1 / .12 alt2
                          odd #cells  -> p = .97 main only (a single-candidate output)
  any other lora seed:    even -> same as pass A; odd -> .80 main / .15 alt1
so min_prob 0.2 (pass A) finds {main, alt1} or {main}, and min_prob 0.1 (pass B) finds more.
"""
import hashlib
import json
import re
from types import SimpleNamespace

import numpy as np
import torch

# never initialise CUDA in tests
torch.cuda.reset_peak_memory_stats = lambda *a, **k: None
torch.cuda.max_memory_allocated = lambda *a, **k: 0
torch.cuda.empty_cache = lambda *a, **k: None
torch.cuda.synchronize = lambda *a, **k: None
torch.cuda.is_available = lambda: False

LOG = []

TOK = {"<|im_start|>": 14, "<|im_end|>": 15, "user": 11, "assistant": 12, "\n": 10}
for _d in range(10):
    TOK[str(_d)] = _d
INV = {v: k for k, v in TOK.items()}
PAT = re.compile(r"<\|im_start\|>|<\|im_end\|>|user|assistant|[0-9]|\n")


class FakeTokenizer:
    pad_token_id = 13
    mask_token = None

    def encode(self, text):
        return [TOK[m] for m in PAT.findall(text)]

    def decode(self, ids):
        return "".join(INV.get(int(i), "") for i in ids)


class FakeCache:
    def __init__(self, targets, T):
        self.targets = targets
        self.T = T
        self.n_cells = [sum(1 for t in tg if t < 10) for tg in targets]


def _logp(t, g, variant, n_cells):
    p = np.full(16, 1e-6)
    if g == 0 and t < 10:
        if n_cells % 2 == 0:
            p[t], p[(t + 1) % 10], p[(t + 2) % 10] = 0.62, 0.25, 0.12
        elif variant == 42:
            p[t] = 0.97
        else:
            p[t], p[(t + 1) % 10] = 0.80, 0.15
    else:
        p[t] = 0.9999
    p /= p.sum()
    return torch.tensor(np.log(p), dtype=torch.float32)


class FakeModel:
    device = torch.device("cpu")

    def __init__(self):
        self.variant = 42

    def named_parameters(self):
        return []

    def __call__(self, input_ids, position_ids=None, past_key_values=None, return_dict=True, use_cache=True):
        B, T = input_ids.shape
        if not use_cache:  # calc_scores: deterministic pseudo logits
            x = input_ids.float().unsqueeze(-1)
            pos = torch.arange(T).float().view(1, T, 1)
            v = torch.arange(16).float().view(1, 1, 16)
            return SimpleNamespace(logits=torch.sin(x * 0.7 + v * 1.3 + pos * 0.01) * 3, past_key_values=None)
        if past_key_values is None:  # DFS prefill (rows must have equal length)
            targets = []
            for row in input_ids.tolist():
                idx = max(i for i in range(len(row) - 2) if row[i:i + 3] == [14, 11, 10])
                end = row.index(15, idx)
                targets.append(row[idx + 3:end] + [15])
            cache = FakeCache(targets, T)
            logits = torch.zeros(B, T, 16)
            for b in range(B):
                logits[b, -1] = _logp(targets[b][0], 0, self.variant, cache.n_cells[b])
            return SimpleNamespace(logits=logits, past_key_values=cache)
        cache = past_key_values
        g = int(position_ids[0, 0]) - cache.T + 1
        logits = torch.zeros(B, 1, 16)
        for b in range(B):
            tg = cache.targets[b]
            logits[b, 0] = _logp(tg[g] if g < len(tg) else 15, g, self.variant, cache.n_cells[b])
        return SimpleNamespace(logits=logits, past_key_values=cache)


class FastLanguageModel:
    @staticmethod
    def from_pretrained(model_name=None, **kw):
        LOG.append(("from_pretrained", model_name, repr(sorted(kw.items()))))
        return FakeModel(), FakeTokenizer()

    @staticmethod
    def get_peft_model(model, **kw):
        LOG.append(("peft", repr(sorted(kw.items()))))
        model.variant = kw.get("random_state")
        return model

    @staticmethod
    def for_training(model):
        return model

    @staticmethod
    def for_inference(model):
        return model


class UnslothTrainingArguments:
    def __init__(self, **kw):
        LOG.append(("train_args", repr(sorted(kw.items()))))


class UnslothTrainer:
    def __init__(self, model=None, train_dataset=None, args=None, **kw):
        texts = list(train_dataset["text"])
        LOG.append(("ttt_data", len(texts), hashlib.sha1(json.dumps(texts).encode()).hexdigest()))
        self.accelerator = SimpleNamespace(unwrap_model=lambda m, keep_fp32_wrapper=False: m, num_processes=1)
        self.label_smoother = None

    def train(self):
        return "TrainOutput(stub)"
