# ===== CELL 1 =====
# Global wall-clock. Hidden rerun: 12h − 10 min. Interactive: 55 min on 4 debug tasks.
import os, time, json
RERUN = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN"))
T0 = time.time()
if RERUN:
    global_end_time = T0 + 12 * 3600 - 600
else:
    global_end_time = T0 + 55 * 60
print(f"rerun={RERUN} budget={(global_end_time-T0)/3600:.2f}h")
os.makedirs("/kaggle/working/logs", exist_ok=True)


# ===== CELL 2 =====
!pip uninstall -y tensorflow
import torch, sys, os, glob
print(sys.version.split()[0], "torch", torch.__version__, "gpus", torch.cuda.device_count(),
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
print("models:", glob.glob("/kaggle/input/models/*/*"), glob.glob("/kaggle/input/qwen*"))
print("utility scripts:", [p for p in sys.path if "/kaggle/usr/lib" in p][:5])


# ===== CELL 3 =====
%%writefile arc_loader.py
import json
import numpy as np
from transformers import AutoTokenizer


def convert_grid_to_string(grid) -> str:
    text = ""
    for row in grid:
        for cell in row:
            text += str(int(cell))
        text += "\n"
    return text.strip()

def is_valid_solution(guess):
    return isinstance(guess, np.ndarray) and guess.ndim == 2 and all(0 < x <= 30 for x in guess.shape)

def shuffled(data_list):
    return np.random.permutation(data_list).tolist()

def permute_mod(a, descriptor, invert=False):
    permutation = [int(i) for i in descriptor if str(i).isdigit()]
    assert sorted(permutation)==list(range(10))
    a = np.asarray(a)
    if a.ndim==3:
        if not invert: permutation = np.argsort(permutation)
        a = a[..., permutation]
    else:
        assert a.ndim==2
        if invert: permutation = np.argsort(permutation)
        a = np.asarray(permutation)[a]
    return a

def permute_rnd_all_(query):
    permutation = np.random.permutation(10).tolist()
    return 'permute' + ''.join(map(str, permutation))


class QwenFormatter:

    def __init__(self, tokenizer: AutoTokenizer):
        self.tokenizer = tokenizer

    def fmt_query(self, query) -> str:
        grid_input = convert_grid_to_string(query[0]["input"])
        return "<|im_start|>user\n" + grid_input + "<|im_end|><|im_start|>assistant\n"

    def fmt_reply(self, reply) -> str:
        return convert_grid_to_string(reply[0]) + "<|im_end|>"

    def fmt_train(self, train, last_is_challenge=False) -> str:
        if last_is_challenge:
            test = train[-1]
            train = train[:-1]
        else:
            test = None
        text = ""
        for x in train:
            grid_input = convert_grid_to_string(x["input"])
            grid_output = convert_grid_to_string(x["output"])
            text += f"<|im_start|>user\n{grid_input}<|im_end|><|im_start|>assistant\n{grid_output}<|im_end|>"
        if test is not None:
            text += self.fmt_query([test]) + self.fmt_reply([test["output"]])
        return text

    def max_new_tokens(self):
        max_sized_reply = np.zeros([30, 30], dtype=int)
        tokens = self.tokenizer.encode(self.fmt_reply([max_sized_reply]))
        return len(tokens) + 1

    def convert_tokens_to_array(self, tokens, limit_rows=30):
        if len(tokens) < 2:
            return None
        text = self.tokenizer.decode(tokens[:-1])
        try:
            lines = text.strip().split("\n")
            by_rows = [row for row in [[int(x) for x in line if x.isdigit()] for line in lines] if len(row)]
            if len(by_rows) > limit_rows:
                by_rows = by_rows[:limit_rows]
            array = np.array(by_rows, dtype=int)
            if is_valid_solution(array):
                return array
        except:
            pass
        return None


class ArcDataset:

    @staticmethod
    def forward_mod(a, key, use_perm=True):
        if a is None: return a
        for op in key.split('.')[1:]:
            if   op=='rot90':              a = np.rot90(a)
            elif op=='transpose':          a = np.swapaxes(a, 0, 1)
            elif op.startswith('permute'): a = permute_mod(a, op, invert=False) if use_perm else a
            elif op.startswith('copy'):    a = np.copy(a)
            elif op.startswith('out'):     a = a
            elif op.startswith('ex'):      a = a
            elif op.startswith('run'):     a = a
            else: raise NotImplementedError(f"Inversion of operation '{op}' unknown.")
        return a

    @staticmethod
    def invert_mod(a, key, inv_perm=True):
        if a is None: return a
        for op in key.split('.')[1:][::-1]:
            if   op=='rot90':              a = np.rot90(a, k=3)
            elif op=='transpose':          a = np.swapaxes(a, 0, 1)
            elif op.startswith('permute'): a = permute_mod(a, op, invert=True) if inv_perm else a
            elif op.startswith('copy'):    a = np.copy(a)
            elif op.startswith('out'):     a = a
            elif op.startswith('ex'):      a = a
            elif op.startswith('run'):     a = a
            else: raise NotImplementedError(f"Inversion of operation '{op}' unknown.")
        return a

    def __init__(self, queries, replies={}, keys=None, is_orig=False):
        if keys is not None: keys = [k for k in keys if k is not None]
        self.queries = queries if keys is None else {k: queries[k] for k in keys}
        self.replies = replies if keys is None else {k: replies[k] for k in keys if k in replies}
        self.is_orig = is_orig
        self.keys = sorted(queries.keys()) if keys is None else keys
        self.transposed_dataset = None

    def change_keys(self, keys, keep_flags=False):
        flags = dict(is_orig=self.is_orig) if keep_flags else {}
        return self.__class__(queries=self.queries, replies=self.replies, keys=keys, **flags)

    @classmethod
    def from_file(cls, queries_file, keys=None):
        with open(queries_file) as f:
            queries = f.read()
        return cls(
            queries=json.loads(queries),
            is_orig=True,
            keys=keys,
        )

    def load_replies(self, replies_file):
        print(f"*** Load solutions from '{replies_file}'...")
        with open(replies_file) as f: replies = f.read()
        replies_parsed = json.loads(replies)
        self.replies = {k: replies_parsed[k] for k in self.keys}
        return self

    def split_multi_replies(self):
        key_indices = [(k, i) for k in self.keys for i in range(len(self.queries[k]['test']))]
        return self.__class__(
            keys=[f'{k}_{i}' for k, i in key_indices],
            queries={f'{k}_{i}': {'train': self.queries[k]['train'], 'test': [self.queries[k]['test'][i]]} for k, i in key_indices},
            replies={f'{k}_{i}': [self.replies[k][i]] for k, i in key_indices if k in self.replies},
        )

    def shuffled(self):
        return self.__class__(queries=self.queries, replies=self.replies, keys=shuffled(self.keys))

    def append(*datasets):
        return datasets[0].__class__(
            queries={k: v for d in datasets for k, v in d.queries.items()},
            replies={k: v for d in datasets for k, v in d.replies.items()},
            keys   =[k    for d in datasets for k    in d.keys           ],
        )

    def mod_single(self, mod_func, descriptor, i, keep_key, inputs_only):
        queries = {}
        replies = {}
        keys    = []
        for k0 in self.keys:
            desc = (('copy{i}' if mod_func is np.copy else mod_func.__name__) if descriptor is None else descriptor if isinstance(descriptor, str) else descriptor(self.queries[k0])).format(i=i)
            func = lambda a, d: np.asarray(mod_func(a) if descriptor is None else mod_func(a, d)).tolist()
            k1 = k0 if keep_key else f"{k0}.{'I' if inputs_only else ''}{desc}"
            keys.append(k1)
            queries[k1] = {m: [{t: (func(a, desc) if t=='input' or not inputs_only else a) for t, a in x.items()} for x in e] for m, e in self.queries[k0].items()}
            if k0 in self.replies:
                replies[k1] = [func(a, desc) for a in self.replies[k0]]
        ret = self.__class__(queries=queries, replies=replies, keys=keys)
        return ret

    def mod(self, mod_func, descriptor=None, n=1, stack=None, keep=False, keep_key=False, shuffle=False, join=True, inputs_only=False):
        assert not (keep and keep_key)
        cur = self
        ret = [cur.shuffled() if shuffle else cur] if keep else []
        if stack is None: stack = mod_func.__name__.startswith('rot')
        for i in range(n):
            cur = (cur if stack else self).mod_single(mod_func, descriptor, i=i, keep_key=keep_key, inputs_only=inputs_only)
            ret.append(cur.shuffled() if shuffle else cur)
        return self.__class__.append(*ret) if join else ret

    def get(self, key, formatter: QwenFormatter):
        train = formatter.fmt_train(self.queries[key]['train'])
        query = formatter.fmt_query(self.queries[key]['test'])
        reply = formatter.fmt_reply(self.replies[key]) if key in self.replies else ''
        text = train+query+reply if reply else formatter.fmt_train(self.queries[key]['train'], last_is_challenge=True)
        return dict(key=key, train=train, query=query, reply=reply, input=train+query, text=text)

    def as_list(self, formatter: QwenFormatter):
        return [self.get(key, formatter) for key in self.keys]

    def get_length(self, key, formatter: QwenFormatter, name, max_of_transposed=False):
        if formatter is None:
            if   name=='input': return sum(np.prod(np.shape(v)) for v3 in self.queries[key].values() for v2 in v3 for v in v2.values())
            elif name=='reply': return sum(np.prod(np.shape(v)) for v in self.replies[key])
            else: assert False
        else:
            datasets = [self]
            if max_of_transposed:
                if self.transposed_dataset is None: self.transposed_dataset = self.mod(np.transpose, keep=False, keep_key=True)
                datasets.append(self.transposed_dataset)
            return max(len(formatter.tokenizer.encode(ds.get(key, formatter=formatter)[name])) for ds in datasets)

    def cut_to_len(self, formatter, name, max_len, from_end=False):
        temp_ds = self.change_keys(self.keys)
        new_keys = []
        new_queries = {}
        new_replies = {}
        for key in self.keys:
            reply = temp_ds.replies.get(key)
            while max_len<temp_ds.get_length(key, formatter=formatter, name=name):
                query = temp_ds.queries[key]
                if not key.split('.')[-1].startswith('ex'):
                    key = f"{key}.ex{''.join(map(str, range(len(query['train']))))}"
                key_split = key.split('.')
                assert key_split[-1].startswith('ex')
                key = '.'.join(key_split[:-1] + [f'ex{key_split[-1][2:-1] if from_end else key_split[-1][3:]}'])
                temp_ds.queries[key] = {k: ((v[:-1] if from_end else v[1:]) if k=='train' else v) for k, v in query.items()}
                if reply is not None:
                    temp_ds.replies[key] = reply
            new_keys.append(key)
            new_queries[key] = temp_ds.queries[key]
            if reply is not None: new_replies[key] = reply
        return self.__class__(keys=new_keys, queries=new_queries, replies=new_replies)
    
    def shuffle_ex(self, perm=None, keep_max=None):
        new_keys = []
        new_queries = {}
        new_replies = {}
        for key in self.keys:
            n = len(self.queries[key]['train'])
            p = np.random.permutation(n) if perm is None else perm
            if keep_max is not None: p = p[:keep_max]
            new_key = f'{key}.ex' + ('-' if (p.max()>9) else '').join(map(str, p.tolist()))
            new_keys.append(new_key)
            new_queries[new_key] = {k: (np.array(v, dtype=object)[p].tolist() if k=='train' else v) for k, v in self.queries[key].items()}
            if key in self.replies: new_replies[new_key] = self.replies[key]
        return self.__class__(queries=new_queries, replies=new_replies, keys=new_keys)

    def augment(self, n=1, shfl_keys=False, seed=42):
        np.random.seed(seed)
        d = self
        d = d.mod(np.transpose, keep=True)
        d = d.mod(np.rot90, n=3, keep=True)
        d = d.mod(permute_mod, permute_rnd_all_, n=n, shuffle=shfl_keys, keep=False)
        d = d.shuffle_ex()
        return d

    def get_submission(self, results=None):
        assert self.is_orig==True, 'Must be run on original dataset.'
        submission = {k: [{f'attempt_{i+1}': [[0]] for i in range(2)} for _ in range(len(self.queries[k]['test']))] for k in self.keys}
        if results is not None: self.fill_submission(results, submission)
        return submission

    @staticmethod
    def fill_submission(results, submission):
        print(f'*** Generating submission for {len(results)} outputs...')
        for k, v in results.items():
            base_id, base_nr = k.split('_')
            target_dict = submission[base_id][int(base_nr)]
            for i, g in enumerate(v[:len(target_dict)]):
                target_dict[f'attempt_{i+1}'] = g.tolist()

    def validate_submission(self, submission):
        assert self.is_orig==True, 'Must be run on original dataset.'
        score = 0
        for k, v in self.replies.items():
            for i, r in enumerate(v):
                for attempt in ['attempt_1', 'attempt_2']:
                    if np.array_equal(r, submission[k][i][attempt]):
                        score += 1 / len(v)
                        break
        return score


# ===== CELL 4 =====
%%writefile arc_decoder.py
import os
import bz2
import pickle
import numpy as np

def hashable(guess):
    return tuple(map(tuple, guess))

def score_sum(guesses, getter):
    guess_list = list(guesses.values())
    scores = {}
    for g in guess_list:
        h = hashable(g["solution"])
        x = scores[h] = scores.get(h, [[], g["solution"]])
        x[0].append(g)
    scores = [(getter(sc), o) for sc, o in scores.values()]
    scores = sorted(scores, key=(lambda x: x[0]), reverse=True)
    ordered_outputs = [x[-1] for x in scores]
    return ordered_outputs

def getter_full_probmul_3(guesses, baseline=3):
    inf_score = np.sum([baseline-g["beam_score"] for g in guesses])
    aug_score = np.mean([np.sum([baseline-s for s in g["score_aug"]]) for g in guesses])
    return inf_score + aug_score

def score_full_probmul_3(guesses):
    return score_sum(guesses, getter_full_probmul_3)

def getter_kgmon(guesses):
    inf_score = len(guesses)
    aug_score = np.mean([np.mean(g["score_aug"]) for g in guesses])
    return inf_score - aug_score

def score_kgmon(guesses):
    return score_sum(guesses, getter_kgmon)


selection_algorithms = [
    score_full_probmul_3,
    score_kgmon,
]


def _valid_sample(sample):
    try:
        sol = np.asarray(sample["solution"])
        if sol.ndim != 2 or sol.size == 0 or sol.shape[0] > 30 or sol.shape[1] > 30:
            return False
        if not np.issubdtype(sol.dtype, np.integer):
            return False
        if sol.min() < 0 or sol.max() > 9:
            return False
        if not np.isfinite(sample["beam_score"]):
            return False
        if not len(sample["score_aug"]) or not np.all(np.isfinite(sample["score_aug"])):
            return False
        return True
    except Exception:
        return False


class ArcDecoder:

    def __init__(self, dataset, n_guesses):
        self.dataset = dataset
        self.n_guesses = n_guesses
        self.decoded_results = {}
        try:
            self.valid_keys = set(dataset.keys)
        except Exception:
            self.valid_keys = None

    def load_decoded_results(self, store, run_name=""):
        if not os.path.isdir(store):
            print(f"*** No decoded results at {store}")
            return 0
        n_files = n_samples = n_bad = 0
        for key in os.listdir(store):
            try:
                with bz2.BZ2File(os.path.join(store, key)) as f:
                    outputs = pickle.load(f)
            except Exception as e:
                print(f"*** Skipping corrupt shard {key}: {e}")
                n_bad += 1
                continue
            n_files += 1
            base_key = key.split(".")[0]
            if self.valid_keys is not None and base_key not in self.valid_keys:
                n_bad += 1
                continue
            for i, sample in enumerate(outputs):
                if not _valid_sample(sample):
                    n_bad += 1
                    continue
                self.decoded_results.setdefault(base_key, {})[f"{key}{run_name}.out{i}"] = sample
                n_samples += 1
        print(f"*** Loaded {n_files} shards / {n_samples} samples from {store} (skipped {n_bad})")
        return n_samples

    def candidate_stats(self):
        """Per output key: number of unique candidate grids and number of samples."""
        stats = {}
        for bk, v in self.decoded_results.items():
            uniq = {hashable(g["solution"]) for g in v.values()}
            stats[bk] = dict(unique=len(uniq), samples=len(v))
        return stats

    def run_selection_algo(self, selection_algorithm=score_kgmon):
        return {bk: selection_algorithm({k: g for k, g in v.items()}) for bk, v in self.decoded_results.items()}

    def benchmark_selection_algos(self):
        print("*** Benchmark selection algorithms...")

        labels = {}
        num_tasks_per_puzzle = {}
        num_solved_keys = 0
        num_total_keys = 0

        correct_beam_scores = []

        for basekey, basevalues in self.decoded_results.items():

            mult_key, mult_sub = basekey.split("_")
            num_tasks_per_puzzle[mult_key] = max(num_tasks_per_puzzle.get(mult_key, 0), int(mult_sub) + 1)

            labels[basekey] = correct_solution = self.dataset.replies[basekey][0]

            for subkey, sample in basevalues.items():

                solution = sample["solution"]
                beam_score = sample["beam_score"]
                aug_mean = np.mean(sample["score_aug"])

                if np.shape(correct_solution) != np.shape(solution):
                    corr_str = "bad_xy_size"
                elif np.array_equal(correct_solution, solution):
                    corr_str = "ALL_CORRECT"
                    num_solved_keys += 1
                    correct_beam_scores.append(beam_score)
                else:
                    corr_str = "bad_content"

                output_len = f"{solution.shape[0]}x{solution.shape[1]}"

                if corr_str == "ALL_CORRECT":
                    print(f"{corr_str}:{beam_score:8.5f} - {aug_mean:8.5f} {output_len:5s} [{subkey}]")
                num_total_keys += 1

        print(f" subkeys: {num_solved_keys}/{num_total_keys}")
        if correct_beam_scores:
            print(f" avg correct beam score: {np.mean(correct_beam_scores):8.5f}")
            print(f" max correct beam score: {np.max(correct_beam_scores):8.5f}")

        num_puzzles = len(num_tasks_per_puzzle)

        for selection_algorithm in selection_algorithms:
            name = selection_algorithm.__name__
            selected = self.run_selection_algo(selection_algorithm)
            correct_puzzles = {k for k, v in selected.items() if any(np.array_equal(guess, labels[k]) for guess in v[:self.n_guesses])}
            print(correct_puzzles)
            score = sum(1/num_tasks_per_puzzle[k.split("_")[0]] for k in correct_puzzles)
            print(f" acc: {score:5.1f}/{num_puzzles:3} ('{name}')")


# ===== CELL 5 =====
%%writefile arc_solver.py
from unsloth import FastLanguageModel, UnslothTrainingArguments, UnslothTrainer
from arc_loader import ArcDataset, QwenFormatter

import gc
import os
import io
import time
import zlib
import torch
import numpy as np
from tqdm import tqdm
from datasets import Dataset
from collections import defaultdict

from typing import Any, Union
from transformers import DataCollatorForLanguageModeling

import logging
from contextlib import redirect_stdout, redirect_stderr

from peft import get_peft_model_state_dict, set_peft_model_state_dict

import bz2
import pickle
import traceback

logging.disable(logging.WARNING)

# ---------------------------------------------------------------------------
# Run configuration (all overridable through environment variables so the
# same solver can run the LB-proven primary pass and a wider secondary pass).
# Defaults == the public LB 33.89 NVARC configuration.
# ---------------------------------------------------------------------------
def _env(name, default, cast):
    v = os.getenv(name)
    return cast(v) if v not in (None, "") else default

CFG = dict(
    model_path      = _env("ARC_MODEL_PATH", "", str),
    out_dir         = _env("ARC_OUT_DIR", "/kaggle/inference_outputs", str),
    lora_seed       = _env("ARC_LORA_SEED", 42, int),
    train_aug_seed  = _env("ARC_TRAIN_AUG_SEED", 1, int),
    n_train_aug     = _env("ARC_N_TRAIN_AUG", 16, int),     # x8 geometries = 128 sequences
    num_epochs      = _env("ARC_EPOCHS", 1, int),
    learning_rate   = _env("ARC_LR", 5e-5, float),
    eval_aug_seed   = _env("ARC_EVAL_AUG_SEED", 2, int),
    n_eval_aug      = _env("ARC_N_EVAL_AUG", 2, int),       # x8 geometries = 16 decoded views
    min_prob        = _env("ARC_MIN_PROB", 0.2, float),     # DFS cumulative prob threshold
    dfs_window      = _env("ARC_DFS_WINDOW", 540.0, float), # seconds per DFS call
    task_cap        = _env("ARC_TASK_CAP", 1200.0, float),  # seconds per task (decode phase)
    score_seed_off  = _env("ARC_SCORE_SEED_OFFSET", 0, int),
    decode_batch    = _env("ARC_DECODE_BATCH", 4, int),
)

ARC_VOCAB = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "Ċ": 10,
    "<|im_end|>": 15,
}

ARC_TOKENS = list(ARC_VOCAB.values())
USER_TOKEN_ID = 11
ASSISTANT_TOKEN_ID = 12
PAD_ID = 13
EOS_ID = 15


def resolve_model_dir():
    if CFG["model_path"] and os.path.isdir(CFG["model_path"]):
        return CFG["model_path"]
    candidates = [
        "/kaggle/input/models/sorokin/qwen3_4b_grids15_sft139/transformers/bfloat16/1",
        "/kaggle/input/qwen3_4b_grids15_sft139/transformers/bfloat16/1",
        "/kaggle/input/models/sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1",
    ]
    for c in candidates:
        if os.path.isfile(os.path.join(c, "config.json")):
            return c
    import glob
    for c in glob.glob("/kaggle/input/**/config.json", recursive=True):
        d = os.path.dirname(c)
        if "grids15" in d and os.path.isfile(os.path.join(d, "tokenizer.json")):
            return d
    raise FileNotFoundError("qwen3_4b_grids15_sft139 model directory not found under /kaggle/input")


def stable_seed(key, offset=0):
    return (zlib.crc32(key.encode("utf-8")) + offset) % (1024 ** 2)


class UnslothFixedTrainer(UnslothTrainer):

    # Issue https://github.com/unslothai/unsloth/issues/2435

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """Fixed compute_loss that handles Unsloth's view tensor issue"""
        if self.label_smoother is not None and "labels" in inputs:
            labels = inputs.pop("labels")
        else:
            labels = None
        outputs = model(**inputs)
        if labels is not None:
            unwrapped_model = self.accelerator.unwrap_model(model)
            if hasattr(unwrapped_model, "_get_name") and "unsloth" in unwrapped_model._get_name().lower():
                loss = self.label_smoother(outputs, labels, shift_labels=True)
            else:
                loss = self.label_smoother(outputs, labels)
        else:
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]
        if hasattr(loss, "clone"):
            loss = loss.clone()
        if self.accelerator.num_processes > 1:
            loss = loss * self.accelerator.num_processes
        return (loss, outputs) if return_outputs else loss


class QwenDataCollatorForCompletionOnlyLM(DataCollatorForLanguageModeling):

    def torch_call(self, examples: list[Union[list[int], Any, dict[str, Any]]]) -> dict[str, Any]:
        batch = super().torch_call(examples)
        for i in range(len(examples)):
            labels = batch["input_ids"][i].clone()
            user_start_idx = np.where(labels == USER_TOKEN_ID)[0].tolist()
            assistant_start_idx = np.where(labels == ASSISTANT_TOKEN_ID)[0].tolist()
            start_idx = sorted(user_start_idx + assistant_start_idx)
            end_idx = np.where(labels == EOS_ID)[0]
            batch["labels"][i, :] = -100
            for j, (start, end) in enumerate(zip(start_idx, end_idx)):
                assert start < end
                if j % 2 == 1:
                    start += 2
                    end += 1
                    batch["labels"][i, start:end] = labels[start:end]
        return batch


# Throughput patch (algebraically identical to the baseline): only the 12
# ARC-token NLL values are moved to the CPU instead of the whole vocabulary.
_ARC_TOKEN_ID_CACHE = {}


def _arc_token_ids(device):
    key = str(device)
    token_ids = _ARC_TOKEN_ID_CACHE.get(key)
    if token_ids is None:
        token_ids = torch.tensor(ARC_TOKENS, dtype=torch.long, device=device)
        _ARC_TOKEN_ID_CACHE[key] = token_ids
    return token_ids


def turbo_dfs(model, logits, max_new_tokens, max_score, scores, pos, cache, start_time, end_time, dfs_window) -> dict:

    n = logits.size(0)

    logits_f = logits.float()
    token_ids = _arc_token_ids(logits.device)
    arc_logits = logits_f.index_select(-1, token_ids)
    nll = (
        torch.as_tensor(scores, dtype=torch.float32, device=logits.device).view(n, 1)
        + torch.logsumexp(logits_f, dim=-1, keepdim=True)
        - arc_logits
    ).cpu()

    suffixes = defaultdict(list)

    candidates = dict()

    for i in range(n):
        candidates[i] = []
        for token_idx, t in enumerate(ARC_TOKENS):
            score = nll[i, token_idx].item()
            if score < max_score:
                if t == EOS_ID:
                    suffixes[i].append((score, [t]))
                elif max_new_tokens > 1:
                    candidates[i].append((score, t))

    for i in range(n):
        candidates[i] = sorted(candidates[i], key=lambda x:x[0])

    while time.time() - start_time < dfs_window and time.time() < end_time:

        batch_tokens = []
        batch_scores = []
        num_alive_beams = 0

        for i in range(n):
            if len(candidates[i]) == 0:
                batch_tokens.append(PAD_ID)
                batch_scores.append(1000)
            else:
                score, t = candidates[i].pop(0)
                batch_tokens.append(t)
                batch_scores.append(score)
                num_alive_beams += 1

        if num_alive_beams == 0:
            break

        outputs = model(
            input_ids=torch.tensor(batch_tokens, device=model.device, dtype=torch.long).view(-1, 1),
            position_ids=torch.full((n, 1), pos, device=model.device),
            past_key_values=cache,
            return_dict=True,
            use_cache=True,
        )

        next_suffixes = turbo_dfs(
            model,
            logits=outputs.logits[:, -1],
            max_new_tokens=max_new_tokens-1,
            max_score=max_score,
            scores=batch_scores,
            pos=pos+1,
            cache=outputs.past_key_values,
            start_time=start_time,
            end_time=end_time,
            dfs_window=dfs_window,
        )

        for batch_id, beams in next_suffixes.items():
            for score, suffix_tokens in beams:
                suffix_tokens.insert(0, batch_tokens[batch_id])
                suffixes[batch_id].append((score, suffix_tokens))

    return suffixes


@torch.no_grad()
def inference_turbo_dfs(model, prefix_tokens, max_new_tokens, max_score, end_time, dfs_window):
    input_ids = torch.tensor(prefix_tokens, device=model.device, dtype=torch.long)
    outputs = model(input_ids=input_ids, return_dict=True, use_cache=True)
    suffixes = turbo_dfs(
        model,
        logits=outputs.logits[:, -1],
        max_new_tokens=max_new_tokens,
        max_score=max_score,
        scores=[0.0] * input_ids.size(0),
        pos=input_ids.size(1),
        cache=outputs.past_key_values,
        start_time=time.time(),
        end_time=end_time,
        dfs_window=dfs_window,
    )
    result = []
    for batch_id, beams in suffixes.items():
        sorted_beams = sorted(beams, key=lambda x:x[0])
        result.append((batch_id, sorted_beams))
    return result


@torch.no_grad()
def calc_scores(queries, answers, tokenizer, model):
    batch_query_tokens = []
    batch_answer_tokens = []
    batch_tokens = []
    batch_lengths = []
    for query, answer in zip(queries, answers):
        query_tokens = tokenizer.encode(query)
        answer_tokens = tokenizer.encode(answer)
        tokens = query_tokens + answer_tokens
        batch_query_tokens.append(query_tokens)
        batch_answer_tokens.append(answer_tokens)
        batch_tokens.append(tokens)
        batch_lengths.append(len(tokens))
    max_len = max(batch_lengths)
    padded_tokens = []
    for tokens in batch_tokens:
        padded = tokens + [PAD_ID] * (max_len - len(tokens))
        padded_tokens.append(padded)
    input_ids = torch.tensor(padded_tokens, device=model.device, dtype=torch.long)

    outputs = model(input_ids=input_ids, return_dict=True, use_cache=False)
    batch_logits = outputs.logits.float()
    batch_log_norm = torch.logsumexp(batch_logits, dim=-1)
    result = []
    for row_id, (query_tokens, answer_tokens) in enumerate(zip(batch_query_tokens, batch_answer_tokens)):
        query_length = len(query_tokens)
        answer_length = len(answer_tokens)
        positions = torch.arange(
            query_length - 1,
            query_length - 1 + answer_length,
            device=model.device,
        )
        target_tokens = torch.tensor(answer_tokens, device=model.device, dtype=torch.long)
        answer_log_probs = (
            batch_logits[row_id, positions, target_tokens]
            - batch_log_norm[row_id, positions]
        )
        result.append(-answer_log_probs.sum().item())
    return result


def make_view_batches(eval_ds, n_perm, batch_size):
    """Group decoded views into batches. With n_perm=2 / batch_size=4 this is
    byte-for-byte the baseline batching ([id,rot180],[rot90,rot270],[T,T.rot180],[T.rot90,T.rot270])."""
    test_id_to_subkeys = defaultdict(list)
    for subkey in sorted(eval_ds.keys):
        test_id = subkey.split(".")[0].split("_")[1]
        test_id_to_subkeys[test_id].append(subkey)
    # sorted geometry order: 0 id, 1 rot90, 2 rot180, 3 rot270, 4 T, 5 T.rot90, 6 T.rot180, 7 T.rot270
    groups_a = [0, 2, 1, 3]          # untransposed geometries
    groups_b = [4, 6, 5, 7]          # transposed geometries
    batches = []
    for geos in (groups_a, groups_b):
        for test_id, subkeys in test_id_to_subkeys.items():
            if n_perm == 2 and batch_size == 4:
                # exact baseline batches: [id,rot180], [rot90,rot270], ...
                for a, b in ((geos[0], geos[1]), (geos[2], geos[3])):
                    batches.append(subkeys[a*n_perm:(a+1)*n_perm] + subkeys[b*n_perm:(b+1)*n_perm])
            else:
                views = []
                for g in geos:
                    views.extend(subkeys[g*n_perm:(g+1)*n_perm])
                for i in range(0, len(views), batch_size):
                    batches.append(views[i:i+batch_size])
    return batches


def worker(rank, queue, end_time, test_path=None):

    rerun_mode = os.getenv("KAGGLE_IS_COMPETITION_RERUN")

    peft_params = dict(
        r=256,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "embed_tokens", "lm_head"],
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing=False,
        random_state=CFG["lora_seed"],
        use_rslora=True,
        loftq_config=None,
    )

    train_args = dict(
        per_device_eval_batch_size=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        num_train_epochs=CFG["num_epochs"],
        warmup_steps=0,
        warmup_ratio=0.1,
        max_grad_norm=1.0,
        learning_rate=CFG["learning_rate"],
        optim="adamw_torch",
        weight_decay=0.0,
        lr_scheduler_type="cosine",
        seed=CFG["lora_seed"],
        report_to="none",
        save_strategy="no",
        eval_strategy="no",
        logging_strategy="no",
        fp16=False,
        bf16=True,
        fsdp="",
        ddp_find_unused_parameters=False,
        dataloader_num_workers=0,
        gradient_checkpointing=False,
    )

    max_seq_length = 8192

    model_dir = resolve_model_dir()
    print(f"[Rank {rank}] model dir: {model_dir}")
    print(f"[Rank {rank}] config: {CFG}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_dir,
        full_finetuning=False,
        load_in_4bit=False,
        local_files_only=True,
        use_gradient_checkpointing=False,
        max_seq_length=max_seq_length,
    )

    model = FastLanguageModel.get_peft_model(model, **peft_params)

    for name, param in model.named_parameters():
        if param.dtype == torch.float32:
            param.data = param.data.to(torch.bfloat16)

    default_weights = get_peft_model_state_dict(model, adapter_name="default")
    default_weights = {k: v.clone().detach() for k, v in default_weights.items()}

    collator = QwenDataCollatorForCompletionOnlyLM(
        tokenizer=tokenizer,
        mlm=False,
    )

    formatter = QwenFormatter(tokenizer=tokenizer)

    max_new_tokens = formatter.max_new_tokens()

    max_score = -np.log(CFG["min_prob"])

    if test_path is None:
        if rerun_mode:
            test_path = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json"
        else:
            test_path = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json"

    arc_test_set = ArcDataset.from_file(test_path)

    dir_outputs = CFG["out_dir"]
    os.makedirs(dir_outputs, exist_ok=True)

    while True:

        if time.time() > end_time:
            print(f"[Rank {rank}] stop!")
            break

        key = queue.get()
        if key is None:
            break

        start_time = time.time()

        try:
            torch.cuda.reset_peak_memory_stats()

            set_peft_model_state_dict(
                model,
                default_weights.copy(),
                adapter_name="default",
            )

            model = FastLanguageModel.for_training(model)

            puzzle_ds = arc_test_set.change_keys([key])

            train_ds = puzzle_ds.augment(n=CFG["n_train_aug"], shfl_keys=True, seed=CFG["train_aug_seed"])
            train_ds = train_ds.cut_to_len(formatter=formatter, name="text", max_len=max_seq_length)

            with io.StringIO() as buf, redirect_stdout(buf), redirect_stderr(buf):

                trainer = UnslothFixedTrainer(
                    model=model,
                    tokenizer=tokenizer,
                    data_collator=collator,
                    train_dataset=Dataset.from_list(train_ds.as_list(formatter)),
                    dataset_text_field="text",
                    max_seq_length=max_seq_length,
                    args=UnslothTrainingArguments(**train_args),
                )

                stats = trainer.train()

                model = trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)

                del trainer

            model = FastLanguageModel.for_inference(model)

            gc.collect()
            torch.cuda.empty_cache()

            memory_allocated = torch.cuda.max_memory_allocated() // 1024**2
            print(f"[Rank {rank}] allocated {memory_allocated}MB for training")

            torch.cuda.reset_peak_memory_stats()

            print(f"[Rank {rank}] training stats for puzzle {key}: {stats}")

            puzzle_ds_multi = puzzle_ds.split_multi_replies()

            eval_ds = puzzle_ds_multi.augment(n=CFG["n_eval_aug"], seed=CFG["eval_aug_seed"])
            eval_ds = eval_ds.cut_to_len(formatter=formatter, name="input", max_len=max_seq_length-max_new_tokens)

            batches = make_view_batches(eval_ds, CFG["n_eval_aug"], CFG["decode_batch"])

            with torch.inference_mode():

                known_scores = {}

                for subkeys in batches:

                    spend_time = time.time() - start_time
                    if spend_time > CFG["task_cap"] or time.time() > end_time:
                        print(f"[Rank {rank}] timeout after {spend_time:.1f}s for puzzle {key}")
                        break

                    print(f"[Rank {rank}] decoding {subkeys}")

                    tokens = []
                    for subkey in subkeys:
                        data = eval_ds.get(subkey, formatter)
                        tokens.append(tokenizer.encode(data["input"]))

                    dfs_result = inference_turbo_dfs(model, tokens, max_new_tokens, max_score, end_time, CFG["dfs_window"])

                    for subkey_id, scored_beams in dfs_result:

                        subkey = subkeys[subkey_id]
                        bk = subkey.split(".")[0]
                        decoded_result = []

                        for beam_score, tokens_ in scored_beams:

                            array = formatter.convert_tokens_to_array(tokens_)
                            if array is None:
                                continue

                            solution = puzzle_ds_multi.invert_mod(array, subkey, inv_perm=True)

                            grid_id = (bk, tuple(map(tuple, solution)))

                            if grid_id in known_scores:
                                augmented_scores = known_scores[grid_id]
                            else:
                                print(f"[Rank {rank}] scoring {subkey} #{len(decoded_result)}")
                                aug_dataset = ArcDataset(
                                    keys=[bk],
                                    queries={bk: puzzle_ds_multi.queries.get(bk)},
                                    replies={bk: [solution.tolist()]},
                                )
                                aug_dataset = aug_dataset.augment(seed=stable_seed(bk, CFG["score_seed_off"]))
                                aug_dataset = aug_dataset.cut_to_len(formatter=formatter, name="input", max_len=max_seq_length-max_new_tokens)
                                aug_queries = []
                                aug_answers = []
                                for augmented_sample in aug_dataset.as_list(formatter):
                                    aug_queries.append(augmented_sample["input"])
                                    aug_answers.append(augmented_sample["reply"])
                                augmented_scores1 = calc_scores(aug_queries[:4], aug_answers[:4], tokenizer, model)
                                augmented_scores2 = calc_scores(aug_queries[4:], aug_answers[4:], tokenizer, model)
                                augmented_scores = augmented_scores1 + augmented_scores2
                                known_scores[grid_id] = augmented_scores

                            decoded_result.append({
                                "beam_score": beam_score,
                                "score_aug": augmented_scores,
                                "solution": solution,
                            })

                        if len(decoded_result):
                            with bz2.BZ2File(os.path.join(dir_outputs, subkey), "w") as f:
                                pickle.dump(decoded_result, f)

            memory_allocated = torch.cuda.max_memory_allocated() // 1024**2
            print(f"[Rank {rank}] allocated {memory_allocated}MB for inference")

        except Exception as e:
            print(f"[Rank {rank}] ERROR on puzzle {key}: {type(e).__name__}: {e}")
            traceback.print_exc()
            try:
                model = FastLanguageModel.for_inference(model)
            except Exception:
                pass
            gc.collect()
            torch.cuda.empty_cache()
            if isinstance(e, torch.cuda.OutOfMemoryError):
                torch.cuda.synchronize()

        spend_time = time.time() - start_time
        print(f"[Rank {rank}] finished {key} in {spend_time:.1f}s")


# ===== CELL 6 =====
%%writefile starter.py
import os
import sys
import time
import json
import torch
import argparse
import traceback
import torch.multiprocessing as mp


def local_worker(rank, queue, end_time, test_path, marker_dir):

    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)

    torch.set_default_device("cpu")

    # Serialize the unsloth import/patching across workers (baseline behaviour),
    # but never wait forever for a dead predecessor.
    if rank > 0:
        waited = 0
        while not os.path.exists(os.path.join(marker_dir, f"worker{rank-1}")) and waited < 900:
            time.sleep(5)
            waited += 5

    from arc_solver import worker

    with open(os.path.join(marker_dir, f"worker{rank}"), "w") as f:
        f.write("Ok")

    print(f"[Rank {rank}] start!")

    attempts = 0
    while attempts < 2 and time.time() < end_time:
        attempts += 1
        try:
            worker(rank, queue, end_time, test_path=test_path)
            break
        except Exception as e:
            print(f"[Rank {rank}] worker crashed ({type(e).__name__}: {e}); attempt {attempts}")
            traceback.print_exc()
            try:
                import gc
                gc.collect()
                torch.cuda.empty_cache()
            except Exception:
                pass
            if attempts >= 2:
                print(f"[Rank {rank}] giving up.")

    print(f"[Rank {rank}] done!")


def estimated_work(task):
    """Rough cost proxy: tokens of all train pairs (TTT + context) plus an estimate of
    the decoded output sizes. Cheap tasks first => the deadline truncates the most
    expensive (and least likely to be solved) tail."""
    def ntok(g):
        return len(g) * (len(g[0]) + 1)
    train_tokens = sum(ntok(p["input"]) + ntok(p["output"]) for p in task["train"])
    ratios = [ntok(p["output"]) / max(1, ntok(p["input"])) for p in task["train"]]
    ratios.sort()
    ratio = ratios[len(ratios) // 2]
    test_tokens = sum(ntok(t["input"]) * (1 + ratio) for t in task["test"])
    return train_tokens * 16 + test_tokens * 8 * len(task["test"])


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--end-time", type=float, default=0.0)
    parser.add_argument("--keys-file", type=str, default="")
    parser.add_argument("--nprocs", type=int, default=0)
    parser.add_argument("--order", type=str, default="cheap", choices=["cheap", "sorted", "file"])
    parser.add_argument("--test-path", type=str, default="")
    parser.add_argument("--marker-dir", type=str, default="/kaggle/working/markers")
    args, _ = parser.parse_known_args()

    rerun_mode = os.getenv("KAGGLE_IS_COMPETITION_RERUN")

    if args.test_path:
        test_path = args.test_path
    elif rerun_mode:
        test_path = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json"
    else:
        test_path = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json"

    with open(test_path, "r") as f:
        data = json.load(f)

    skip_ttt = set()
    if os.path.exists("/kaggle/working/skip_ttt.json"):
        with open("/kaggle/working/skip_ttt.json") as f:
            skip_ttt = set(json.load(f))

    if args.keys_file:
        with open(args.keys_file) as f:
            keys = [k for k in json.load(f) if k in data]
    else:
        keys = sorted(data.keys())
        if not rerun_mode:
            debug_keys = os.getenv("ARC_DEBUG_KEYS", "0934a4d8,36a08778,981571dc,aa4ec2a5").split(",")
            keys = [k for k in keys if k in debug_keys]

    n_skip = 0
    kept = []
    for k in keys:
        if k in skip_ttt:
            n_skip += 1
            continue
        kept.append(k)
    keys = kept

    if args.order == "cheap":
        keys = sorted(keys, key=lambda k: estimated_work(data[k]))
    elif args.order == "sorted":
        keys = sorted(keys)

    nprocs = args.nprocs or min(4, torch.cuda.device_count())
    os.makedirs(args.marker_dir, exist_ok=True)
    for f_ in os.listdir(args.marker_dir):
        try:
            os.remove(os.path.join(args.marker_dir, f_))
        except Exception:
            pass

    print(f"[starter] {len(keys)} tasks, {nprocs} workers, order={args.order}, "
          f"skip_ttt={n_skip}, budget={(args.end_time - time.time())/60:.1f} min, test_path={test_path}")

    queue = mp.Manager().Queue()
    for key in keys:
        queue.put(key)
    for _ in range(nprocs):
        queue.put(None)

    try:
        mp.spawn(local_worker, args=(queue, args.end_time, test_path, args.marker_dir), nprocs=nprocs)
    except Exception as e:
        print(f"[starter] spawn finished with error: {type(e).__name__}: {e}")
        traceback.print_exc()
    print("[starter] finished.")


# ===== CELL 7 =====
%%writefile submit_finalize.py
"""Identity fallbacks + schema check for NVARC+ submissions."""
from __future__ import annotations

import json
from typing import Any


def apply_identity_fallbacks(submission: dict[str, Any], queries: dict[str, Any]) -> int:
    n_fallback = 0
    for k in queries:
        for i, t in enumerate(queries[k]["test"]):
            e = submission[k][i]
            for a in ("attempt_1", "attempt_2"):
                g = e.get(a)
                ok = isinstance(g, list) and len(g) > 0 and all(
                    isinstance(r, list) and len(r) == len(g[0]) and len(r) > 0 for r in g
                )
                if not ok or g == [[0]]:
                    if a == "attempt_1":
                        e[a] = [[int(x) for x in row] for row in t["input"]]
                        n_fallback += 1
                    else:
                        e[a] = e[a] if (ok and g != [[0]]) else [[0]]
            if e["attempt_2"] == e["attempt_1"]:
                e["attempt_2"] = [[0]]
            e["attempt_1"] = [[int(x) for x in row] for row in e["attempt_1"]]
            e["attempt_2"] = [[int(x) for x in row] for row in e["attempt_2"]]
    return n_fallback


def assert_schema(submission: dict[str, Any], queries: dict[str, Any]) -> None:
    assert set(submission) == set(queries), "missing task ids"
    for k in queries:
        assert len(submission[k]) == len(queries[k]["test"]), f"wrong #outputs for {k}"
        for e in submission[k]:
            assert "attempt_1" in e and "attempt_2" in e


def dump_submission(path, submission: dict[str, Any]) -> None:
    with open(path, "w") as f:
        json.dump(submission, f)


# ===== CELL 8 =====
%%writefile solution_v2_draft.py
"""solution_v2_draft.py — ARC-AGI-2 hybrid of the three public leaders.

Portable techniques (no 4×L4, no attached Qwen weights):

1. NVARC / failed-in-aimo TTT  (mikelou1 LB 33.89, junaid512, kaiser)
   - D8 geometry, color permutation as a *wrapper* on a verified program
   - pass@2: two distinct train-verified grids
   - attempt ranking by independent family evidence

2. Leg C verified induction  (koushikrudra/failed-in-aimo, 395 votes)
   - 35-primitive unary DSL; a program is kept only if it fits EVERY train pair
   - verified output occupies attempt_1

3. BlackCat symbolic boost  (lucifer19/arc-agi-2-blackcat-raw-signal-challenger)
   - crop / holes / span-fill / gravity / sym-union under 3 background modes
   - independent (sy,sx) scale + tile
   - family-count confidence for ranking

Cloud contract: DATA_DIR / WORKSPACE_DIR, submission.json, CV_SCORE= eval pass@2.
"""

from __future__ import annotations

import json
import os
from collections import deque
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

WORKSPACE_DIR = Path(os.environ.get("WORKSPACE_DIR", "/kaggle/working"))
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

_SKIP_DATA_NAMES = ("qwen", "nvarc", "unsloth", "sorokin", "transformers", "models")


def _has_challenges(root: Path) -> bool:
    try:
        if not root.is_dir():
            return False
        return any(p.is_file() and p.name.endswith("challenges.json") for p in root.iterdir())
    except Exception:
        return False


def _resolve_data_dir() -> Path:
    env = os.environ.get("DATA_DIR")
    known = [
        Path(env) if env else None,
        Path("/kaggle/input/competitions/arc-prize-2026-arc-agi-2"),
        Path("/kaggle/input/arc-prize-2026-arc-agi-2"),
    ]
    for cand in known:
        if cand is not None and _has_challenges(cand):
            return cand
    root = Path("/kaggle/input")
    if root.exists():
        for p in sorted(root.iterdir()):
            if not p.is_dir():
                continue
            name = p.name.lower()
            if any(s in name for s in _SKIP_DATA_NAMES):
                continue
            if _has_challenges(p):
                return p
            try:
                nested = sorted(c for c in p.iterdir() if c.is_dir() and _has_challenges(c))
            except Exception:
                nested = []
            if nested:
                return nested[0]
    return Path(env) if env else Path("/kaggle/input/arc-prize-2026-arc-agi-2")


DATA_DIR = _resolve_data_dir()
print(f"[kaggle-solver] DATA_DIR={DATA_DIR} WORKSPACE_DIR={WORKSPACE_DIR}")

Grid = list[list[int]]
Arr = np.ndarray
Op = Callable[[Arr], Arr]


def to_arr(g: Any) -> Arr:
    return np.asarray(g, dtype=np.int32)


def to_list(a: Arr) -> Grid:
    return [[int(v) for v in row] for row in np.asarray(a)]


def same(a: Any, b: Any) -> bool:
    aa, bb = to_arr(a), to_arr(b)
    return aa.shape == bb.shape and bool(np.array_equal(aa, bb))


def valid(a: Arr) -> bool:
    return (
        isinstance(a, np.ndarray)
        and a.ndim == 2
        and 1 <= a.shape[0] <= 30
        and 1 <= a.shape[1] <= 30
        and a.size > 0
    )


def grid_hash(a: Arr) -> tuple:
    return tuple(map(tuple, np.asarray(a).tolist()))


def mode_color(g: Arr) -> int:
    vals, counts = np.unique(g, return_counts=True)
    return int(vals[int(np.argmax(counts))])


def bg_of(g: Arr, mode: str) -> int:
    if mode == "zero":
        return 0
    if mode == "corner":
        return int(g[0, 0])
    return mode_color(g)


def bbox(mask: Arr) -> Optional[tuple[int, int, int, int]]:
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


# --------------------------------------------------------------------------- D8 (NVARC / BlackCat)
def d8_ops() -> list[tuple[str, Op]]:
    return [
        ("id", lambda x: x.copy()),
        ("r90", lambda x: np.rot90(x, 1).copy()),
        ("r180", lambda x: np.rot90(x, 2).copy()),
        ("r270", lambda x: np.rot90(x, 3).copy()),
        ("flipud", lambda x: np.flipud(x).copy()),
        ("fliplr", lambda x: np.fliplr(x).copy()),
        ("transpose", lambda x: np.transpose(x).copy()),
        ("anti_t", lambda x: np.flipud(np.fliplr(np.transpose(x))).copy()),
    ]


def crop_bg(x: Arr, bgm: str) -> Arr:
    bg = bg_of(x, bgm)
    bb = bbox(x != bg)
    if bb is None:
        return x.copy()
    y0, y1, x0, x1 = bb
    return x[y0:y1, x0:x1].copy()


def component_crop(x: Arr, bgm: str, smallest: bool = False) -> Arr:
    bg = bg_of(x, bgm)
    mask = x != bg
    h, w = x.shape
    seen = np.zeros_like(mask, dtype=bool)
    comps: list[list[tuple[int, int]]] = []
    for y in range(h):
        for xx in range(w):
            if not mask[y, xx] or seen[y, xx]:
                continue
            q = [(y, xx)]
            seen[y, xx] = True
            pts: list[tuple[int, int]] = []
            while q:
                yy, zz = q.pop()
                pts.append((yy, zz))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = yy + dy, zz + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((ny, nx))
            comps.append(pts)
    if not comps:
        return x.copy()
    pts = (min if smallest else max)(comps, key=len)
    ys = [p[0] for p in pts]
    xs = [p[1] for p in pts]
    return x[min(ys) : max(ys) + 1, min(xs) : max(xs) + 1].copy()


def fill_holes(x: Arr, bgm: str) -> Arr:
    bg = bg_of(x, bgm)
    h, w = x.shape
    exterior = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for y in range(h):
        for xx in (0, w - 1):
            if x[y, xx] == bg and not exterior[y, xx]:
                exterior[y, xx] = True
                q.append((y, xx))
    for xx in range(w):
        for y in (0, h - 1):
            if x[y, xx] == bg and not exterior[y, xx]:
                exterior[y, xx] = True
                q.append((y, xx))
    while q:
        y, xx = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, xx + dx
            if 0 <= ny < h and 0 <= nx < w and x[ny, nx] == bg and not exterior[ny, nx]:
                exterior[ny, nx] = True
                q.append((ny, nx))
    out = x.copy()
    fg = [int(v) for v in np.unique(x) if int(v) != bg]
    fill = fg[0] if len(fg) == 1 else (fg[-1] if fg else bg)
    out[(x == bg) & (~exterior)] = fill
    return out


def span_fill(x: Arr, axis: int, bgm: str) -> Arr:
    bg = bg_of(x, bgm)
    out = x.copy()
    if axis == 1:
        for y, row in enumerate(x):
            idx = np.where(row != bg)[0]
            if len(idx) >= 2:
                out[y, idx.min() : idx.max() + 1] = row[idx[0]]
    else:
        for xx, col in enumerate(x.T):
            idx = np.where(col != bg)[0]
            if len(idx) >= 2:
                out[idx.min() : idx.max() + 1, xx] = col[idx[0]]
    return out


def gravity(x: Arr, direction: str, bgm: str) -> Arr:
    bg = bg_of(x, bgm)
    h, w = x.shape
    out = np.full_like(x, bg)
    if direction in ("down", "up"):
        for xx in range(w):
            vals = [int(v) for v in x[:, xx] if int(v) != bg]
            if not vals:
                continue
            if direction == "down":
                out[h - len(vals) :, xx] = vals
            else:
                out[: len(vals), xx] = vals
    else:
        for y in range(h):
            vals = [int(v) for v in x[y, :] if int(v) != bg]
            if not vals:
                continue
            if direction == "right":
                out[y, w - len(vals) :] = vals
            else:
                out[y, : len(vals)] = vals
    return out


def sym_union(x: Arr, axis: str, bgm: str) -> Arr:
    bg = bg_of(x, bgm)
    other = np.fliplr(x) if axis == "h" else np.flipud(x)
    out = x.copy()
    take = (out == bg) & (other != bg)
    out[take] = other[take]
    return out


def keep_color(x: Arr, color: int, bgm: str) -> Arr:
    bg = bg_of(x, bgm)
    out = np.full_like(x, bg)
    out[x == color] = color
    return out


def connect_same_color(x: Arr, bgm: str) -> Arr:
    """Leg C / ARC-easy: fill the axis-aligned span between same-color cells."""
    bg = bg_of(x, bgm)
    out = x.copy()
    h, w = x.shape
    for y in range(h):
        cols: dict[int, list[int]] = {}
        for xx in range(w):
            c = int(x[y, xx])
            if c != bg:
                cols.setdefault(c, []).append(xx)
        for c, xs in cols.items():
            if len(xs) >= 2:
                out[y, min(xs) : max(xs) + 1] = c
    for xx in range(w):
        rows: dict[int, list[int]] = {}
        for y in range(h):
            c = int(x[y, xx])
            if c != bg:
                rows.setdefault(c, []).append(y)
        for c, ys in rows.items():
            if len(ys) >= 2:
                out[min(ys) : max(ys) + 1, xx] = c
    return out


def outline_objects(x: Arr, bgm: str) -> Arr:
    bg = bg_of(x, bgm)
    h, w = x.shape
    out = np.full_like(x, bg)
    for y in range(h):
        for xx in range(w):
            if x[y, xx] == bg:
                continue
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, xx + dx
                if not (0 <= ny < h and 0 <= nx < w) or x[ny, nx] == bg:
                    out[y, xx] = x[y, xx]
                    break
    return out


def _nhood(conn: int) -> tuple[tuple[int, int], ...]:
    four = ((1, 0), (-1, 0), (0, 1), (0, -1))
    if conn == 8:
        return four + ((1, 1), (1, -1), (-1, 1), (-1, -1))
    return four


def _color_components(x: Arr, bg: int, conn: int = 4) -> list[tuple[int, list[tuple[int, int]]]]:
    h, w = x.shape
    seen = np.zeros((h, w), dtype=bool)
    comps: list[tuple[int, list[tuple[int, int]]]] = []
    nhood = _nhood(conn)
    for y in range(h):
        for xx in range(w):
            if x[y, xx] == bg or seen[y, xx]:
                continue
            col = int(x[y, xx])
            q = [(y, xx)]
            seen[y, xx] = True
            pts: list[tuple[int, int]] = []
            while q:
                yy, zz = q.pop()
                pts.append((yy, zz))
                for dy, dx in nhood:
                    ny, nx = yy + dy, zz + dx
                    if 0 <= ny < h and 0 <= nx < w and not seen[ny, nx] and int(x[ny, nx]) == col:
                        seen[ny, nx] = True
                        q.append((ny, nx))
            comps.append((col, pts))
    return comps


def size_rank_recolor(x: Arr, bgm: str, conn: int = 4) -> Arr:
    """Paint each object with its size-rank (1=smallest). Recolor wrapper maps to output palette."""
    bg = bg_of(x, bgm)
    comps = _color_components(x, bg, conn)
    if not comps:
        return x.copy()
    sizes = sorted({len(pts) for _, pts in comps})
    out = x.copy()
    for _, pts in comps:
        rank = sizes.index(len(pts)) + 1
        newc = rank % 10
        if newc == bg:
            newc = (newc + 1) % 10
        for y, xx in pts:
            out[y, xx] = newc
    return out


def unique_size_recolor(x: Arr, bgm: str, conn: int = 4) -> Arr:
    """NeuroGolf task277: unique-sized components → 2, other fg → 1, bg unchanged."""
    from collections import Counter

    bg = bg_of(x, bgm)
    comps = _color_components(x, bg, conn)
    if not comps:
        return x.copy()
    freq = Counter(len(pts) for _, pts in comps)
    out = x.copy()
    for _, pts in comps:
        mark = 2 if freq[len(pts)] == 1 else 1
        if mark == bg:
            mark = 3 if bg != 3 else 4
        for y, xx in pts:
            out[y, xx] = mark
    return out


def size_mode_recolor(x: Arr, bgm: str, conn: int = 4) -> Arr:
    """NeuroGolf task330: modal component size → 2, other fg → 1."""
    from collections import Counter

    bg = bg_of(x, bgm)
    comps = _color_components(x, bg, conn)
    if not comps:
        return x.copy()
    freq = Counter(len(pts) for _, pts in comps)
    mode_size = freq.most_common(1)[0][0]
    out = x.copy()
    for _, pts in comps:
        mark = 2 if len(pts) == mode_size else 1
        if mark == bg:
            mark = 3 if bg != 3 else 4
        for y, xx in pts:
            out[y, xx] = mark
    return out


def topology_recolor(x: Arr, bgm: str, conn: int = 4) -> Arr:
    """NeuroGolf task364: endpoints/turns of each component → {1,2,6}, then recolor wrapper."""
    bg = bg_of(x, bgm)
    comps = _color_components(x, bg, conn)
    if not comps:
        return x.copy()
    h, w = x.shape
    nhood = _nhood(4)  # degree/turns are 4-neighborhood even if comps are 8-conn
    out = x.copy()
    for _, pts in comps:
        spts = set(pts)
        endpoints = turns = 0
        for y, xx in pts:
            neigh = [
                (y + dy, xx + dx)
                for dy, dx in nhood
                if 0 <= y + dy < h and 0 <= xx + dx < w and (y + dy, xx + dx) in spts
            ]
            deg = len(neigh)
            if deg == 1:
                endpoints += 1
            elif deg == 2:
                (y1, x1), (y2, x2) = neigh
                if (y1 - y) * (y2 - y) + (x1 - xx) * (x2 - xx) == 0:
                    turns += 1
        if endpoints >= 3:
            mark = 2
        elif turns >= 2:
            mark = 6
        else:
            mark = 1
        if mark == bg:
            mark = (mark + 1) % 10
        for y, xx in pts:
            out[y, xx] = mark
    return out


def marker_cross(x: Arr, bgm: str) -> Arr:
    bg = bg_of(x, bgm)
    out = x.copy()
    h, w = x.shape
    for c in np.unique(x):
        c = int(c)
        if c == bg:
            continue
        ys, xs = np.where(x == c)
        if len(ys) == 1:
            out[int(ys[0]), :] = c
            out[:, int(xs[0])] = c
    return out


def remove_border(x: Arr) -> Arr:
    if x.shape[0] <= 2 or x.shape[1] <= 2:
        return x.copy()
    return x[1:-1, 1:-1].copy()


def split_by_separator(x: Arr) -> list[Arr]:
    """Leg C: split on full uniform rows/cols of the dominant separator color."""
    h, w = x.shape
    frows = [i for i in range(h) if len(set(x[i, :].tolist())) == 1]
    fcols = [j for j in range(w) if len(set(x[:, j].tolist())) == 1]
    colors = [int(x[i, 0]) for i in frows] + [int(x[0, j]) for j in fcols]
    if not colors:
        return [x.copy()]
    vals, counts = np.unique(np.array(colors), return_counts=True)
    sep = int(vals[int(np.argmax(counts))])
    rs = {i for i in frows if int(x[i, 0]) == sep}
    cs = {j for j in fcols if int(x[0, j]) == sep}

    def runs(banned: set[int], n: int) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        start: Optional[int] = None
        for i in range(n):
            if i in banned:
                if start is not None:
                    out.append((start, i))
                    start = None
            elif start is None:
                start = i
        if start is not None:
            out.append((start, n))
        return out

    parts: list[Arr] = []
    for r0, r1 in runs(rs, h):
        for c0, c1 in runs(cs, w):
            if r1 > r0 and c1 > c0:
                parts.append(x[r0:r1, c0:c1].copy())
    return parts if len(parts) > 1 else [x.copy()]


def sep_first(x: Arr) -> Arr:
    parts = split_by_separator(x)
    return parts[0]


def sep_last(x: Arr) -> Arr:
    parts = split_by_separator(x)
    return parts[-1]


def sep_largest(x: Arr) -> Arr:
    parts = split_by_separator(x)
    return max(parts, key=lambda p: p.size)


def sep_concat_v(x: Arr) -> Arr:
    parts = split_by_separator(x)
    if len(parts) < 2:
        return x.copy()
    w = parts[0].shape[1]
    if any(p.shape[1] != w for p in parts):
        return x.copy()
    return np.concatenate(parts, axis=0)


def sep_concat_h(x: Arr) -> Arr:
    parts = split_by_separator(x)
    if len(parts) < 2:
        return x.copy()
    h = parts[0].shape[0]
    if any(p.shape[0] != h for p in parts):
        return x.copy()
    return np.concatenate(parts, axis=1)


def border_only(x: Arr, bgm: str) -> Arr:
    bg = bg_of(x, bgm)
    out = np.full_like(x, bg)
    out[0, :] = x[0, :]
    out[-1, :] = x[-1, :]
    out[:, 0] = x[:, 0]
    out[:, -1] = x[:, -1]
    return out


def upscale(x: Arr, sy: int, sx: int) -> Arr:
    return np.repeat(np.repeat(x, sy, axis=0), sx, axis=1)


def tile_to(x: Arr, ny: int, nx: int) -> Arr:
    return np.tile(x, (ny, nx))


def downscale(x: Arr, fy: int, fx: int) -> Arr:
    h, w = x.shape[0] // fy, x.shape[1] // fx
    if h < 1 or w < 1:
        return x.copy()
    out = np.zeros((h, w), dtype=x.dtype)
    for i in range(h):
        for j in range(w):
            blk = x[i * fy : (i + 1) * fy, j * fx : (j + 1) * fx].ravel()
            vals, counts = np.unique(blk, return_counts=True)
            out[i, j] = vals[int(np.argmax(counts))]
    return out


def band_tile(x: Arr, ny: int, nx: int, odd: str) -> Arr:
    """Row-band mosaic used by tasks like 00576224 (odd block-rows transformed)."""
    odd_fn: Op = {
        "rot180": lambda z: np.rot90(z, 2),
        "fliplr": np.fliplr,
        "flipud": np.flipud,
        "transpose": np.transpose,
    }[odd]
    h, w = x.shape
    out = np.zeros((h * ny, w * nx), dtype=x.dtype)
    for i in range(ny):
        block = x if i % 2 == 0 else odd_fn(x)
        for j in range(nx):
            out[i * h : (i + 1) * h, j * w : (j + 1) * w] = block
    return out


def checker_tile(x: Arr, ny: int, nx: int, odd: str) -> Arr:
    odd_fn: Op = {
        "rot180": lambda z: np.rot90(z, 2),
        "fliplr": np.fliplr,
        "flipud": np.flipud,
    }[odd]
    h, w = x.shape
    out = np.zeros((h * ny, w * nx), dtype=x.dtype)
    for i in range(ny):
        for j in range(nx):
            block = x if (i + j) % 2 == 0 else odd_fn(x)
            out[i * h : (i + 1) * h, j * w : (j + 1) * w] = block
    return out


def first_last_line(x: Arr, which: str) -> Arr:
    if which == "first_row":
        return x[:1, :].copy()
    if which == "last_row":
        return x[-1:, :].copy()
    if which == "first_col":
        return x[:, :1].copy()
    return x[:, -1:].copy()


def translate_fg(x: Arr, dr: int, dc: int, bgm: str) -> Arr:
    bg = bg_of(x, bgm)
    h, w = x.shape
    out = np.full_like(x, bg)
    ys, xs = np.where(x != bg)
    for y, xx, val in zip(ys.tolist(), xs.tolist(), x[ys, xs].tolist()):
        ny, nx_ = y + dr, xx + dc
        if 0 <= ny < h and 0 <= nx_ < w:
            out[ny, nx_] = val
    return out


def infer_fg_shift(train: list[dict[str, Any]], bgm: str) -> Optional[tuple[int, int]]:
    shift: Optional[tuple[int, int]] = None
    for ex in train:
        x, y = to_arr(ex["input"]), to_arr(ex["output"])
        if x.shape != y.shape:
            return None
        bbx = bbox(x != bg_of(x, bgm))
        bby = bbox(y != bg_of(y, bgm))
        if bbx is None or bby is None:
            return None
        dr, dc = bby[0] - bbx[0], bby[2] - bbx[2]
        if shift is None:
            shift = (dr, dc)
        elif shift != (dr, dc):
            return None
    return shift


def concat_pair(x: Arr, how: str) -> Arr:
    if how == "h_id":
        return np.concatenate([x, x], axis=1)
    if how == "v_id":
        return np.concatenate([x, x], axis=0)
    if how == "h_flip":
        return np.concatenate([x, np.fliplr(x)], axis=1)
    if how == "v_flip":
        return np.concatenate([x, np.flipud(x)], axis=0)
    if how == "h_rot180":
        return np.concatenate([x, np.rot90(x, 2)], axis=1)
    return np.concatenate([x, np.rot90(x, 2)], axis=0)


def infer_recolor(preds: list[Arr], truths: list[Arr]) -> Optional[dict[int, int]]:
    mapping: dict[int, int] = {}
    for p, t in zip(preds, truths):
        if p.shape != t.shape:
            return None
        for a, b in zip(p.ravel().tolist(), t.ravel().tolist()):
            a, b = int(a), int(b)
            if a in mapping and mapping[a] != b:
                return None
            mapping[a] = b
    return mapping


def apply_map(x: Arr, mapping: dict[int, int]) -> Arr:
    out = x.copy()
    for a, b in mapping.items():
        out[x == a] = b
    return out


# --------------------------------------------------------------------------- search
def fit_direct(
    train: list[dict[str, Any]],
    test_in: Arr,
    name: str,
    family: str,
    complexity: int,
    fn: Op,
    raw: list[tuple[str, str, int, Arr]],
) -> None:
    try:
        pred_train = [to_arr(fn(to_arr(ex["input"]))) for ex in train]
        truth = [to_arr(ex["output"]) for ex in train]
        if all(valid(p) and np.array_equal(p, t) for p, t in zip(pred_train, truth)):
            out = to_arr(fn(test_in))
            if valid(out):
                raw.append((name, family, complexity, out))
            return
        mapping = infer_recolor(pred_train, truth)
        if mapping is not None and all(
            np.array_equal(apply_map(p, mapping), t) for p, t in zip(pred_train, truth)
        ):
            out = apply_map(to_arr(fn(test_in)), mapping)
            if valid(out):
                raw.append((name + "+recolor", family + "+color", complexity + 1, out))
    except Exception:
        return


def fit_scale_tile(train: list[dict[str, Any]], test_in: Arr, raw: list) -> None:
    params: Optional[tuple[int, int]] = None
    ok = True
    for ex in train:
        x, y = to_arr(ex["input"]), to_arr(ex["output"])
        if x.shape[0] == 0 or x.shape[1] == 0:
            return
        if y.shape[0] % x.shape[0] or y.shape[1] % x.shape[1]:
            ok = False
            break
        sy, sx = y.shape[0] // x.shape[0], y.shape[1] // x.shape[1]
        if sy < 1 or sx < 1:
            ok = False
            break
        if params is None:
            params = (sy, sx)
        elif params != (sy, sx):
            ok = False
            break
    if ok and params and params != (1, 1):
        sy, sx = params
        fit_direct(train, test_in, f"scale[{sy},{sx}]", "scale", 2, lambda z, a=sy, b=sx: upscale(z, a, b), raw)
        fit_direct(train, test_in, f"tile[{sy},{sx}]", "tile", 2, lambda z, a=sy, b=sx: tile_to(z, a, b), raw)
        for odd in ("rot180", "fliplr", "flipud"):
            fit_direct(
                train, test_in, f"band_tile[{sy},{sx},{odd}]", "mosaic", 3,
                lambda z, a=sy, b=sx, o=odd: band_tile(z, a, b, o), raw,
            )
            fit_direct(
                train, test_in, f"checker[{sy},{sx},{odd}]", "mosaic", 3,
                lambda z, a=sy, b=sx, o=odd: checker_tile(z, a, b, o), raw,
            )

    # downscale: input is integer multiple of output
    dparams: Optional[tuple[int, int]] = None
    dok = True
    for ex in train:
        x, y = to_arr(ex["input"]), to_arr(ex["output"])
        if y.shape[0] == 0 or y.shape[1] == 0:
            return
        if x.shape[0] % y.shape[0] or x.shape[1] % y.shape[1]:
            dok = False
            break
        fy, fx = x.shape[0] // y.shape[0], x.shape[1] // y.shape[1]
        if fy < 2 or fx < 2:
            dok = False
            break
        if dparams is None:
            dparams = (fy, fx)
        elif dparams != (fy, fx):
            dok = False
            break
    if dok and dparams:
        fy, fx = dparams
        fit_direct(train, test_in, f"down[{fy},{fx}]", "scale", 2, lambda z, a=fy, b=fx: downscale(z, a, b), raw)


def fit_concat(train: list[dict[str, Any]], test_in: Arr, raw: list) -> None:
    for how in ("h_id", "v_id", "h_flip", "v_flip", "h_rot180", "v_rot180"):
        fit_direct(train, test_in, f"concat[{how}]", "concat", 2, lambda z, h=how: concat_pair(z, h), raw)


def symbolic_candidates(task: dict[str, Any], test_index: int = 0, max_candidates: int = 16) -> list[dict[str, Any]]:
    train = task.get("train") or []
    tests = task.get("test") or []
    if not train or not (0 <= test_index < len(tests)):
        return []
    ti = to_arr(tests[test_index]["input"])
    raw: list[tuple[str, str, int, Arr]] = []

    for name, op in d8_ops():
        fit_direct(train, ti, name, "d8", 1, op, raw)

    for bgm in ("mode", "zero", "corner"):
        for base_name, base_fn, fam, cx in [
            (f"crop[{bgm}]", lambda z, m=bgm: crop_bg(z, m), "crop", 2),
            (f"largest[{bgm}]", lambda z, m=bgm: component_crop(z, m, False), "object", 3),
            (f"smallest[{bgm}]", lambda z, m=bgm: component_crop(z, m, True), "object", 3),
            (f"holes[{bgm}]", lambda z, m=bgm: fill_holes(z, m), "topology", 3),
            (f"row_span[{bgm}]", lambda z, m=bgm: span_fill(z, 1, m), "completion", 3),
            (f"col_span[{bgm}]", lambda z, m=bgm: span_fill(z, 0, m), "completion", 3),
            (f"sym_h[{bgm}]", lambda z, m=bgm: sym_union(z, "h", m), "symmetry", 3),
            (f"sym_v[{bgm}]", lambda z, m=bgm: sym_union(z, "v", m), "symmetry", 3),
            (f"border[{bgm}]", lambda z, m=bgm: border_only(z, m), "crop", 3),
            (f"connect[{bgm}]", lambda z, m=bgm: connect_same_color(z, m), "completion", 3),
            (f"outline[{bgm}]", lambda z, m=bgm: outline_objects(z, m), "topology", 3),
            (f"size_rank[{bgm}]", lambda z, m=bgm: size_rank_recolor(z, m), "object", 3),
            (f"size_rank8[{bgm}]", lambda z, m=bgm: size_rank_recolor(z, m, 8), "object", 3),
            (f"unique_size[{bgm}]", lambda z, m=bgm: unique_size_recolor(z, m), "object", 3),
            (f"unique_size8[{bgm}]", lambda z, m=bgm: unique_size_recolor(z, m, 8), "object", 3),
            (f"size_mode[{bgm}]", lambda z, m=bgm: size_mode_recolor(z, m), "object", 3),
            (f"size_mode8[{bgm}]", lambda z, m=bgm: size_mode_recolor(z, m, 8), "object", 3),
            (f"topology[{bgm}]", lambda z, m=bgm: topology_recolor(z, m), "object", 3),
            (f"topology8[{bgm}]", lambda z, m=bgm: topology_recolor(z, m, 8), "object", 3),
            (f"marker_cross[{bgm}]", lambda z, m=bgm: marker_cross(z, m), "completion", 3),
        ]:
            fit_direct(train, ti, base_name, fam, cx, base_fn, raw)
            # D8 ∘ unary (Leg C composition, cheap)
            for dname, dop in d8_ops()[1:5]:  # r90/180/270/flipud only
                fit_direct(
                    train, ti, f"{dname}+{base_name}", fam + "+d8", cx + 1,
                    lambda z, a=dop, b=base_fn: b(a(z)), raw,
                )
        for direction in ("down", "up", "left", "right"):
            fit_direct(
                train, ti, f"gravity[{bgm},{direction}]", "gravity", 3,
                lambda z, d=direction, m=bgm: gravity(z, d, m), raw,
            )
        colors = [int(v) for v in np.unique(ti)]
        if len(colors) <= 6:
            for col in colors:
                fit_direct(
                    train, ti, f"keep[{bgm},{col}]", "object", 3,
                    lambda z, c=col, m=bgm: keep_color(z, c, m), raw,
                )

    fit_scale_tile(train, ti, raw)
    fit_concat(train, ti, raw)
    for name, fn in [
        ("rm_border", remove_border),
        ("sep_first", sep_first),
        ("sep_last", sep_last),
        ("sep_largest", sep_largest),
        ("sep_concat_v", sep_concat_v),
        ("sep_concat_h", sep_concat_h),
    ]:
        fit_direct(train, ti, name, "crop", 2, fn, raw)
    for which in ("first_row", "last_row", "first_col", "last_col"):
        fit_direct(train, ti, f"line[{which}]", "crop", 2, lambda z, w=which: first_last_line(z, w), raw)
    for bgm in ("mode", "zero", "corner"):
        shift = infer_fg_shift(train, bgm)
        if shift and shift != (0, 0):
            dr, dc = shift
            fit_direct(
                train, ti, f"shift[{bgm},{dr},{dc}]", "object", 3,
                lambda z, a=dr, b=dc, m=bgm: translate_fg(z, a, b, m), raw,
            )

    groups: dict[tuple, dict[str, Any]] = {}
    for name, fam, cx, g in raw:
        if not valid(g):
            continue
        hh = grid_hash(g)
        d = groups.setdefault(
            hh,
            {"grid": g, "programs": [], "families": set(), "min_complexity": 99},
        )
        d["programs"].append(name)
        d["families"].add(fam.split("+")[0])
        d["min_complexity"] = min(d["min_complexity"], cx)

    n = len(train)
    out: list[dict[str, Any]] = []
    for d in groups.values():
        fc = len(d["families"])
        pc = len(d["programs"])
        cx = d["min_complexity"]
        confidence = 1.5 * n + 1.4 * fc + 0.4 * min(pc, 4) - 0.45 * cx
        out.append(
            {
                "grid": d["grid"],
                "confidence": float(confidence),
                "family_count": fc,
                "program_count": pc,
                "min_complexity": cx,
                "programs": sorted(d["programs"])[:12],
            }
        )
    out.sort(
        key=lambda z: (z["confidence"], z["family_count"], z["program_count"], -z["min_complexity"]),
        reverse=True,
    )
    return out[:max_candidates]


def predict_two(train: list[dict[str, Any]], test_in: Any, test_index: int, task: dict[str, Any]) -> tuple[Grid, Grid]:
    fallback = to_arr(test_in)
    # rebuild a mini-task so test_index is correct
    mini = {"train": train, "test": task.get("test") or [{"input": to_list(fallback)}]}
    if test_index >= len(mini["test"]):
        mini["test"] = [{"input": to_list(fallback)}]
        test_index = 0
    sym = symbolic_candidates(mini, test_index, max_candidates=16)
    if not sym:
        a2 = np.rot90(fallback, 1)
        return to_list(fallback), to_list(a2)
    a1 = sym[0]["grid"]
    alt = next((s["grid"] for s in sym[1:] if grid_hash(s["grid"]) != grid_hash(a1)), None)
    if alt is None:
        alt = fallback if grid_hash(fallback) != grid_hash(a1) else np.rot90(a1, 1)
    return to_list(a1), to_list(alt)


def solve_task(task: dict[str, Any]) -> list[dict[str, Grid]]:
    train = task.get("train") or []
    tests = task.get("test") or []
    preds: list[dict[str, Grid]] = []
    for i, te in enumerate(tests):
        a1, a2 = predict_two(train, te["input"], i, task)
        preds.append({"attempt_1": a1, "attempt_2": a2})
    if not preds:
        preds = [{"attempt_1": [[0]], "attempt_2": [[0]]}]
    return preds


# --------------------------------------------------------------------------- io / scoring
def find_json(root: Path, *needles: str) -> Optional[Path]:
    if not root.exists():
        return None
    hits = [p for p in root.rglob("*.json") if all(n in p.name.lower() for n in needles)]
    return hits[0] if hits else None


def load_json(path: Optional[Path]) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def extract_outputs(solutions: dict[str, Any], task_id: str, n_test: int) -> list[Optional[Grid]]:
    raw = solutions.get(task_id)
    out: list[Optional[Grid]] = [None] * n_test
    if raw is None:
        return out
    if isinstance(raw, list):
        for i, item in enumerate(raw[:n_test]):
            if isinstance(item, dict) and "output" in item:
                out[i] = item["output"]
            elif isinstance(item, list):
                out[i] = item
    elif isinstance(raw, dict) and "output" in raw:
        out[0] = raw["output"]
    return out


def pass_at_2(pred: dict[str, Grid], gt: Optional[Grid]) -> bool:
    if gt is None:
        return False
    return same(pred.get("attempt_1"), gt) or same(pred.get("attempt_2"), gt)


def score_tasks(
    tasks: dict[str, Any],
    solutions: dict[str, Any],
    *,
    max_tasks: Optional[int] = None,
) -> tuple[float, int, int]:
    n_ok = 0
    n_tot = 0
    items = list(tasks.items())
    if max_tasks is not None:
        items = items[:max_tasks]
    for tid, task in items:
        tests = task.get("test") or []
        gts = extract_outputs(solutions, tid, len(tests))
        for i, te in enumerate(tests):
            if gts[i] is None and isinstance(te, dict) and te.get("output") is not None:
                gts[i] = te["output"]
        preds = solve_task(task)
        for i, gt in enumerate(gts):
            if gt is None:
                continue
            n_tot += 1
            if i < len(preds) and pass_at_2(preds[i], gt):
                n_ok += 1
    return (n_ok / n_tot if n_tot else 0.0), n_ok, n_tot


def main() -> None:
    search_roots = [DATA_DIR, Path("/kaggle/input"), Path(".")]
    if DATA_DIR.exists():
        search_roots.extend(p for p in DATA_DIR.iterdir() if p.is_dir())

    def first(*needles: str) -> Optional[Path]:
        for root in search_roots:
            hit = find_json(root, *needles)
            if hit:
                return hit
        return None

    test_path = first("test", "challenge") or first("evaluation", "challenge")
    train_path = first("training", "challenge") or first("train", "challenge")
    train_sol = first("training", "solution") or first("train", "solution")
    eval_path = first("evaluation", "challenge")
    eval_sol = first("evaluation", "solution")
    sample_path = first("sample", "submission")

    print(f"[kaggle-solver] test={test_path} train={train_path} sample={sample_path}")

    train_tasks = load_json(train_path)
    eval_tasks = load_json(eval_path)
    test_tasks = load_json(test_path)
    if not test_tasks:
        test_tasks = eval_tasks or train_tasks
    sample = load_json(sample_path)

    cv, n_ok, n_tot = 0.0, 0, 0
    if train_tasks:
        cv, n_ok, n_tot = score_tasks(train_tasks, load_json(train_sol), max_tasks=200)
        print(f"[kaggle-solver] train_proxy n_ok={n_ok}/{n_tot} score={cv:.4f}")
    if eval_tasks and eval_sol:
        ev, eok, etot = score_tasks(eval_tasks, load_json(eval_sol))
        print(f"[kaggle-solver] eval_exact n_ok={eok}/{etot} score={ev:.4f}")
        if etot:
            cv = ev

    print(f"CV_SCORE={cv}")

    submission: dict[str, list[dict[str, Grid]]] = {}
    task_ids = list(sample.keys()) if sample else list(test_tasks.keys())
    for tid in task_ids:
        task = test_tasks.get(tid) or {"train": [], "test": [{"input": [[0]]}]}
        if "test" not in task and isinstance(task, list):
            task = {"train": [], "test": task}
        submission[tid] = solve_task(task)

    out_path = WORKSPACE_DIR / "submission.json"
    out_path.write_text(json.dumps(submission), encoding="utf-8")
    print(f"[kaggle-solver] wrote {out_path} tasks={len(submission)}")

    stats = {
        "cv": cv,
        "train_ok": n_ok,
        "train_total": n_tot,
        "n_submission_tasks": len(submission),
        "hypothesis": "BlackCat symbolic + Leg C DSL + NVARC D8/recolor ranking",
    }
    (WORKSPACE_DIR / "residual_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()


# ===== CELL 9 =====
%%writefile leftover_grpo.py
"""CPU leftover on the mikelou1 31.81 floor.

Methodologies.md mapping (one leftover, TTT bytes frozen):

    §11.1  verifier = train exact-match on every pair (fit_direct already gates this)
    §11.2  group-relative advantage ranks the verified group (no 4B weight update)
    §8.2   pass@2 prefers a non-d8 family vs NVARC TTT
    §13    leftover wall-clock only; skip_ttt only on two distinct verified grids
    §21    attach to the selected 31.81 stack, not a new solver

This is not online GRPO on Qwen3-4B (that would steal 4×L4 TTT; closed as 7B/JEPA-GPU).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from solution_v2_draft import grid_hash, symbolic_candidates, to_list

WORK = Path(os.environ.get("WORKSPACE_DIR", "/kaggle/working"))
RESULTS_PATH = WORK / "leftover_grpo_results.json"
SKIP_PATH = WORK / "skip_ttt.json"
EPS = 1e-8
TTT_FAMILIES = {"d8"}


def group_relative_advantages(rewards: list[float], eps: float = EPS) -> list[float]:
    if not rewards:
        return []
    r = np.asarray(rewards, dtype=np.float64)
    mu = float(r.mean())
    sigma = float(r.std())
    if sigma < eps:
        return [0.0] * len(rewards)
    return ((r - mu) / (sigma + eps)).tolist()


def dense_reward(cand: dict[str, Any], test_in: Any) -> float:
    """Dense leftover reward among already train-exact candidates."""
    fams = set(cand.get("families") or [])
    n_non_ttt = len(fams - TTT_FAMILIES)
    identity = 0.0
    try:
        identity = 1.0 if grid_hash(cand["grid"]) != grid_hash(test_in) else 0.0
    except Exception:
        identity = 0.0
    return (
        2.0 * float(cand.get("family_count") or 0)
        + 1.5 * float(n_non_ttt)
        + 0.4 * min(float(cand.get("program_count") or 0), 4.0)
        - 0.45 * float(cand.get("min_complexity") or 0)
        + identity
        + (0.5 if n_non_ttt else 0.0)
    )


def _families_of(cand: dict[str, Any]) -> set[str]:
    fams = cand.get("families")
    if fams:
        return set(fams)
    out: set[str] = set()
    for name in cand.get("programs") or []:
        head = str(name).split("+")[0].split("[")[0]
        if head in {"id", "r90", "r180", "r270", "flipud", "fliplr", "transpose", "anti_t"}:
            out.add("d8")
        elif "recolor" in str(name):
            out.add("color")
        else:
            out.add(head or "other")
    return out


def rank_group(cands: list[dict[str, Any]], test_in: Any) -> list[dict[str, Any]]:
    if not cands:
        return []
    enriched = []
    for c in cands:
        item = dict(c)
        item["families"] = _families_of(c)
        item["reward"] = dense_reward(item, test_in)
        enriched.append(item)
    adv = group_relative_advantages([c["reward"] for c in enriched])
    for c, a in zip(enriched, adv):
        c["advantage"] = float(a)
    enriched.sort(
        key=lambda z: (
            z["advantage"],
            z["reward"],
            z.get("confidence", 0.0),
            z.get("family_count", 0),
        ),
        reverse=True,
    )
    return enriched


def skip_ttt_ok(two_distinct_on_every_test: bool) -> bool:
    """Skip TTT only when every test item already has two distinct train-verified grids."""
    return bool(two_distinct_on_every_test)


def pick_two(ranked: list[dict[str, Any]]) -> tuple[list | None, list | None]:
    if not ranked:
        return None, None
    a1 = to_list(ranked[0]["grid"])
    h1 = grid_hash(ranked[0]["grid"])
    a2 = None
    for c in ranked[1:]:
        if grid_hash(c["grid"]) != h1:
            a2 = to_list(c["grid"])
            break
    return a1, a2


def solve_task(task: dict[str, Any], max_candidates: int = 16) -> dict[str, Any]:
    tests = task.get("test") or []
    outs: list[dict[str, Any]] = []
    n_verified = 0
    all_two = bool(tests)
    for i, te in enumerate(tests):
        raw = symbolic_candidates(task, i, max_candidates=max_candidates)
        ranked = rank_group(raw, te.get("input"))
        a1, a2 = pick_two(ranked)
        verified = a1 is not None
        distinct = a1 is not None and a2 is not None
        if verified:
            n_verified += 1
        if not distinct:
            all_two = False
        rec = {
            "verified": verified,
            "two_distinct": distinct,
            "n_group": len(ranked),
            "advantages": [round(c["advantage"], 6) for c in ranked[:8]],
            "rewards": [round(c["reward"], 6) for c in ranked[:8]],
            "programs": (ranked[0].get("programs") or [])[:8] if ranked else [],
        }
        if a1 is not None:
            rec["attempt"] = a1
        if a2 is not None:
            rec["alt"] = a2
        outs.append(rec)
    return {
        "verified": n_verified > 0,
        "n_verified": n_verified,
        "two_distinct": all_two,
        "skip_ttt": skip_ttt_ok(all_two),
        "outputs": outs,
        "src": "leftover-grpo",
    }


def resolve_arc_path(filename: str) -> Path:
    name = os.path.basename(filename)
    roots = (
        Path("/kaggle/input/competitions/arc-prize-2026-arc-agi-2"),
        Path("/kaggle/input/arc-prize-2026-arc-agi-2"),
    )
    for root in roots:
        path = root / name
        if path.is_file():
            return path
    local = Path(__file__).resolve().parent.parent / "data" / name
    if local.is_file():
        return local
    return roots[0] / name


def run_prepass(challenges: dict[str, Any] | None = None) -> dict[str, Any]:
    if challenges is None:
        rerun = os.getenv("KAGGLE_IS_COMPETITION_RERUN")
        name = "arc-agi_test_challenges.json" if rerun else "arc-agi_evaluation_challenges.json"
        path = resolve_arc_path(name)
        challenges = json.loads(path.read_text()) if path.is_file() else {}
    results: dict[str, Any] = {}
    skip: list[str] = []
    n_verified = 0
    for tid, task in challenges.items():
        pack = solve_task(task)
        results[tid] = pack
        if pack["verified"]:
            n_verified += 1
        if pack["skip_ttt"]:
            skip.append(tid)
    payload = {
        "results": results,
        "skip_ttt": skip,
        "n_verified": n_verified,
        "n_tasks": len(challenges),
        "src": "leftover-grpo",
    }
    RESULTS_PATH.write_text(json.dumps(payload))
    SKIP_PATH.write_text(json.dumps(sorted(skip)))
    return payload


def merge_monotonic(submission: dict[str, Any], leftover: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Train-verified leftover occupies attempt_1; TTT demotes to attempt_2."""
    promoted = 0
    results = leftover.get("results") or leftover
    for tid, rec in results.items():
        if not isinstance(rec, dict) or not rec.get("verified"):
            continue
        for ti, o in enumerate(rec.get("outputs") or []):
            g = o.get("attempt")
            if not g:
                continue
            alt = o.get("alt")
            if tid not in submission:
                submission[tid] = []
            while len(submission[tid]) <= ti:
                submission[tid].append({"attempt_1": [[0]], "attempt_2": [[0]]})
            e = submission[tid][ti]
            if e.get("attempt_1") != g:
                demoted = e.get("attempt_1")
                e["attempt_2"] = demoted if demoted != [[0]] else (alt or demoted)
                e["attempt_1"] = g
                promoted += 1
            elif alt and (e.get("attempt_2") == [[0]] or e.get("attempt_2") == e.get("attempt_1")):
                e["attempt_2"] = alt
    return submission, promoted


# ===== CELL 10 =====
%%writefile jepa_leftover.py
"""Leftover JEPA for ARC-AGI-2 — CPU only, never touches TTT GPU.

LeCun / I-JEPA mapped onto this harness:

    context s_x  = (same-shape, scale, n-colors) from train pairs
    target  s_y  = train-exact DSL genome in that cell (frozen until verified)
    predictor    = nearest-cell genome transfer (latent, not pixel fit)
    collapse     = promote / skip_ttt only on train-exact + two distinct grids

A standalone ViT JEPA encoder is the rejected arm (same class as 7B Leg C).
This module is leftover search: it ranks programs already in the QD archive.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np


def _to_arr(grid) -> np.ndarray:
    return np.asarray(grid, dtype=np.int32)


def task_cell(train: list[dict[str, Any]]) -> tuple[int, int, int]:
    if not train:
        return (0, 1, 1)
    a = _to_arr(train[0]["input"])
    b = _to_arr(train[0]["output"])
    same = int(a.shape == b.shape)
    ratio = b.size / max(a.size, 1)
    rb = 0 if ratio < 0.6 else (1 if ratio <= 1.5 else 2)
    cb = min(len(np.unique(a)), 9) // 3
    return (same, rb, cb)


def encode_context(train: list[dict[str, Any]]) -> dict[str, Any]:
    """Context encoder: abstract task axes, not raw grid pixels."""
    cell = task_cell(train)
    if not train:
        return {"cell": cell, "z": [0.0, 0.5, 0.1, 0.0]}
    a = _to_arr(train[0]["input"])
    b = _to_arr(train[0]["output"])
    ratio = float(b.size) / max(float(a.size), 1.0)
    n_col = len(np.unique(a))
    z = [
        float(cell[0]),
        min(1.0, ratio / 4.0),
        min(1.0, n_col / 10.0),
        min(1.0, len(train) / 4.0),
    ]
    return {"cell": cell, "z": z}


def _l2(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _archive() -> dict:
    try:
        from arc_mcts import QD_ARCHIVE

        return QD_ARCHIVE
    except Exception:
        return {}


def _recolor(genome: list[int], train: list[dict[str, Any]]) -> bool:
    try:
        from arc_mcts import _recolor_pair

        ok, _ = _recolor_pair(genome, train)
        return bool(ok)
    except Exception:
        return False


def predict_genomes(
    train: list[dict[str, Any]],
    archive: dict | None = None,
    k: int = 3,
) -> list[list[int]]:
    """Predictor: nearest archive embeddings, not pixel reconstruction."""
    archive = _archive() if archive is None else archive
    if not archive:
        return []
    ctx = encode_context(train)
    scored: list[tuple[float, tuple, list[int]]] = []
    for cell, genome in archive.items():
        if not genome or genome[0] < 0:
            continue
        cz = [float(cell[0]), float(cell[1]) / 2.0, float(cell[2]) / 3.0, ctx["z"][3]]
        scored.append((_l2(ctx["z"], cz), cell, list(genome)))
    scored.sort(key=lambda t: t[0])
    out: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for _d, _cell, g in scored:
        key = tuple(g)
        if key in seen:
            continue
        seen.add(key)
        out.append(g)
        if len(out) >= k:
            break
    return out


def train_exact(genome: list[int], train: list[dict[str, Any]]) -> bool:
    if not genome or genome[0] < 0:
        return False
    return _recolor(genome, train)


def update_target(train: list[dict[str, Any]], genome: list[int]) -> bool:
    """EMA-style target: write the archive only on train-exact (no target grads)."""
    if not train_exact(genome, train):
        return False
    arch = _archive()
    arch.setdefault(task_cell(train), list(genome))
    return True


def skip_ttt_ok(n_verified: int, two_distinct: bool) -> bool:
    """Never skip TTT on one grid / latent closeness."""
    return bool(n_verified >= 2 and two_distinct)


def propose(train: list[dict[str, Any]]) -> dict[str, Any]:
    """Leftover pass: transfer nearest genomes, keep only train-exact."""
    ctx = encode_context(train)
    tried = predict_genomes(train)
    kept: list[list[int]] = []
    for g in tried:
        if train_exact(g, train):
            update_target(train, g)
            kept.append(g)
    return {
        "context": ctx,
        "tried": tried,
        "verified": kept,
        "n_verified": len(kept),
        "skip_ttt": False,
        "src": "jepa-leftover",
    }


def dump_meta(path) -> None:
    arch = _archive()
    payload = {
        "method": "leftover JEPA: predict program embeddings, not pixels",
        "archive_cells": len(arch),
        "cells": {str(k): v for k, v in arch.items()},
        "note": "do not share a bandit with TTT; do not promote on L2 closeness",
    }
    path.write_text(json.dumps(payload, indent=2))


# ===== CELL 11 =====
%%writefile arc_mcts.py
"""CPU portfolio over the v2 ARC DSL. TTT/GPU is never used here.

Hard floor: unary exact-scan (the proven CPU arm). Leftover seconds go to:

- PUCT-MCTS compositions (Monte Carlo)
- MAP-Elites archive keyed by (same-shape, scale-bucket, n-colors)
- Leftover JEPA: nearest-cell genome transfer in that embedding (no extra encoder)
- Distilled atom priors from recovered teacher genomes
- Adversarial self-play (skip cells the archive already solves)
- Family UCB only inside rollouts (not a shared bandit with TTT)
- Curriculum: cheap/small tasks first so the archive fills before hard grids
- Ensemble: pass@2 from different op families when both exact-fit train

GEPA / in-kernel GRPO are skipped: no internet, and they would steal 4×L4 TTT.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

try:
    from solution_v2_draft import (
        apply_map,
        band_tile,
        border_only,
        checker_tile,
        component_crop,
        concat_pair,
        connect_same_color,
        crop_bg,
        d8_ops,
        downscale,
        fill_holes,
        first_last_line,
        gravity,
        infer_recolor,
        marker_cross,
        outline_objects,
        remove_border,
        sep_concat_h,
        sep_concat_v,
        sep_first,
        sep_largest,
        sep_last,
        size_rank_recolor,
        unique_size_recolor,
        size_mode_recolor,
        topology_recolor,
        span_fill,
        sym_union,
        tile_to,
        to_arr,
        to_list,
        upscale,
        valid,
    )
except Exception:  # noqa: BLE001
    d8_ops = None  # type: ignore[assignment]
    apply_map = infer_recolor = None  # type: ignore[assignment]


Grid = list[list[int]]
Arr = np.ndarray
Op = Callable[[Arr], Arr]
RNG = np.random.default_rng(7)
WORK = Path(os.environ.get("WORKSPACE_DIR", "/kaggle/working"))
RESULTS_PATH = WORK / "mcts_results.json"
ARCHIVE_PATH = WORK / "qd_archive.json"
C_PUCT = 1.4
MAX_DEPTH = 4
# Distilled atom prior (teacher genomes → student PUCT). Uniform until self-play.
ATOM_PRIOR = np.ones(256, dtype=np.float64)
# UCB over op families during rollouts (not over TTT — that budget is partitioned).
FAMILY_N = np.ones(3, dtype=np.float64)
FAMILY_W = np.zeros(3, dtype=np.float64)
QD_ARCHIVE: dict[tuple[int, int, int], list[int]] = {}


def load_archive(path: Path | None = None) -> int:
    """Seed QD_ARCHIVE from a prior run's dump — cross-run transfer, not just
    cross-task transfer within one process. Without this, every kernel
    execution starts the nearest-cell genome library at empty and re-derives
    (or misses) whatever a previous run already verified. Safe to call
    multiple times; existing cells win over the seed (setdefault)."""
    p = path or ARCHIVE_PATH
    if not p.is_file():
        return 0
    try:
        payload = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return 0
    n = 0
    for k, genome in (payload.get("cells") or {}).items():
        try:
            cell = tuple(int(x) for x in k.strip("()").split(","))
        except ValueError:
            continue
        if len(cell) == 3 and genome:
            QD_ARCHIVE.setdefault(cell, list(genome))
            n += 1
    return n


def save_archive(path: Path | None = None) -> int:
    """Persist QD_ARCHIVE so the NEXT run's load_archive() can seed from it.
    Call at the end of a real pipeline run (see ensemble_leftover.run_prepass),
    not just from the separate arc_mcts.run_challenges() entry point."""
    p = path or ARCHIVE_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        p.write_text(json.dumps({"cells": {str(k): v for k, v in QD_ARCHIVE.items()}}))
    except OSError:
        return 0
    return len(QD_ARCHIVE)


N_SEEDED_FROM_ARCHIVE = load_archive()


def _noop(x: Arr) -> Arr:
    return x.copy()


def _atoms() -> list[tuple[str, Op]]:
    atoms: list[tuple[str, Op]] = []
    if d8_ops is None:
        atoms.append(("id", _noop))
        return atoms
    atoms.extend(d8_ops())
    for bgm in ("mode", "zero", "corner"):
        atoms.append((f"crop[{bgm}]", lambda z, m=bgm: crop_bg(z, m)))
        atoms.append((f"largest[{bgm}]", lambda z, m=bgm: component_crop(z, m, False)))
        atoms.append((f"smallest[{bgm}]", lambda z, m=bgm: component_crop(z, m, True)))
        atoms.append((f"holes[{bgm}]", lambda z, m=bgm: fill_holes(z, m)))
        atoms.append((f"row_span[{bgm}]", lambda z, m=bgm: span_fill(z, 1, m)))
        atoms.append((f"col_span[{bgm}]", lambda z, m=bgm: span_fill(z, 0, m)))
        atoms.append((f"connect[{bgm}]", lambda z, m=bgm: connect_same_color(z, m)))
        atoms.append((f"outline[{bgm}]", lambda z, m=bgm: outline_objects(z, m)))
        atoms.append((f"size_rank[{bgm}]", lambda z, m=bgm: size_rank_recolor(z, m)))
        atoms.append((f"size_rank8[{bgm}]", lambda z, m=bgm: size_rank_recolor(z, m, 8)))
        atoms.append((f"unique_size[{bgm}]", lambda z, m=bgm: unique_size_recolor(z, m)))
        atoms.append((f"unique_size8[{bgm}]", lambda z, m=bgm: unique_size_recolor(z, m, 8)))
        atoms.append((f"size_mode[{bgm}]", lambda z, m=bgm: size_mode_recolor(z, m)))
        atoms.append((f"size_mode8[{bgm}]", lambda z, m=bgm: size_mode_recolor(z, m, 8)))
        atoms.append((f"topology[{bgm}]", lambda z, m=bgm: topology_recolor(z, m)))
        atoms.append((f"topology8[{bgm}]", lambda z, m=bgm: topology_recolor(z, m, 8)))
        atoms.append((f"sym_h[{bgm}]", lambda z, m=bgm: sym_union(z, "h", m)))
        atoms.append((f"sym_v[{bgm}]", lambda z, m=bgm: sym_union(z, "v", m)))
        atoms.append((f"border[{bgm}]", lambda z, m=bgm: border_only(z, m)))
        atoms.append((f"marker[{bgm}]", lambda z, m=bgm: marker_cross(z, m)))
        for d in ("down", "up", "left", "right"):
            atoms.append((f"gravity[{bgm},{d}]", lambda z, dd=d, m=bgm: gravity(z, dd, m)))
    atoms.extend(
        [
            ("rm_border", remove_border),
            ("sep_first", sep_first),
            ("sep_last", sep_last),
            ("sep_largest", sep_largest),
            ("sep_concat_v", sep_concat_v),
            ("sep_concat_h", sep_concat_h),
        ]
    )
    for which in ("first_row", "last_row", "first_col", "last_col"):
        atoms.append((f"line[{which}]", lambda z, w=which: first_last_line(z, w)))
    for how in ("h_id", "v_id", "h_flip", "v_flip", "h_rot180", "v_rot180"):
        atoms.append((f"concat[{how}]", lambda z, h=how: concat_pair(z, h)))
    return atoms


ATOMS = _atoms()
N_ATOMS = len(ATOMS)
ATOM_PRIOR[:N_ATOMS] = 1.0


def _family_of(atom_id: int) -> int:
    name = ATOMS[int(atom_id) % N_ATOMS][0]
    if name in {"id", "r90", "r180", "r270", "flipud", "fliplr", "transpose", "anti_t"}:
        return 0
    if any(s in name for s in ("largest", "smallest", "size_rank", "keep", "marker")):
        return 2
    return 1


def task_cell(train: list[dict[str, Any]]) -> tuple[int, int, int]:
    """MAP-Elites behavior cell from the scoring-relevant axes: shape, scale, colors."""
    if not train:
        return (0, 1, 1)
    a = to_arr(train[0]["input"])
    b = to_arr(train[0]["output"])
    same = int(a.shape == b.shape)
    ratio = b.size / max(a.size, 1)
    rb = 0 if ratio < 0.6 else (1 if ratio <= 1.5 else 2)
    cb = min(len(np.unique(a)), 9) // 3
    return (same, rb, cb)


def _remember(genome: list[int]) -> None:
    for i in genome:
        if 0 <= int(i) < N_ATOMS:
            ATOM_PRIOR[int(i)] += 1.0


def _ucb_family() -> int:
    t = float(FAMILY_N.sum())
    scores = FAMILY_W / FAMILY_N + np.sqrt(2.0 * math.log(t + 1.0) / FAMILY_N)
    return int(np.argmax(scores))


def _sample_atom() -> int:
    fam = _ucb_family()
    members = [i for i in range(N_ATOMS) if _family_of(i) == fam]
    if not members:
        return int(RNG.integers(0, N_ATOMS))
    pri = np.array([ATOM_PRIOR[i] for i in members], dtype=np.float64)
    pri = pri / pri.sum()
    return int(members[int(RNG.choice(len(members), p=pri))])


def compose(ids: list[int], x: Arr) -> Arr:
    y = x
    for i in ids:
        y = ATOMS[int(i) % N_ATOMS][1](y)
        if not valid(y):
            return x
    return y


def _recolor_pair(ids: list[int], train: list[dict[str, Any]]) -> tuple[bool, Optional[dict[int, int]]]:
    if not ids or not train:
        return False, None
    preds: list[Arr] = []
    truths: list[Arr] = []
    for ex in train:
        pred = compose(ids, to_arr(ex["input"]))
        truth = to_arr(ex["output"])
        if not valid(pred) or pred.shape != truth.shape:
            return False, None
        preds.append(pred)
        truths.append(truth)
    if all(np.array_equal(p, t) for p, t in zip(preds, truths)):
        return True, None
    if infer_recolor is None or apply_map is None:
        return False, None
    mapping = infer_recolor(preds, truths)
    if mapping is not None and all(
        np.array_equal(apply_map(p, mapping), t) for p, t in zip(preds, truths)
    ):
        return True, mapping
    return False, None


def pixel_fit(ids: list[int], train: list[dict[str, Any]]) -> float:
    ok = tot = 0
    for ex in train:
        pred = compose(ids, to_arr(ex["input"]))
        truth = to_arr(ex["output"])
        if pred.shape != truth.shape:
            return 0.0
        tot += pred.size
        ok += int(np.sum(pred == truth))
    return ok / max(tot, 1)


def _bind(ids: list[int], mapping: Optional[dict[int, int]]) -> Op:
    def wrapped(x: Arr) -> Arr:
        y = compose(ids, x)
        if mapping is not None and apply_map is not None:
            y = apply_map(y, mapping)
        return y

    return wrapped


def parametric_ops(train: list[dict[str, Any]]) -> list[Op]:
    extra: list[Op] = []
    if not train:
        return extra
    params: Optional[tuple[int, int]] = None
    ok = True
    for ex in train:
        x, y = to_arr(ex["input"]), to_arr(ex["output"])
        if x.shape[0] == 0 or x.shape[1] == 0 or y.shape[0] % x.shape[0] or y.shape[1] % x.shape[1]:
            ok = False
            break
        sy, sx = y.shape[0] // x.shape[0], y.shape[1] // x.shape[1]
        if sy < 1 or sx < 1:
            ok = False
            break
        if params is None:
            params = (sy, sx)
        elif params != (sy, sx):
            ok = False
            break
    if ok and params and params != (1, 1):
        sy, sx = params
        extra.append(lambda z, a=sy, b=sx: upscale(z, a, b))
        extra.append(lambda z, a=sy, b=sx: tile_to(z, a, b))
        for odd in ("rot180", "fliplr", "flipud"):
            extra.append(lambda z, a=sy, b=sx, o=odd: band_tile(z, a, b, o))
            extra.append(lambda z, a=sy, b=sx, o=odd: checker_tile(z, a, b, o))
    dparams: Optional[tuple[int, int]] = None
    dok = True
    for ex in train:
        x, y = to_arr(ex["input"]), to_arr(ex["output"])
        if y.shape[0] == 0 or y.shape[1] == 0 or x.shape[0] % y.shape[0] or x.shape[1] % y.shape[1]:
            dok = False
            break
        fy, fx = x.shape[0] // y.shape[0], x.shape[1] // y.shape[1]
        if fy < 2 or fx < 2:
            dok = False
            break
        if dparams is None:
            dparams = (fy, fx)
        elif dparams != (fy, fx):
            dok = False
            break
    if dok and dparams:
        fy, fx = dparams
        extra.append(lambda z, a=fy, b=fx: downscale(z, a, b))
    return extra


def _recolor_fn(fn: Op, train: list[dict[str, Any]]) -> tuple[bool, Optional[dict[int, int]]]:
    preds: list[Arr] = []
    truths: list[Arr] = []
    for ex in train:
        pred = fn(to_arr(ex["input"]))
        truth = to_arr(ex["output"])
        if not valid(pred) or pred.shape != truth.shape:
            return False, None
        preds.append(pred)
        truths.append(truth)
    if all(np.array_equal(p, t) for p, t in zip(preds, truths)):
        return True, None
    if infer_recolor is None or apply_map is None:
        return False, None
    mapping = infer_recolor(preds, truths)
    if mapping is not None and all(
        np.array_equal(apply_map(p, mapping), t) for p, t in zip(preds, truths)
    ):
        return True, mapping
    return False, None


class Node:
    __slots__ = ("prog", "n", "best", "children", "untried")

    def __init__(self, prog: tuple[int, ...]):
        self.prog = prog
        self.n = 0
        self.best = 0.0
        self.children: dict[int, Node] = {}
        self.untried: Optional[list[int]] = None

    def q(self) -> float:
        return self.best


def _puct(parent: Node, action: int, child: Node) -> float:
    prior = float(ATOM_PRIOR[int(action) % N_ATOMS]) / max(float(ATOM_PRIOR[:N_ATOMS].sum()), 1e-9)
    return child.q() + C_PUCT * prior * math.sqrt(parent.n + 1) / (1 + child.n)


def _rollout(prog: list[int], train: list[dict[str, Any]], depth_left: int) -> float:
    cur = list(prog)
    best = pixel_fit(cur, train) if cur else 0.0
    used_fam: list[int] = []
    for _ in range(depth_left):
        aid = _sample_atom()
        used_fam.append(_family_of(aid))
        cur.append(aid)
        sc = pixel_fit(cur, train)
        if sc > best:
            best = sc
        ok, _ = _recolor_pair(cur, train)
        if ok:
            best = 1.0
            break
    for fam in used_fam:
        FAMILY_N[fam] += 1.0
        FAMILY_W[fam] += best
    return best


def mcts_programs(
    train: list[dict[str, Any]],
    *,
    n_sims: int = 160,
    deadline: float = 0.0,
) -> list[tuple[list[int], Op]]:
    winners: list[tuple[list[int], Op]] = []
    seen: set[tuple[int, ...]] = set()

    def consider(g: list[int]) -> bool:
        key = tuple(g)
        if key in seen:
            return False
        ok, mapping = _recolor_pair(g, train)
        if not ok:
            return False
        seen.add(key)
        winners.append((g, _bind(g, mapping)))
        _remember(g)
        QD_ARCHIVE.setdefault(task_cell(train), g)
        return True

    for i in range(N_ATOMS):
        if deadline and time.time() > deadline:
            return winners
        consider([i])
        if len(winners) >= 4:
            return winners
    for fn in parametric_ops(train):
        if deadline and time.time() > deadline:
            return winners
        ok, mapping = _recolor_fn(fn, train)
        if ok:
            winners.append(
                (
                    [-1],
                    lambda z, f=fn, m=mapping: (
                        apply_map(f(z), m) if m and apply_map is not None else f(z)
                    ),
                )
            )
            if len(winners) >= 4:
                return winners
    if winners:
        return winners

    # Leftover JEPA: try nearest-cell genomes before PUCT (latent transfer).
    try:
        from jepa_leftover import predict_genomes

        for g in predict_genomes(train):
            if deadline and time.time() > deadline:
                return winners
            consider(g)
            if len(winners) >= 4:
                return winners
    except Exception:
        pass

    root = Node(())
    seed = QD_ARCHIVE.get(task_cell(train))
    # Distilled prior: try high-frequency atoms first (quality-diversity archive).
    order = list(range(N_ATOMS))
    order.sort(key=lambda i: -ATOM_PRIOR[i])
    if seed:
        order = [i for i in seed if 0 <= i < N_ATOMS] + [i for i in order if i not in seed]
    root.untried = order
    for _sim in range(n_sims):
        if deadline and time.time() > deadline:
            break
        node = root
        path = [node]
        prog: list[int] = []
        while node.untried is not None and not node.untried and node.children and len(prog) < MAX_DEPTH:
            action = max(node.children, key=lambda a: _puct(node, a, node.children[a]))
            node = node.children[action]
            prog.append(action)
            path.append(node)
        if len(prog) < MAX_DEPTH:
            if node.untried is None:
                order = list(range(N_ATOMS))
                order.sort(key=lambda i: -ATOM_PRIOR[i])
                node.untried = order
            # progressive widening: open a new child when n^0.5 grows
            if node.untried and (not node.children or node.n ** 0.5 >= len(node.children)):
                action = node.untried.pop()
                child = Node(tuple(prog + [action]))
                node.children[action] = child
                prog.append(action)
                path.append(child)
                node = child
        if consider(prog):
            reward = 1.0
            if len(winners) >= 4:
                break
        else:
            reward = _rollout(prog, train, max(0, MAX_DEPTH - len(prog)))
            if reward >= 1.0 - 1e-9:
                consider(prog)
        for nd in path:
            nd.n += 1
            nd.best = max(nd.best, reward)
    return winners


def solve_one(task: dict[str, Any], deadline: float = 0.0) -> Optional[dict[str, Any]]:
    train = task.get("train") or []
    tests = task.get("test") or []
    if not train or not tests:
        return None
    wins = mcts_programs(train, deadline=deadline)
    if not wins:
        return None
    # Ensemble: prefer two grids from different op families (MAP-Elites diversity),
    # not two programs that emit the same grid.
    ranked: list[tuple[int, Op]] = []
    for g, fn in wins:
        fam = _family_of(g[0]) if g and g[0] >= 0 else 1
        ranked.append((fam, fn))
    ranked.sort(key=lambda z: z[0])
    outs = []
    two = True
    for te in tests:
        x = to_arr(te["input"])
        by_fam: dict[int, Arr] = {}
        extra: list[Arr] = []
        seen: set[tuple] = set()
        for fam, fn in ranked:
            y = fn(x)
            if y is None or not valid(y):
                continue
            hh = tuple(map(tuple, np.asarray(y).tolist()))
            if hh in seen:
                continue
            seen.add(hh)
            arr = np.asarray(y)
            if fam not in by_fam:
                by_fam[fam] = arr
            else:
                extra.append(arr)
        grids = list(by_fam.values()) + extra
        if not grids:
            return None
        if len(grids) < 2:
            two = False
        outs.append(
            {
                "attempt": to_list(grids[0]),
                "alt": to_list(grids[1]) if len(grids) > 1 else None,
                "src": "mcts-qd",
            }
        )
    return {
        "verified": True,
        "n_verified": len(wins),
        "two_distinct": two,
        "outputs": outs,
        "src": "mcts-qd",
    }


def _task_work(task: dict[str, Any]) -> int:
    def cells(grid: Any) -> int:
        if not grid or not grid[0]:
            return 0
        return len(grid) * len(grid[0])

    n = 0
    for p in task.get("train") or []:
        n += cells(p.get("input")) + cells(p.get("output"))
    for p in task.get("test") or []:
        n += cells(p.get("input"))
    return n


def adversarial_self_play(n_tasks: int = 20, task_budget: float = 0.3) -> dict[str, Any]:
    """Teacher programs invent tasks; skip cells the archive already solves (adversary)."""
    n_ok = n_hard = 0
    t0 = time.time()
    for _ in range(n_tasks):
        teacher = [_sample_atom() for _ in range(int(RNG.integers(1, 3)))]
        h = int(RNG.integers(3, 8))
        w = int(RNG.integers(3, 8))
        n_col = int(RNG.integers(2, 5))
        pairs = []
        ok_t = True
        for _k in range(3):
            inp = RNG.integers(0, n_col, size=(h, w), dtype=np.int32)
            out = compose(teacher, inp)
            if not valid(out):
                ok_t = False
                break
            pairs.append({"input": to_list(inp), "output": to_list(out)})
        if not ok_t or not _recolor_pair(teacher, pairs)[0]:
            continue
        cell = task_cell(pairs)
        elite = QD_ARCHIVE.get(cell)
        if elite and _recolor_pair(elite, pairs)[0]:
            continue
        n_hard += 1
        wins = mcts_programs(pairs, n_sims=48, deadline=time.time() + task_budget)
        if wins:
            n_ok += 1
            _remember(teacher)
    return {
        "self_play_solved": n_ok,
        "self_play_hard": n_hard,
        "self_play_sec": round(time.time() - t0, 2),
        "archive_cells": len(QD_ARCHIVE),
    }


def run_challenges(challenges: dict[str, Any], *, budget_s: float = 90.0) -> dict[str, Any]:
    t0 = time.time()
    deadline_all = t0 + budget_s
    play_budget = min(18.0, max(5.0, budget_s * 0.18))
    play = adversarial_self_play(n_tasks=16, task_budget=0.28)
    results: dict[str, Any] = {}
    skip: list[str] = []
    # Curriculum: cheap/small tasks first so MAP-Elites fills before hard grids.
    keys = sorted(challenges.keys(), key=lambda k: (_task_work(challenges[k]), k))
    for i, tid in enumerate(keys):
        remain = deadline_all - time.time()
        if remain < 1.0:
            break
        per = min(1.8, max(0.25, remain / max(len(keys) - i, 1)))
        hit = solve_one(challenges[tid], deadline=time.time() + per)
        if not hit:
            continue
        results[tid] = hit
        if hit.get("two_distinct"):
            skip.append(tid)
    payload = {
        "results": results,
        "n_verified": len(results),
        "skip_ttt": skip,
        "elapsed": round(time.time() - t0, 2),
        "n_atoms": N_ATOMS,
        "play": play,
        "play_budget_s": play_budget,
        "archive_cells": len(QD_ARCHIVE),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps({"results": results, "meta": payload}))
    try:
        ARCHIVE_PATH.write_text(
            json.dumps({"cells": {str(k): v for k, v in QD_ARCHIVE.items()}})
        )
    except Exception:
        pass
    return payload


def smoke_known(challenges: dict[str, Any], ids: list[str]) -> dict[str, Any]:
    t0 = time.time()
    hits = {}
    for tid in ids:
        if tid not in challenges:
            hits[tid] = False
            continue
        hit = solve_one(challenges[tid], deadline=time.time() + 8.0)
        hits[tid] = bool(hit)
    return {"hits": hits, "elapsed": round(time.time() - t0, 2), "n_atoms": N_ATOMS}


if __name__ == "__main__":
    data_dir = Path(os.environ.get("DATA_DIR", "data"))
    path = data_dir / "arc-agi_training_challenges.json"
    tasks = json.loads(path.read_text()) if path.exists() else {}
    known = ["00576224", "0d3d703e", "070dd51e", "08ed6ac7"]
    print(json.dumps(smoke_known(tasks, known), indent=2))


# ===== CELL 12 =====
%%writefile ensemble_leftover.py
"""Leftover ensemble on the mikelou1 31.81 JEPA/TTT floor.

Methodologies §8.2: rank error-diverse families, not extra copies of one solver.
Members (CPU leftover only — TTT bytes frozen):

    A  leftover_grpo   train-exact unaries + group-relative rank
    B  MCTS / JEPA     compositions + nearest-cell genome transfer

pass@2: attempt_1 from leftover if train-exact; attempt_2 prefers a different
family (TTT demoted in merge). skip_ttt only when every test item has two
distinct verified grids. Shared leftover budget, not 90s × N members.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from leftover_grpo import (
    merge_monotonic,
    rank_group,
    skip_ttt_ok,
    solve_task as grpo_solve,
)

WORK = Path(os.environ.get("WORKSPACE_DIR", "/kaggle/working"))
RESULTS_PATH = WORK / "ensemble_leftover_results.json"
SKIP_PATH = WORK / "skip_ttt.json"
MCTS_BUDGET_S = float(os.environ.get("ENSEMBLE_MCTS_S", "60"))


def _as_grpo_pack(mcts_hit: dict[str, Any] | None) -> dict[str, Any] | None:
    if not mcts_hit or not mcts_hit.get("verified"):
        return None
    outs = []
    for o in mcts_hit.get("outputs") or []:
        rec = {
            "verified": True,
            "two_distinct": bool(o.get("alt")),
            "attempt": o.get("attempt"),
            "alt": o.get("alt"),
            "src": "mcts-jepa",
        }
        outs.append(rec)
    if not outs:
        return None
    two = bool(mcts_hit.get("two_distinct"))
    return {
        "verified": True,
        "n_verified": int(mcts_hit.get("n_verified") or 1),
        "two_distinct": two,
        "skip_ttt": skip_ttt_ok(two),
        "outputs": outs,
        "src": "mcts-jepa",
    }


def _merge_member_packs(a: dict[str, Any], b: dict[str, Any] | None) -> dict[str, Any]:
    """Union train-exact outputs; skip_ttt only if every test has two distinct grids."""
    if not b:
        return a
    outs = []
    n_tests = max(len(a.get("outputs") or []), len(b.get("outputs") or []))
    all_two = n_tests > 0
    n_verified = 0
    for i in range(n_tests):
        oa = (a.get("outputs") or [None])[i] if i < len(a.get("outputs") or []) else None
        ob = (b.get("outputs") or [None])[i] if i < len(b.get("outputs") or []) else None
        grids: list[tuple[str, Any]] = []
        seen: set[str] = set()

        def _add(src: str, g) -> None:
            if not g:
                return
            key = json.dumps(g)
            if key in seen:
                return
            seen.add(key)
            grids.append((src, g))

        if oa:
            _add("grpo", oa.get("attempt"))
            _add("grpo", oa.get("alt"))
        if ob:
            _add("mcts", ob.get("attempt"))
            _add("mcts", ob.get("alt"))
        if not grids:
            all_two = False
            outs.append({"verified": False, "two_distinct": False})
            continue
        n_verified += 1
        two = len(grids) >= 2
        if not two:
            all_two = False
        rec = {
            "verified": True,
            "two_distinct": two,
            "attempt": grids[0][1],
            "src": grids[0][0],
            "members": [s for s, _ in grids],
        }
        if two:
            rec["alt"] = grids[1][1]
        outs.append(rec)
    return {
        "verified": n_verified > 0,
        "n_verified": n_verified,
        "two_distinct": all_two,
        "skip_ttt": skip_ttt_ok(all_two),
        "outputs": outs,
        "src": "ensemble-grpo-mcts-jepa",
    }


def solve_task(task: dict[str, Any], *, mcts_deadline: float = 0.0) -> dict[str, Any]:
    grpo = grpo_solve(task)
    mcts_pack = None
    if mcts_deadline and time.time() < mcts_deadline and not grpo.get("two_distinct"):
        try:
            from arc_mcts import solve_one

            hit = solve_one(task, deadline=mcts_deadline)
            mcts_pack = _as_grpo_pack(hit)
        except Exception:
            mcts_pack = None
    return _merge_member_packs(grpo, mcts_pack)


def resolve_arc_path(filename: str) -> Path:
    from leftover_grpo import resolve_arc_path as _r

    return _r(filename)


def run_prepass(challenges: dict[str, Any] | None = None, *, budget_s: float = MCTS_BUDGET_S) -> dict[str, Any]:
    if challenges is None:
        rerun = os.getenv("KAGGLE_IS_COMPETITION_RERUN")
        name = "arc-agi_test_challenges.json" if rerun else "arc-agi_evaluation_challenges.json"
        path = resolve_arc_path(name)
        challenges = json.loads(path.read_text()) if path.is_file() else {}
    t0 = time.time()
    deadline = t0 + max(5.0, budget_s)
    results: dict[str, Any] = {}
    skip: list[str] = []
    n_verified = 0
    n_mcts = 0
    keys = sorted(challenges.keys())
    for i, tid in enumerate(keys):
        remain = deadline - time.time()
        per = 0.0
        if remain > 1.0:
            per = min(1.6, max(0.2, remain / max(len(keys) - i, 1)))
        pack = solve_task(challenges[tid], mcts_deadline=time.time() + per if per else 0.0)
        if pack.get("src") == "ensemble-grpo-mcts-jepa" and any(
            "mcts" in (o.get("members") or []) for o in pack.get("outputs") or []
        ):
            n_mcts += 1
        results[tid] = pack
        if pack.get("verified"):
            n_verified += 1
        if pack.get("skip_ttt"):
            skip.append(tid)
    n_archive_before = n_archive_after = 0
    try:
        from arc_mcts import N_SEEDED_FROM_ARCHIVE, save_archive

        n_archive_before = N_SEEDED_FROM_ARCHIVE
        n_archive_after = save_archive()
    except Exception:
        pass

    payload = {
        "results": results,
        "skip_ttt": skip,
        "n_verified": n_verified,
        "n_tasks": len(challenges),
        "n_mcts_hits": n_mcts,
        "elapsed": round(time.time() - t0, 2),
        "src": "ensemble-grpo-mcts-jepa",
        "members": ["leftover_grpo", "mcts_jepa"],
        # Cross-run transfer: how many nearest-cell genomes this run started
        # with (seeded from a prior run's dump) vs. ends with (persisted for
        # the next one). See arc_mcts.load_archive / save_archive.
        "archive_cells_end": n_archive_after,
        "archive_cells_grew_by": max(0, n_archive_after - n_archive_before),
    }
    WORK.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload))
    SKIP_PATH.write_text(json.dumps(sorted(skip)))
    return payload


__all__ = ["run_prepass", "solve_task", "merge_monotonic", "skip_ttt_ok", "rank_group"]


# ===== CELL 13 =====
%%writefile qwen38_leftover.py
"""Independent Qwen3.8-prompted solver — a third, genuinely separate candidate
source ensembled alongside NVARC's LoRA-TTT phases (phase 1 + phase 2).

Why a separate solver rather than pointing NVARC's own TTT pipeline at a
bigger checkpoint: arc_solver.py's ARC_VOCAB / USER_TOKEN_ID / ASSISTANT_TOKEN_ID
/ PAD_ID / EOS_ID are hardcoded to the specific pruned tokenizer that
qwen3_4b_grids15_sft139 was fine-tuned with (grid digits "0"-"9" map directly
to token ids 0-9). A stock Qwen3.8 checkpoint's real tokenizer does not have
that layout, so routing it through arc_solver.py's DFS/vocab-constrained
decoding would silently produce garbage rather than a working ensemble
member. This module instead treats Qwen3.8 as a normal chat model: render
each task as text, ask for the output grid, sample a handful of independent
completions per test output, and write them into the exact shard format
ArcDecoder.load_decoded_results() already expects — so they pool with
NVARC's candidates in the FINAL cell's run_selection_algo() as a third,
independently-failing voter (same diversity rationale as pairing GLM with
Qwen in the kaggle-solver Actor ensemble).

Model loading is intentionally the *simple*, broadly-compatible path
(plain `transformers`, 4-bit via bitsandbytes, device_map="auto" across
whatever GPUs are attached) rather than vLLM: this notebook has no verified
offline vLLM wheelhouse the way the ARC-AGI-3 Duck harness kernel does, and
4-bit quantization of a ~8B/27B-class model comfortably fits a single L4
without needing a specialized serving stack. QWEN38_MODEL_DIR below is the
one thing that needs confirming against whatever Qwen3.8 Kaggle Model
dataset is actually attached — it is NOT verified against this specific
competition's environment; check it resolves before trusting a real run.
"""

from __future__ import annotations

import argparse
import bz2
import glob
import json
import os
import pickle
import re
import time
from pathlib import Path
from typing import Optional

import numpy as np

# One clearly-isolated place to fix once the actual attached dataset slug is
# known. Falls back to a directory scan (mirrors arc_solver.resolve_model_dir)
# so a differently-named Kaggle Model attachment still resolves.
QWEN38_MODEL_DIR = os.environ.get("ARC_QWEN38_MODEL_PATH", "")
_QWEN38_CANDIDATES = [
    "/kaggle/input/models/qwen/qwen3.8/transformers/27b-fp8/1",
    "/kaggle/input/models/foysalemonshanto/qwen3-8-27b-fp8-repacked-v1/pytorch/hf-fp8/1",
]


def resolve_qwen38_dir() -> str:
    if QWEN38_MODEL_DIR and os.path.isdir(QWEN38_MODEL_DIR):
        return QWEN38_MODEL_DIR
    for c in _QWEN38_CANDIDATES:
        if os.path.isfile(os.path.join(c, "config.json")):
            return c
    for c in glob.glob("/kaggle/input/**/config.json", recursive=True):
        d = os.path.dirname(c)
        if "qwen3" in d.lower() and "8" in d:
            return d
    raise FileNotFoundError(
        "No Qwen3.8 checkpoint found under /kaggle/input — attach the model "
        "dataset and/or set ARC_QWEN38_MODEL_PATH before running this phase."
    )


# --------------------------------------------------------------------------- grid <-> text
def _grid_to_text(grid: list[list[int]]) -> str:
    return "\n".join(" ".join(str(int(v)) for v in row) for row in grid)


def _render_prompt(train: list[dict], test_input: list[list[int]]) -> str:
    parts = [
        "You solve ARC-AGI puzzles. Each puzzle gives input/output grid pairs "
        "that share one transformation rule. Grids are rows of digits 0-9 "
        "separated by spaces, one row per line. Find the rule from the "
        "examples and apply it to the test input.",
        "",
    ]
    for i, pair in enumerate(train):
        parts.append(f"Example {i + 1} input:")
        parts.append(_grid_to_text(pair["input"]))
        parts.append(f"Example {i + 1} output:")
        parts.append(_grid_to_text(pair["output"]))
        parts.append("")
    parts.append("Test input:")
    parts.append(_grid_to_text(test_input))
    parts.append("")
    parts.append(
        "Reply with ONLY the test output grid in the same row-of-digits "
        "format, inside a fenced block like:\n```\n0 1 2\n3 4 5\n```\n"
        "No explanation."
    )
    return "\n".join(parts)


_GRID_FENCE_RE = re.compile(r"```(?:\w*\n)?(.*?)```", re.S)


def _parse_grid(text: str) -> Optional[np.ndarray]:
    fence = _GRID_FENCE_RE.search(text)
    body = fence.group(1) if fence else text
    rows = []
    for line in body.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        digits = re.findall(r"-?\d", line.replace(",", " "))
        if not digits:
            continue
        rows.append([int(d) for d in digits])
    if not rows:
        return None
    width = len(rows[0])
    if any(len(r) != width for r in rows):
        return None
    arr = np.array(rows, dtype=int)
    if arr.ndim != 2 or arr.size == 0 or arr.shape[0] > 30 or arr.shape[1] > 30:
        return None
    if arr.min() < 0 or arr.max() > 9:
        return None
    return arr


# --------------------------------------------------------------------------- model
def load_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    model_dir = resolve_qwen38_dir()
    print(f"[qwen38] loading {model_dir}", flush=True)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    quant_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        device_map="auto",
        quantization_config=quant_cfg,
        trust_remote_code=True,
    )
    model.eval()
    return tok, model


def sample_completion(tok, model, prompt: str, temperature: float, max_new_tokens: int):
    import torch

    messages = [{"role": "user", "content": prompt}]
    chat = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(chat, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            return_dict_in_generate=True,
            output_scores=True,
        )
    gen_ids = out.sequences[0, inputs["input_ids"].shape[-1]:]
    text = tok.decode(gen_ids, skip_special_tokens=True)

    # Average negative log-prob of the generated tokens as a NVARC-comparable
    # confidence score (lower = more confident, same convention as beam_score /
    # score_aug in arc_solver.py, which are themselves average per-token losses).
    if out.scores:
        logprobs = []
        for step_scores, tok_id in zip(out.scores, gen_ids):
            lp = torch.log_softmax(step_scores[0].float(), dim=-1)[tok_id]
            logprobs.append(lp.item())
        neg_avg_logprob = -float(np.mean(logprobs)) if logprobs else float("inf")
    else:
        neg_avg_logprob = float("inf")
    return text, neg_avg_logprob


# --------------------------------------------------------------------------- phase entry point
def run_qwen38_phase(
    keys: list[str],
    queries: dict,
    out_dir: str,
    end_time: float,
    n_samples: int = 5,
    temperature: float = 0.7,
    max_new_tokens: int = 900,
) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    tok, model = load_model()
    n_written = n_tasks = 0
    for key in keys:
        if time.time() > end_time:
            print(f"[qwen38] out of time; stopping before {key}", flush=True)
            break
        q = queries[key]
        prompt = _render_prompt(q["train"], q["test"][0]["input"])
        samples = []
        for i in range(n_samples):
            if time.time() > end_time:
                break
            try:
                text, score = sample_completion(tok, model, prompt, temperature, max_new_tokens)
                grid = _parse_grid(text)
            except Exception as exc:  # noqa: BLE001
                print(f"[qwen38] {key} sample {i} failed: {exc}", flush=True)
                continue
            if grid is None:
                continue
            samples.append({"beam_score": score, "score_aug": [score], "solution": grid})
        if samples:
            with bz2.BZ2File(os.path.join(out_dir, key), "w") as f:
                pickle.dump(samples, f)
            n_written += 1
        n_tasks += 1
        if n_tasks % 5 == 0:
            print(
                f"[qwen38] {n_tasks}/{len(keys)} outputs processed, "
                f"{n_written} with >=1 valid sample, remaining={(end_time - time.time())/60:.1f}min",
                flush=True,
            )
    return {"n_outputs": n_tasks, "n_written": n_written}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--end-time", type=float, required=True)
    ap.add_argument("--keys-file", type=str, default="")
    ap.add_argument("--test-path", type=str, required=True)
    ap.add_argument("--out-dir", type=str, default="/kaggle/inference_outputs_qwen38")
    ap.add_argument("--n-samples", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()

    from arc_loader import ArcDataset

    data = ArcDataset.from_file(args.test_path)
    split = data.split_multi_replies()
    if args.keys_file:
        keys = json.load(open(args.keys_file))
    else:
        keys = split.keys

    result = run_qwen38_phase(
        keys=keys,
        queries=split.queries,
        out_dir=args.out_dir,
        end_time=args.end_time,
        n_samples=args.n_samples,
        temperature=args.temperature,
    )
    print(f"[qwen38] done {json.dumps(result)}", flush=True)


if __name__ == "__main__":
    main()


# ===== CELL 14 =====
%%writefile qd_archive.json
{"cells": {"(1, 1, 1)": [0], "(1, 1, 2)": [14], "(1, 1, 0)": [16], "(0, 1, 0)": [3], "(0, 1, 1)": [7]}}


# ===== CELL 15 =====
# CPU leftover (train-exact GRPO + MCTS/nearest-cell JEPA). Does not load Qwen.
import os, time
os.environ.setdefault("ENSEMBLE_MCTS_S", "90")
from ensemble_leftover import run_prepass
t0 = time.time()
payload = run_prepass()
print(
    f"[ensemble] tasks={payload['n_tasks']} verified={payload['n_verified']} "
    f"skip_ttt={len(payload['skip_ttt'])} mcts_hits={payload.get('n_mcts_hits', 0)} "
    f"wall={time.time()-t0:.1f}s"
)
print("[ensemble] skip_ttt", payload["skip_ttt"][:20])
print(
    f"[ensemble] qd_archive: seeded={payload.get('archive_cells_end', 0) - payload.get('archive_cells_grew_by', 0)} "
    f"grew_by={payload.get('archive_cells_grew_by', 0)} end={payload.get('archive_cells_end', 0)} "
    f"(nearest-cell genome transfer across runs — see arc_mcts.load_archive/save_archive; "
    f"harvest /kaggle/working/qd_archive.json after a real run to seed the next push)"
)


# ===== CELL 16 =====
# Phase 1 — LB-proven NVARC TTT (perfpatch), cheap-first, 4×L4.
import subprocess, sys, time, os
os.environ.update({
    "UNSLOTH_DISABLE_STATISTICS": "1",
    "TRITON_PTXAS_PATH": "/usr/local/cuda/bin/ptxas",
    "OMP_NUM_THREADS": "12",
    "PYTHONHASHSEED": "0",
    "ARC_OUT_DIR": "/kaggle/inference_outputs",
})
phase1_start = time.time()
rc = subprocess.call([sys.executable, "starter.py", "--end-time", f"{global_end_time}", "--order", "cheap"])
print(f"phase-1 rc={rc} took {(time.time()-phase1_start)/60:.1f} min; remaining {(global_end_time-time.time())/60:.1f} min")


# ===== CELL 17 =====
# Phase 2 — leftover time: (a) unreached tasks (b) starved outputs (<2 unique).
# skip_ttt keys are excluded. Phase-1 shards are never rewritten.
import os, sys, json, time, subprocess
from arc_loader import ArcDataset
from arc_decoder import ArcDecoder

def remaining():
    return global_end_time - time.time()

test_path = ("/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json" if RERUN
             else "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json")
data = ArcDataset.from_file(test_path)
debug = os.getenv("ARC_DEBUG_KEYS", "0934a4d8,36a08778,981571dc,aa4ec2a5").split(",")
keys_in_scope = data.keys if RERUN else [k for k in data.keys if k in debug]
skip = set()
if os.path.exists("/kaggle/working/skip_ttt.json"):
    skip = set(json.load(open("/kaggle/working/skip_ttt.json")))
keys_in_scope = [k for k in keys_in_scope if k not in skip]

dec = ArcDecoder(data.split_multi_replies(), n_guesses=2)
dec.load_decoded_results("/kaggle/inference_outputs")
stats = dec.candidate_stats()

unprocessed, starved = [], {}
for k in keys_in_scope:
    n_out = len(data.queries[k]["test"])
    outs = [f"{k}_{i}" for i in range(n_out)]
    if not any(o in stats for o in outs):
        unprocessed.append(k)
        continue
    n_starved = sum(1 for o in outs if stats.get(o, {"unique": 0})["unique"] < 2)
    if n_starved:
        starved[k] = n_starved

print(f"[phase-2] unprocessed={len(unprocessed)} starved_tasks={len(starved)} remaining={remaining()/60:.1f} min")
json.dump({"unprocessed": unprocessed, "starved": starved}, open("/kaggle/working/phase2_plan.json", "w"))

base_env = dict(os.environ, UNSLOTH_DISABLE_STATISTICS="1", TRITON_PTXAS_PATH="/usr/local/cuda/bin/ptxas",
                OMP_NUM_THREADS="12", PYTHONHASHSEED="0")

def run_phase(name, keys, env_overrides, out_dir):
    if not keys or remaining() < 20 * 60:
        print(f"[phase-2:{name}] skipped (keys={len(keys)}, remaining={remaining()/60:.1f} min)")
        return
    keys_file = f"/kaggle/working/keys_{name}.json"
    json.dump(keys, open(keys_file, "w"))
    env = dict(base_env, ARC_OUT_DIR=out_dir, **{k: str(v) for k, v in env_overrides.items()})
    t = time.time()
    rc = subprocess.call([sys.executable, "starter.py", "--end-time", f"{global_end_time}", "--keys-file", keys_file, "--order", "file"], env=env)
    print(f"[phase-2:{name}] rc={rc} keys={len(keys)} took {(time.time()-t)/60:.1f} min; remaining {remaining()/60:.1f} min")

from starter import estimated_work
unprocessed = sorted(unprocessed, key=lambda k: estimated_work(data.queries[k]))
run_phase("catchup", unprocessed, {}, "/kaggle/inference_outputs")

deep_keys = sorted(starved, key=lambda k: (-starved[k], estimated_work(data.queries[k])))
if deep_keys and remaining() >= 20 * 60:
    per_task = max(600.0, min(2400.0, (remaining() - 300) * 4.0 / len(deep_keys)))
    deep_cfg = dict(ARC_LORA_SEED=137, ARC_TRAIN_AUG_SEED=17, ARC_EVAL_AUG_SEED=29, ARC_N_EVAL_AUG=3,
                    ARC_MIN_PROB=0.1, ARC_DFS_WINDOW=600, ARC_TASK_CAP=int(per_task), ARC_SCORE_SEED_OFFSET=7)
    print(f"[phase-2:deep] per-task cap {per_task:.0f}s, config {deep_cfg}")
    run_phase("deep", deep_keys, deep_cfg, "/kaggle/inference_outputs_deep")


# ===== CELL 18 =====
# Phase 3 — independent Qwen3.8-prompted solver, ensembled (not substituted)
# alongside NVARC's TTT/DFS candidates. See qwen38_leftover.py docstring for
# why this is a separate chat-prompted solver rather than routing Qwen3.8
# through arc_solver.py's tokenizer-specific DFS decoding.
import time as _q_time

QWEN38_RESERVE_S = 15 * 60          # leave headroom for the FINAL pooling cell
QWEN38_MAX_BUDGET_S = 90 * 60       # cap: this is a supplementary voter, not the primary solver

qwen38_remaining = global_end_time - _q_time.time() - QWEN38_RESERVE_S
if qwen38_remaining < 15 * 60:
    print(f"[phase-3:qwen38] skipped, only {qwen38_remaining/60:.1f} min left after reserve")
else:
    qwen38_end_time = _q_time.time() + min(qwen38_remaining, QWEN38_MAX_BUDGET_S)
    try:
        from qwen38_leftover import run_qwen38_phase
        split = data.split_multi_replies()
        qwen38_keys = [k for k in split.keys if k not in skip]
        q_result = run_qwen38_phase(
            keys=qwen38_keys,
            queries=split.queries,
            out_dir="/kaggle/inference_outputs_qwen38",
            end_time=qwen38_end_time,
        )
        print(f"[phase-3:qwen38] {q_result}")
    except Exception as exc:
        # A supplementary voter failing must never take down the submission —
        # NVARC's primary + deep candidates are already on disk regardless.
        import traceback
        print(f"[phase-3:qwen38] FAILED, continuing without it: {exc}")
        traceback.print_exc()


# ===== CELL 19 =====
# Pool primary + deep + qwen38 under score_kgmon. Identity fallback. Leftover JEPA/GRPO → attempt_1.
import os, json, hashlib
from pathlib import Path
from arc_loader import ArcDataset
from arc_decoder import ArcDecoder
from leftover_grpo import merge_monotonic
from submit_finalize import apply_identity_fallbacks, assert_schema, dump_submission

test_path = ("/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json" if RERUN
             else "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json")
data = ArcDataset.from_file(test_path)
if not RERUN:
    data = data.load_replies("/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_solutions.json")

decoder = ArcDecoder(data.split_multi_replies(), n_guesses=2)
decoder.load_decoded_results("/kaggle/inference_outputs")
decoder.load_decoded_results("/kaggle/inference_outputs_deep", run_name=".deep")
decoder.load_decoded_results("/kaggle/inference_outputs_qwen38", run_name=".qwen38")

selected = decoder.run_selection_algo()
submission = data.get_submission(selected)
n_fallback = apply_identity_fallbacks(submission, data.queries)

lef = Path("/kaggle/working/ensemble_leftover_results.json")
promoted = 0
if lef.is_file():
    leftover = json.loads(lef.read_text())
    submission, promoted = merge_monotonic(submission, leftover)

dump_submission("/kaggle/working/submission.json", submission)
assert_schema(json.load(open("/kaggle/working/submission.json")), data.queries)
print(f"*** wrote submission.json: {len(submission)} tasks, {sum(len(v) for v in submission.values())} outputs, "
      f"{n_fallback} identity fallbacks, leftover_promoted={promoted}, "
      f"sha256={hashlib.sha256(open('/kaggle/working/submission.json','rb').read()).hexdigest()[:12]}")
print("*** submission schema OK")

if not RERUN:
    decoder.benchmark_selection_algos()
    chk = json.load(open("/kaggle/working/submission.json"))
    print("*** Reload score (tasks):", data.validate_submission(chk), "of",
          len([k for k in data.keys if any(f'{k}_{i}' in decoder.decoded_results for i in range(9))]), "attempted")

