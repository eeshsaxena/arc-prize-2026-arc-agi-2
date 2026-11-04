"""R2 rows8 bench (gate G-R, FORGE_PLAN section 3) for Kaggle 4x L4. Runs inside the kit dir that rows8_bench.py
(the kernel script) unpacks: arc_loader.py, arc_decoder.py and arc_solver.py are cells 3-5 of the ROWS8=1 build.

Per task, on its GPU: NVARC's TTT once (worker()'s own code), then the same 16 views per output decoded twice:
  4x4  version 7's 4-row batches, inference_turbo_dfs with its 540 s window (exactly pass A of version 7)
  2x8  rows8_batches() of those batches, merged batches through rows8_dfs() (window 135 s per view capped at 1740 s
       of task clock, OOM split), exactly pass A of the ROWS8=1 build
in ABBA order across tasks (plan.json), 2 tasks per GPU, 4 GPUs in parallel (one process per GPU, CUDA_VISIBLE_DEVICES
and the serialized Unsloth import as in starter.local_worker). A proxy around the model counts every call turbo-DFS
makes. Augmented scoring (worker()'s code) runs once per task after both arms with one cache, so both arms rank a grid
with the same score_aug, and the kgmon ranking of each output is logged per arm.

The TTT, eval-view, batch and scoring code is cut out of worker() in arc_solver.py at fixed anchor lines (blocks()),
so the bench runs exactly what pass A runs. CPU-safe (no CUDA: memory 0), which the CPU test uses.

Merged-LoRA arms (step 1b, optional, MERGED gate in rows8_readout.py; G-R does not read them). NVARC decodes with the
r=256 adapter unmerged on every projection, so a 4-row call may be mostly LoRA overhead. In the tasks whose plan order
has an M ("MAB" = merged block first, "ABM" = last; 4 tasks each), one merge per task runs:
  4x4m  the 4x4 arm's batches with the adapter folded into the base weights (Merger), 2x8m the 2x8 arm's (dropped
        first). The bypass: after the fold every LoRA layer is taken out of the module tree (its parent points at the
        base layer), so neither PEFT nor unsloth's fast LoRA kernels can add the adapter a second time. Before them
        merge_check() compares one batch's logits with the unmerged model (MERGE_MISMATCH: no merged arm for that
        task); after them the base weights come back from a CPU copy taken once after load and are checked bit for
        bit. They only get the time the required work leaves (Budget, a hard stop per arm), and none at all when the
        CPU copies of all workers would not fit in host RAM (MemAvailable, or the cgroup limit when lower).

Records: one JSON object per line in <out>/rows8_r<rank>.jsonl, flushed and fsynced as they happen:
  start   versions, gpu, total_mb, tasks, mem_total_mb, mem_avail_mb (/proc/meminfo), cg_limit_mb, cg_avail_mb
          (cgroup memory limit and what it leaves, None without one)
  pin     ok, why (no merged arms), sites, names, copy_mb, need_mb (copies of the workers not pinned yet),
          workers_left, avail_mb (the lower of MemAvailable and the cgroup's), margin_mb, pinned (page-locked in
          place, else pageable), sec, mem_total_mb, mem_avail_mb, cg_limit_mb, cg_avail_mb, after_mb
  ttt     task, sec, train_peak_mb
  warmup  task, sec
  batch   task, arm, order (0 = first arm), idx, rows, ctx, calls (1-token calls), prefill, sec, window, spend (task
          clock at batch start, TTT included), peak_mb, reserved_mb, beams, spine (top beam tokens - 1), merged,
          pair ([i, j] = the 4x4 batches merged here, else [i]), oom, cut (DFS stopped by the bench deadline), subkeys
          (merged arms: arm 4x4m / 2x8m, order inside the merge, mpos first / last; also in their arm / output records)
  arm     task, arm, order, sec, calls, batches, complete, oom, peak_mb
  output  task, out, arm, scored, n_grids, grids [{h, kg, v, aug}] best first (top 8), top2 [grid, grid],
          complete, views {view key suffix: [beams, best beam score]}
  merge_check  task, mpos, ok, verdict (OK / MERGE_MISMATCH / COPY_MISMATCH), logit_max_d, logit_mean_d (raw logits,
          first step), first_max_d, first_mean_d, rows_max_d, rows_mean_d (log-probs), arc_max_d, eff_first,
          eff_decode, rel_first, rel_decode, agree, agree_strict, agree_rows, n_pos, bu_agree, pre_drift, pre_bad,
          merge_sec, sec (merge_check's docstring)
  restore task, mpos, attempt, sec, drift (max |d| over every LoRA base weight vs the CPU copy), n_bad (tensors not
          bit-identical), bad [[name, max |d|]] (first 10), n_tensors, placed (every LoRA layer back in its parent)
  error   task, arm, where, error, tb
  task    task, sec, outputs, substitute_for
  skip    task, why (merged arms: arm, mpos)
  done    sec
  python bench_rows8.py --deadline <epoch s> --out DIR --challenges JSON --plan plan.json [--model-dir DIR] [--merged 0]
                        [--gpus N] [--only TASK,TASK]
Single-GPU override (rented 1x L4, defaults unchanged): --gpus 1 runs the plan's 8 tasks one after another on GPU 0
in plan order (rank 0's tasks, then rank 1's, ...: ABM MBA BAM MAB MAB BAM MBA ABM, so the 4x4 / 2x8 order stays ABBA);
--only keeps the listed tasks (a smoke run). The deadline is the caller's (a 300 min guard on the rental).
"""
import argparse
import gc
import hashlib
import json
import os
import sys
import textwrap
import time
import traceback

import torch

MODEL_DIR = "/kaggle/input/models/sorokin/qwen3_4b_grids15_sft139/transformers/bfloat16/1"  # worker()'s literal
DFS_STOP = 120      # the DFS of both arms stops this long before the deadline (a cut arm is marked incomplete)
SCORE_STOP = 60     # no new grid is scored this long before the deadline
TASK_STOP = 300     # no new task starts this long before the deadline
MERGED_ARMS = ("4x4m", "2x8m")  # (name, batching): the 4x4 / 2x8 batches decoded with the adapter merged
R28 = 0.85          # budget: 2x8 DFS seconds per 4x4 second (n3 simulated 0.65-0.85: the high end)
M_GO = 0.85         # a merged arm starts only with a budget >= this x its unmerged arm's seconds (the MERGED ratio)
M_SAFETY = 1.05     # the required work's estimate is scaled by this before the merged arms get the rest
M_CAL0 = 1.05       # bench / n3 DFS seconds until this rank has measured a 4x4 arm
CHECK_STEPS = 8     # decode steps of merge_check after its prefill
AGREE_MIN, REL_MAX = 0.99, 0.5  # merge_check: MERGE_MISMATCH below this argmax agreement or above this share of the
                                # adapter's own effect (a double-counted or a dropped adapter gives about 1)
RAM_MARGIN = 16 * 2 ** 30       # host RAM left free beyond the CPU copies of every worker (or 15% of MemTotal)


def blocks(src):
    """worker()'s code between anchor lines (stripped text, each exactly once in worker()), dedented and compiled:
    setup = model, LoRA, collator, formatter, max_new_tokens, max_score; ttt = adapter reset + TTT on `key`;
    prep = eval views + version 7's batches; score = augmented scores of `solution` for `bk`."""
    w = src[src.index("def worker(rank, queue, end_time, cfg=None):"):].split("\n")

    def cut(first, last, inclusive=True):
        i = [n for n, l in enumerate(w) if l.strip() == first]
        assert len(i) == 1, (first, i)
        j = [n for n, l in enumerate(w) if l.strip() == last and n > i[0]]
        assert j, last
        return textwrap.dedent("\n".join(w[i[0]:j[0] + inclusive]) + "\n")
    out = {"setup": cut("peft_params = dict(", 'max_score = -np.log(cfg["min_prob"])'),
           "ttt": cut("load_result = set_peft_model_state_dict(", "model = FastLanguageModel.for_inference(model)"),
           "prep": cut("puzzle_ds_multi = puzzle_ds.split_multi_replies()", 'if cfg["batch_by_length"]:', False),
           "score": cut("aug_dataset = ArcDataset(", "augmented_scores = augmented_scores1 + augmented_scores2")}
    for k, v in out.items():
        compile(v, f"worker-{k}", "exec")
    return out


def cuda(name, *a, default=0):
    try:
        if torch.cuda.is_available():
            return getattr(torch.cuda, name)(*a)
    except Exception:
        pass
    return default


class Counted:
    """Model proxy for turbo-DFS: counts prefill calls (more than one position) and 1-token calls."""

    def __init__(self, model):
        self.model, self.prefill, self.calls = model, 0, 0

    @property
    def device(self):
        return self.model.device

    def __call__(self, *a, **k):
        ids = k.get("input_ids")
        if ids is not None and ids.dim() == 2 and ids.size(1) == 1:
            self.calls += 1
        else:
            self.prefill += 1
        return self.model(*a, **k)


class Log:
    def __init__(self, out_dir, rank):
        os.makedirs(out_dir, exist_ok=True)
        self.rank = rank
        self.f = open(os.path.join(out_dir, f"rows8_r{rank}.jsonl"), "a", encoding="utf-8")

    def write(self, kind, **rec):
        rec = dict(kind=kind, rank=self.rank, t=round(time.time(), 3), **rec)
        self.f.write(json.dumps(rec, default=str) + "\n")
        self.f.flush()
        try:
            os.fsync(self.f.fileno())
        except OSError:
            pass
        short = {k: v for k, v in rec.items() if k not in ("grids", "top2", "tb", "subkeys", "views")}
        print("[rows8]", json.dumps(short, default=str)[:400], flush=True)

    def error(self, task, arm, where, e):
        self.write("error", task=task, arm=arm, where=where, error=repr(e)[:600], tb=traceback.format_exc()[-4000:])


def grid_hash(g):
    return hashlib.sha1(json.dumps([[int(x) for x in r] for r in g]).encode()).hexdigest()[:16]


# ------------------------------------------------------------------ merged-LoRA arms (step 1b)
CGROUPS = (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.stat", "inactive_file"),
           ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes",
            "/sys/fs/cgroup/memory/memory.stat", "total_inactive_file"))  # cgroup v2, v1


def meminfo():
    """/proc/meminfo MemTotal and MemAvailable in MiB (None when it cannot be read), and the container's cgroup memory
    limit with what is left under it (limit - usage + inactive file pages; None without a finite limit): a container
    can see the host's MemAvailable while its own limit is lower."""
    out = {"mem_total_mb": None, "mem_avail_mb": None, "cg_limit_mb": None, "cg_avail_mb": None}
    try:
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable"):
                out["mem_total_mb" if k == "MemTotal" else "mem_avail_mb"] = int(v.split()[0]) // 1024
    except (OSError, ValueError):
        pass
    for lim, use, stat, key in CGROUPS:
        try:
            limit = open(lim).read().strip()
            if limit == "max" or int(limit) >= 2 ** 60:  # no limit
                break
            usage, inactive = int(open(use).read()), 0
            for line in open(stat):
                k, v = line.split()[:2]
                if k == key:
                    inactive = int(v)
            out["cg_limit_mb"], out["cg_avail_mb"] = int(limit) // 2 ** 20, (int(limit) - usage + inactive) // 2 ** 20
            break
        except (OSError, ValueError):
            continue
    return out


class RestoreError(RuntimeError):
    pass


def lora_sites(model):
    """(parent, attribute, LoRA layer, name) of every PEFT LoRA layer (lora_A / lora_B, or lora_embedding_A / B)
    that is in the module tree now."""
    sites = []
    for pname, parent in model.named_modules():
        for cname, child in parent.named_children():
            if hasattr(child, "base_layer") and (len(getattr(child, "lora_A", None) or {})
                                                 or len(getattr(child, "lora_embedding_A", None) or {})):
                sites.append((parent, cname, child, f"{pname}.{cname}" if pname else cname))
    return sites


class Merger:
    """merge() folds the active adapter of every PEFT LoRA layer (lora_A / lora_B, or lora_embedding_A / B) into its
    base weight in fp32 (one bf16 rounding), then takes the LoRA layer out of the module tree: its parent points at the
    base layer itself. Nothing can add the adapter a second time, since unsloth's fast_linear_forward / apply_lora_*
    kernels and PEFT's forward then see a plain layer (no lora_A, no disable_adapters, no merged flag). The
    embed_tokens / lm_head copies (unsloth makes them modules_to_save) are not LoRA layers and stay as they are.
    restore() puts the LoRA layers back and copies every base weight back from the CPU copy that pin() takes once
    after load (TTT trains the adapter and those copies, never a base weight), then compares each with that copy.
    The LoRA layers are looked up again by name before every merge (refresh), so a module the trainer replaced
    cannot leave a stale weight behind."""

    def __init__(self, model):
        self.model, self.sites = model, lora_sites(model)
        assert self.sites, "no LoRA layers in the model"
        ptrs = [w.data_ptr() for w in self.weights()]
        assert len(set(ptrs)) == len(ptrs), "a base weight shared by two LoRA layers (tied embeddings?)"
        self.names = [s[3] for s in self.sites]
        self.meta = [(tuple(w.shape), w.dtype) for w in self.weights()]
        self.nbytes = sum(w.numel() * w.element_size() for w in self.weights())
        self.copy, self.buf, self.pinned, self.swapped, self.dirty, self.broken = None, None, False, False, False, False
        self.copy_bad = False  # the base differed from the copy before a merge (merge_check): no more merges

    def weights(self):
        return [c.base_layer.weight for _, _, c, _ in self.sites]

    def refresh(self):
        assert not self.swapped
        sites = lora_sites(self.model)
        assert [s[3] for s in sites] == self.names, "the LoRA layers changed since the CPU copy was taken"
        assert all((tuple(c.base_layer.weight.shape), c.base_layer.weight.dtype) == m
                   for (_, _, c, _), m in zip(sites, self.meta)), "a base weight changed shape or dtype"
        self.sites = sites

    def pin(self):
        """One pageable CPU buffer of exactly the bytes of the copies (pin_memory=True per tensor would round every
        block up to a power of two: about 1.4x here), page-locked in place by cudaHostRegister when CUDA allows it
        (else it stays pageable: same bytes, a slower restore); each copy is a view into it."""
        t = time.time()
        ws, offs, n = self.weights(), [], 0
        for w in ws:
            offs.append(n)
            n += -(-w.numel() * w.element_size() // 64) * 64
        self.buf = torch.empty(n, dtype=torch.uint8, device="cpu")
        self.copy = [self.buf[o:o + w.numel() * w.element_size()].view(w.dtype).view(w.shape) for o, w in zip(offs, ws)]
        with torch.no_grad():
            for c, w in zip(self.copy, ws):
                c.copy_(w)
        self.pinned = False
        if torch.cuda.is_available():
            try:
                self.pinned = int(torch.cuda.cudart().cudaHostRegister(self.buf.data_ptr(), n, 0)) == 0
            except Exception:
                self.pinned = False
        return time.time() - t

    def swap(self, out):
        for parent, cname, child, _ in self.sites:
            setattr(parent, cname, child.base_layer if out else child)
        self.swapped = out

    def merge(self):
        self.refresh()
        folds = []
        for _, _, child, name in self.sites:  # every check before the first weight changes
            (a,) = child.active_adapters
            assert not child.merged and not child.disable_adapters, name
            assert not getattr(child, "use_dora", {}).get(a) and not getattr(child, "lora_bias", {}).get(a), name
            assert not getattr(child, "fan_in_fan_out", False), name
            W, s = child.base_layer.weight, float(child.scaling[a])
            f = torch.promote_types(W.dtype, torch.float32)  # fp32 for bf16 weights
            if a in (getattr(child, "lora_A", None) or {}):
                A, B = child.lora_A[a].weight, child.lora_B[a].weight  # (r, in), (out, r): delta = s B A
                assert B.shape[0] == W.shape[0] and A.shape[1] == W.shape[1] and A.shape[0] == B.shape[1], name
                folds.append((W, s, f, lambda i, j, A=A, B=B, f=f: (B[i:j].to(f), A.to(f))))
            else:
                A, B = child.lora_embedding_A[a], child.lora_embedding_B[a]  # (r, num), (dim, r): delta = s (B A)^T
                assert A.shape[1] == W.shape[0] and B.shape[0] == W.shape[1] and A.shape[0] == B.shape[1], name
                folds.append((W, s, f, lambda i, j, A=A, B=B, f=f: (A[:, i:j].t().to(f), B.t().to(f))))
        self.dirty = True
        with torch.no_grad():
            for W, s, f, rows in folds:
                for i in range(0, W.shape[0], 4096):
                    W[i:i + 4096].copy_(torch.addmm(W[i:i + 4096].to(f), *rows(i, i + 4096), alpha=s))
        self.swap(True)

    def drift(self):
        """(max |base weight - copy| over every LoRA base weight, [[name, max |d|]] of those not bit-identical)."""
        dmax, bad = 0.0, []
        with torch.no_grad():
            for (_, _, _, name), w, c in zip(self.sites, self.weights(), self.copy):
                ref = c.to(w.device, non_blocking=True)
                d = (w.float() - ref.float()).abs().max().item() if w.numel() else 0.0
                same = (torch.equal(w.view(torch.int16), ref.view(torch.int16)) if w.element_size() == 2
                        else torch.equal(w, ref))
                if not d <= dmax:  # (a NaN shows too)
                    dmax = d
                if not same:
                    bad.append([name, d])
        return dmax, bad

    def restore(self):
        """placed: the model's LoRA layers, looked up again, are exactly the ones taken out (same names, objects)."""
        t = time.time()
        self.swap(False)
        with torch.no_grad():
            for w, c in zip(self.weights(), self.copy):
                w.copy_(c, non_blocking=self.pinned)
        cuda("synchronize")
        now = lora_sites(self.model)
        placed = [s[3] for s in now] == self.names and all(a[2] is b[2] for a, b in zip(now, self.sites))
        dmax, bad = self.drift()
        return dict(sec=round(time.time() - t, 2), drift=dmax, n_bad=len(bad), bad=bad[:10], n_tensors=len(self.copy),
                    placed=placed)


def setup_merger(rank, n_ranks, model, log, marker):
    """This worker's Merger with its CPU copy, or None (a pin record says why): no LoRA layers, /proc/meminfo
    unreadable, or the RAM available (MemAvailable, or what the cgroup limit leaves when that is lower) below the
    copies of every worker that has not pinned yet plus RAM_MARGIN (or 15% of the RAM). Each worker leaves
    {marker}pin<rank> once it has pinned or given up, so later checks count only the workers still to come."""
    rec, why, mg = {}, None, None
    try:
        mg = Merger(model)
        mem = meminfo()
        done = sum(os.path.exists(f"{marker}pin{r}") for r in range(n_ranks) if r != rank) if marker else 0
        need = mg.nbytes * (n_ranks - done)
        rec = dict(sites=len(mg.sites), names=sorted({s[3].rsplit(".", 1)[-1] for s in mg.sites}),
                   copy_mb=mg.nbytes // 2 ** 20, need_mb=need // 2 ** 20, workers_left=n_ranks - done, **mem)
        if mem["mem_avail_mb"] is None or mem["mem_total_mb"] is None:
            why = "/proc/meminfo unreadable"
        else:
            avail = min(x for x in (mem["mem_avail_mb"], mem["cg_avail_mb"]) if x is not None)
            total = min(x for x in (mem["mem_total_mb"], mem["cg_limit_mb"]) if x is not None)
            spare = max(RAM_MARGIN, 0.15 * total * 2 ** 20)
            rec.update(avail_mb=avail, margin_mb=int(spare / 2 ** 20))
            if avail * 2 ** 20 < need + spare:
                why = (f"host RAM: {avail} MiB available < {need // 2 ** 20} MiB of copies for "
                       f"{n_ranks - done} workers + {spare / 2 ** 20:.0f} MiB margin")
        if why is None:
            rec["sec"] = round(mg.pin(), 2)
            rec.update(pinned=mg.pinned, after_mb=meminfo()["mem_avail_mb"])
    except Exception as e:
        why = repr(e)[:300]
    finally:
        if marker:
            try:
                with open(f"{marker}pin{rank}", "w") as f:
                    f.write("Ok")
            except OSError:
                pass
    if why is not None:
        log.write("pin", ok=False, why="no merged arms: " + why, **rec)
        return None
    log.write("pin", ok=True, **rec)
    return mg


def bf16_ulp(x):
    _, e = torch.frexp(x.float())
    return torch.pow(2.0, (e - 8).float())


def agreement(tv, ti, lg):
    """Argmax agreement of logits lg (..., V) with a reference given by its top-4 logits (tv values, ti ids): strict,
    and tie-aware (each argmax is within 2 bf16 ulps of the max under the other model too)."""
    mv, mi = lg.max(-1)
    mv, uv, ui = mv.float(), tv[..., 0], ti[..., 0]
    hit = ti == mi.unsqueeze(-1)
    u_at_m = torch.where(hit, tv, torch.full_like(tv, float("-inf"))).max(-1).values
    m_at_u = lg.gather(-1, ui.unsqueeze(-1)).squeeze(-1).float()
    tol = 2 * bf16_ulp(torch.maximum(uv.abs(), mv.abs()))
    strict = mi == ui
    return strict, strict | ((u_at_m >= uv - tol) & (m_at_u >= mv - tol))


def probe(model, S, tokens, steps, ref=None):
    """One prefill of `tokens` and `steps` decode steps, called as turbo-DFS calls the model; each step feeds every row
    its best ARC token under the reference (ref["feed"], or this model's own when ref is None). Returns the top-4
    logits of every prefill position (tv, ti), the float32 logits of the first step and of each decode step (rows),
    the fed tokens and, against ref, the prefill's (strict, tie-aware, positions) argmax agreement (pre)."""
    arc = S._arc_token_ids(model.device)
    ids = torch.tensor(tokens, device=model.device, dtype=torch.long)
    n, L = ids.shape
    res = {"rows": [], "feed": []}
    with torch.inference_mode():
        out = model(input_ids=ids, return_dict=True, use_cache=True)
        lg, cache = out.logits, out.past_key_values
        del out
        res["tv"], res["ti"] = lg.topk(min(4, lg.size(-1)), dim=-1)
        res["tv"] = res["tv"].float()
        if ref is not None:
            strict, agree = agreement(ref["tv"], ref["ti"], lg)
            res["pre"] = (int(strict.sum()), int(agree.sum()), strict.numel())
        res["rows"].append(lg[:, -1].float())
        del lg
        for k in range(steps):
            t = ref["feed"][k] if ref is not None else arc[res["rows"][-1].index_select(-1, arc).argmax(-1)]
            o = model(input_ids=t.view(-1, 1), position_ids=torch.full((n, 1), L + k, device=model.device),
                      past_key_values=cache, return_dict=True, use_cache=True)
            cache = o.past_key_values
            res["rows"].append(o.logits[:, -1].float())
            res["feed"].append(t)
            del o
        del cache
    return res


def compare(S, U, Bm, M):
    """merge_check's numbers: |d| of the raw logits at the first step, of the full-vocabulary log-probs (first step,
    decode steps), the same for B (the adapter's effect), the ARC-token NLLs turbo-DFS uses, and the argmax agreement
    of M with U."""
    with torch.inference_mode():
        arc = S._arc_token_ids(U["rows"][0].device)
        dl = (M["rows"][0] - U["rows"][0]).abs()
        lu, lb, lm = ([r.log_softmax(-1) for r in X["rows"]] for X in (U, Bm, M))
        dm = [(a - b).abs() for a, b in zip(lm, lu)]
        db = [(a - b).abs() for a, b in zip(lb, lu)]
        mean = lambda ds: float(torch.stack([d.mean() for d in ds]).mean()) if ds else 0.0  # noqa: E731
        rel = lambda a, b: a / b if b > 0 else (0.0 if a == 0 else float("inf"))  # noqa: E731
        rs = ra = rn = 0
        for u, m in zip(U["rows"], M["rows"]):
            tv, ti = u.topk(min(4, u.size(-1)), dim=-1)
            s, a = agreement(tv, ti, m)
            rs, ra, rn = rs + int(s.sum()), ra + int(a.sum()), rn + s.numel()
        ps, pa, pn = M["pre"]
        st = dict(logit_max_d=float(dl.max()), logit_mean_d=float(dl.mean()),
                  first_max_d=float(dm[0].max()), first_mean_d=float(dm[0].mean()), rows_max_d=float(max(d.max() for d in dm)),
                  rows_mean_d=mean(dm), arc_max_d=float(max(d.index_select(-1, arc).max() for d in dm)),
                  eff_first=float(db[0].mean()), eff_decode=mean(db[1:]), agree=(pa + ra) / (pn + rn),
                  agree_strict=(ps + rs) / (pn + rn), agree_rows=ra / rn, n_pos=pn + rn, bu_agree=Bm["pre"][1] / Bm["pre"][2])
        st["rel_first"] = rel(st["first_mean_d"], st["eff_first"])
        st["rel_decode"] = rel(mean(dm[1:]), st["eff_decode"])
    return st


def merge_check(MG, ns, S, tokens, log, task, mpos):
    """Merges, after checking one 4-row batch (the prefill and CHECK_STEPS decode steps, the two model paths of
    turbo-DFS) under U = the model as version 7 decodes it, B = the LoRA layers swapped out with nothing merged
    (U - B = the adapter's effect) and M = merged and swapped (the merged arms' model). ok: tie-aware argmax agreement
    of M with U >= AGREE_MIN over every prefill position and decode row, and mean |M - U| <= REL_MAX x mean |B - U| of
    the log-probs, at the first step and over the decode steps. Leaves the model merged. A base that is not bit for bit
    the CPU copy before the merge is COPY_MISMATCH: nothing is merged (a restore would write the copy over it) and the
    rank merges no more."""
    model, t0 = ns["model"], time.time()
    MG.refresh()
    U = probe(model, S, tokens, CHECK_STEPS)
    MG.swap(True)
    try:
        Bm = probe(model, S, tokens, CHECK_STEPS, U)
    finally:
        MG.swap(False)
    pre, pre_bad = MG.drift()  # the base before merging == the copy taken after load
    if pre_bad:  # a restore from this copy would write the wrong weights: no merge, no merged arm on this rank
        MG.copy_bad = True
        log.write("merge_check", task=task, mpos=mpos, ok=False, verdict="COPY_MISMATCH", rows=len(tokens),
                  ctx=len(tokens[0]), sec=round(time.time() - t0, 2), sites=len(MG.sites), pre_drift=pre,
                  pre_bad=len(pre_bad), bad=pre_bad[:10])
        return False
    t1 = time.time()
    MG.merge()
    merge_sec = time.time() - t1
    M = probe(model, S, tokens, CHECK_STEPS, U)
    st = compare(S, U, Bm, M)
    ok = st["agree"] >= AGREE_MIN and st["rel_first"] <= REL_MAX and st["rel_decode"] <= REL_MAX
    log.write("merge_check", task=task, mpos=mpos, ok=ok, verdict="OK" if ok else "MERGE_MISMATCH", rows=len(tokens),
              ctx=len(tokens[0]), steps=CHECK_STEPS, merge_sec=round(merge_sec, 3), sec=round(time.time() - t0, 2),
              sites=len(MG.sites), pre_drift=pre, pre_bad=len(pre_bad), **st)
    return ok


def restore_checked(MG, log, task, mpos):
    """MG.restore() until the base weights are bit-identical to the copy and the LoRA layers are back (2 attempts);
    otherwise the rank is broken: no G-R arm may run on those weights (RestoreError)."""
    if not (MG.dirty or MG.swapped):
        return
    for attempt in range(2):
        try:
            r = MG.restore()
        except Exception as e:
            log.error(task, None, "restore", e)
            continue
        log.write("restore", task=task, mpos=mpos, attempt=attempt, **r)
        if r["drift"] == 0 and r["n_bad"] == 0 and r["placed"]:
            MG.dirty = False
            return
    MG.broken = True
    raise RestoreError(f"base weights not restored after the merged arms of {task}")


class Budget:
    """Seconds the merged arms of a task may take without cutting the required work: this task's unmerged arms still
    to run and its scoring, then every later task of the rank (TTT, both arms, scoring), times M_SAFETY. Estimates:
    n3's Kaggle seconds (plan.json est; DFS and scoring scaled to the task's outputs), DFS times this rank's measured
    4x4 / n3 ratio once a 4x4 arm has completed."""

    def __init__(self, end):
        self.end, self.cal = end, M_CAL0

    @staticmethod
    def parts(est):
        k = est["nout"] / max(1, est["n"])
        return est["train"], est["dfs"] * k, est["sc"] * k

    def dfs(self, est):
        return self.parts(est)[1] * self.cal

    def measured(self, est, sec):
        if self.parts(est)[1] > 0:
            self.cal = min(2.0, max(0.7, sec / self.parts(est)[1]))

    def left(self, est, arms, later):
        _, d, sc = self.parts(est)
        need = sum(1.0 if a == "4x4" else R28 for a in arms) * d * self.cal + 1.3 * sc + 60
        for _, e in later:
            tr, d2, sc2 = self.parts(e)
            need += tr + (1 + R28) * d2 * self.cal + 1.2 * sc2 + 30
        return self.end - time.time() - M_SAFETY * need


def decode_arm(arm, order, task, v7, merged, halves, ns, S, task_clock, dfs_end, log, rank, label=None, extra=None):
    """One arm of one task -> ({subkey: beams}, complete). task_clock = the arm's task start (TTT included), so a
    merged batch gets the window production would give it. A merged-LoRA arm runs the batches of `arm` under its own
    name (label) with `extra` fields in its records."""
    name, extra = label or arm, extra or {}
    tokenizer, formatter, eval_ds = ns["tokenizer"], ns["formatter"], ns["eval_ds"]
    plan = []
    if arm == "4x4":
        plan = [(b, None, [i]) for i, b in enumerate(v7)]
    else:
        for b in merged:
            n1 = halves.get(tuple(b))
            plan.append((b, n1, [v7.index(b)] if n1 is None else [v7.index(b[:n1]), v7.index(b[n1:])]))
    views, oom, t_arm, calls, peak, complete = {}, [False], time.time(), 0, 0, True
    for idx, (subkeys, n1, pair) in enumerate(plan):
        tokens = [tokenizer.encode(eval_ds.get(sk, formatter)["input"]) for sk in subkeys]
        cm = Counted(ns["model"])
        spend = time.time() - task_clock
        was_oom = oom[0]
        cuda("synchronize")
        cuda("reset_peak_memory_stats")
        t0 = time.time()
        with torch.inference_mode():  # worker()'s decode loop runs under inference_mode
            if n1 is None:
                window = 540.0
                res = S.inference_turbo_dfs(cm, tokens, ns["max_new_tokens"], ns["max_score"], dfs_end)
            else:
                window = min(S.ROWS8_WINDOW * len(tokens), S.ROWS8_TASK_CAP - spend)
                res = S.rows8_dfs(cm, tokens, n1, ns["max_new_tokens"], ns["max_score"], dfs_end, task_clock, oom, rank)
        cuda("synchronize")
        sec = time.time() - t0
        cut = time.time() >= dfs_end
        complete = complete and not cut
        pk, rs = cuda("max_memory_allocated") // 2 ** 20, cuda("max_memory_reserved") // 2 ** 20
        peak, calls = max(peak, pk), calls + cm.calls
        for row, beams in res:
            views[subkeys[row]] = beams
        spine = max([len(beams[0][1]) - 1 for _, beams in res if beams] or [0])
        log.write("batch", task=task, arm=name, order=order, idx=idx, rows=len(subkeys), ctx=len(tokens[0]),
                  calls=cm.calls, prefill=cm.prefill, sec=round(sec, 3), window=round(window, 1), spend=round(spend, 1),
                  peak_mb=pk, reserved_mb=rs, beams=sum(len(b) for _, b in res), spine=spine, merged=n1 is not None,
                  pair=pair, oom=oom[0] and not was_oom, cut=cut, subkeys=subkeys, **extra)
        if cut:
            break
    log.write("arm", task=task, arm=name, order=order, sec=round(time.time() - t_arm, 3), calls=calls,
              batches=len(plan), complete=complete, oom=oom[0], peak_mb=peak, **extra)
    return views, complete


def run_task(rank, task, order, sub, ns, S, B, arc_test_set, deadline, log, warm, MG=None, budget=None, est=None,
             later=()):
    """order: "AB" (4x4 first) or "BA", with an M before or after = the merged-LoRA arms first or last (needs MG, the
    budget and the time estimates est of this task and of the later [(order, est)] on this rank)."""
    from arc_decoder import getter_kgmon, hashable
    tt = time.time()
    ns["key"] = task
    ns["arc_test_set"] = arc_test_set
    cuda("reset_peak_memory_stats")
    t = time.time()
    exec(B["ttt"], ns)  # adapter reset + TTT, as worker()
    ttt_sec = time.time() - t
    gc.collect()
    cuda("empty_cache")
    log.write("ttt", task=task, sec=round(ttt_sec, 2), train_peak_mb=cuda("max_memory_allocated") // 2 ** 20)
    exec(B["prep"], ns)  # eval views + version 7's 4-row batches, as worker()
    v7 = [list(b) for b in ns["batches"]]
    merged, halves = S.rows8_batches(v7, ns["eval_ds"], ns["formatter"], ns["tokenizer"])
    dfs_end = deadline - DFS_STOP
    if warm:  # first decode on this GPU: kernels for 4 and 8 rows are built here, outside the measurement
        t = time.time()
        for b in [v7[0]] + [b for b in merged if tuple(b) in halves][:1]:
            toks = [ns["tokenizer"].encode(ns["eval_ds"].get(sk, ns["formatter"])["input"]) for sk in b]
            with torch.inference_mode():
                S.inference_turbo_dfs(ns["model"], toks, ns["max_new_tokens"], ns["max_score"], dfs_end, 2.0)
        cuda("synchronize")
        log.write("warmup", task=task, sec=round(time.time() - t, 2))
    arms = ["4x4", "2x8"] if order.replace("M", "") == "AB" else ["2x8", "4x4"]
    mpos = "first" if order.startswith("M") else "last" if order.endswith("M") else None
    views, complete, secs = {}, {}, {}

    def merged_block(left):
        """The merged arms never stop the G-R arms: any failure is logged as theirs, except base weights that did not
        come back (RestoreError, the rank stops)."""
        try:
            merged_arms(left)
        except RestoreError:
            raise
        except Exception as e:
            log.error(task, "merged", "merged", e)

    def merged_arms(left):
        """4x4m, then 2x8m, inside one merge; `left` = the required arms still to run after it. 2x8m keeps the budget
        of the later tasks' 4x4m free, so it is the first to go when time is short."""
        if MG is None or MG.broken or MG.copy_bad:
            return
        if est is None or any(e is None for _, e in later):
            log.write("skip", task=task, arm="4x4m", mpos=mpos, why="no time estimate (plan.json est)")
            return
        ok = False
        try:
            for i, (name, kind) in enumerate(zip(MERGED_ARMS, ("4x4", "2x8"))):
                want = secs.get(kind) or budget.dfs(est) * (1.0 if kind == "4x4" else R28)
                av = budget.left(est, left, later) - (sum(M_GO * budget.dfs(e) for o, e in later if "M" in o)
                                                      if kind == "2x8" else 0.0)
                if av < M_GO * want:
                    log.write("skip", task=task, arm=name, mpos=mpos, why=f"budget {av:.0f} s < {M_GO} x {want:.0f} s")
                    break
                if i == 0:
                    tokens = [ns["tokenizer"].encode(ns["eval_ds"].get(sk, ns["formatter"])["input"]) for sk in v7[0]]
                    try:
                        ok = merge_check(MG, ns, S, tokens, log, task, mpos)
                    except Exception as e:
                        log.error(task, "merged", "merge", e)
                    if not ok:  # MERGE_MISMATCH (or no check): no merged arm for this task
                        break
                t = time.time()
                try:
                    views[name], complete[name] = decode_arm(kind, i, task, v7, merged, halves, ns, S,
                                                             time.time() - ttt_sec, min(dfs_end, time.time() + av), log,
                                                             rank, label=name, extra={"mpos": mpos})
                    secs[name] = time.time() - t
                except Exception as e:
                    log.error(task, name, "decode", e)
                    log.write("arm", task=task, arm=name, order=i, mpos=mpos, complete=False, error=repr(e)[:300])
                    gc.collect()
                    cuda("empty_cache")
                    break
                if not complete[name]:
                    break
        finally:
            restore_checked(MG, log, task, mpos)  # raises RestoreError if the base weights did not come back

    if mpos == "first":
        merged_block(arms)
    for pos, arm in enumerate(arms):
        t = time.time()
        try:
            views[arm], complete[arm] = decode_arm(arm, pos, task, v7, merged, halves, ns, S,
                                                   time.time() - ttt_sec, dfs_end, log, rank)
            secs[arm] = time.time() - t
            if arm == "4x4" and complete[arm] and budget is not None and est is not None:
                budget.measured(est, secs[arm])
        except Exception as e:
            log.error(task, arm, "decode", e)
            log.write("arm", task=task, arm=arm, order=pos, complete=False, error=repr(e)[:300])
            gc.collect()
            cuda("empty_cache")
        if time.time() > dfs_end:
            break
    if mpos == "last" and time.time() < dfs_end:
        merged_block([])
    # scoring once per grid (worker()'s code), shared by all arms, both G-R arms first; then kgmon per output and arm
    try:
        samples, rep = {}, {}
        for arm in sorted(a for a in views if a not in MERGED_ARMS) + [a for a in MERGED_ARMS if a in views]:
            for subkey in sorted(views[arm]):
                bk = subkey.split(".")[0]
                for beam_score, toks in views[arm][subkey]:
                    array = ns["formatter"].convert_tokens_to_array(toks)
                    if array is None:
                        continue
                    solution = ns["puzzle_ds_multi"].invert_mod(array, subkey, inv_perm=True)
                    gid = (bk, hashable(solution))
                    rep.setdefault(gid, solution)
                    samples.setdefault(arm, {}).setdefault(bk, []).append((gid, beam_score))
        known = {}
        for gid, solution in rep.items():
            if time.time() > deadline - SCORE_STOP:
                break
            ns["bk"], ns["solution"] = gid[0], solution
            with torch.inference_mode():
                exec(B["score"], ns)
            known[gid] = ns["augmented_scores"]
        for arm in arms + [a for a in MERGED_ARMS if a in views]:
            if arm not in views:
                continue
            extra = {"mpos": mpos} if arm in MERGED_ARMS else {}
            for bk in ns["puzzle_ds_multi"].keys:
                pool = {}
                for gid, beam_score in samples.get(arm, {}).get(bk, []):
                    pool.setdefault(gid, []).append({"beam_score": beam_score, "score_aug": known.get(gid),
                                                     "solution": rep[gid]})
                scored = all(gid in known for gid in pool)
                ranked = [(getter_kgmon(g) if scored else float(len(g)), gid, len(g)) for gid, g in pool.items()]
                ranked.sort(key=lambda x: x[0], reverse=True)
                grids = [{"h": grid_hash(gid[1]), "kg": round(float(kg), 5), "v": v,
                          "aug": (round(float(sum(known[gid]) / len(known[gid])), 5) if gid in known else None)}
                         for kg, gid, v in ranked[:8]]
                per_view = {sk[len(bk):]: [len(b), round(float(b[0][0]), 5) if b else None]
                            for sk, b in sorted(views[arm].items()) if sk.split(".")[0] == bk}
                log.write("output", task=task, out=bk, arm=arm, scored=scored, n_grids=len(pool), grids=grids,
                          top2=[[list(r) for r in gid[1]] for _, gid, _ in ranked[:2]], complete=complete.get(arm, False),
                          views=per_view, **extra)
    except Exception as e:
        log.error(task, None, "score", e)
    log.write("task", task=task, sec=round(time.time() - tt, 1), outputs=list(ns["puzzle_ds_multi"].keys),
              substitute_for=sub, complete=all(complete.get(a, False) for a in arms))


def run_rank(rank, tasks, deadline, log, challenges, model_dir, S, n_ranks=1, merged=True, marker=None):
    """tasks: [(task, order, substitute_for[, est])]; the merged-LoRA arms need merged, an M in some order and est."""
    t0 = time.time()
    try:
        import unsloth
        uv = getattr(unsloth, "__version__", "?")
    except Exception:
        uv = "?"
    log.write("start", versions={"torch": torch.__version__, "unsloth": uv, "python": sys.version.split()[0]},
              gpu=cuda("get_device_name", default="cpu"),
              total_mb=(torch.cuda.get_device_properties(0).total_memory // 2 ** 20 if torch.cuda.is_available() else 0),
              tasks=tasks, **meminfo())
    try:
        B = blocks(open(S.__file__, encoding="utf-8").read())
        setup = B["setup"]
        if model_dir and model_dir != MODEL_DIR:
            assert setup.count(MODEL_DIR) == 1
            setup = setup.replace(MODEL_DIR, model_dir)
        ns = dict(vars(S))
        ns.update(cfg=dict(S.PASS_A_CFG), rank=rank)
        exec(setup, ns)  # model + LoRA + formatter, as worker()
        arc_test_set = S.ArcDataset.from_file(challenges)
    except Exception as e:
        log.error(None, None, "setup", e)
        log.write("done", sec=round(time.time() - t0, 1))
        return
    MG = None
    if merged and any("M" in row[1] for row in tasks):
        MG = setup_merger(rank, n_ranks, ns["model"], log, marker)
    budget = Budget(deadline - DFS_STOP)
    warm = True
    for i, row in enumerate(tasks):
        task, order, sub = row[:3]
        if MG is not None and MG.broken:
            log.write("skip", task=task, why="base weights not restored after a merged arm: this rank stops")
            continue
        if time.time() > deadline - TASK_STOP:
            log.write("skip", task=task, why=f"{(deadline - time.time()) / 60:.1f} min to the deadline")
            continue
        try:
            run_task(rank, task, order, sub, ns, S, B, arc_test_set, deadline, log, warm, MG, budget,
                     row[3] if len(row) > 3 else None, [(r[1], r[3] if len(r) > 3 else None) for r in tasks[i + 1:]])
        except Exception as e:
            log.error(task, None, "task", e)
        warm = False
        gc.collect()
        cuda("empty_cache")
    log.write("done", sec=round(time.time() - t0, 1))


def gpu_worker(rank, plan, deadline, out_dir, challenges, model_dir, marker, merged=1):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
    torch.set_default_device("cpu")
    log = Log(out_dir, rank)
    if rank > 0:  # the Unsloth import is serialized as in starter.local_worker (bounded wait, as local_worker_b)
        waited = 0
        while not os.path.exists(f"{marker}{rank - 1}") and waited < 900:
            time.sleep(5)
            waited += 5
    try:
        import arc_solver as S
    except Exception as e:
        log.error(None, None, "import", e)
        S = None
    finally:
        with open(f"{marker}{rank}", "w") as f:
            f.write("Ok")
    if S is not None:
        run_rank(rank, plan[rank], deadline, log, challenges, model_dir, S, len(plan), bool(merged), marker)


def resolve_plan(plan, challenges):
    """plan.json -> per rank [(task, order, substitute_for, est)]; a task missing from the challenges file is replaced
    by the unused substitute (eval2, decode ctx <= 3600) with the closest full-cost DFS seconds. est = n3's seconds
    (train, dfs, sc, n outputs) plus nout, the task's outputs in the challenges file (None without n3 seconds)."""
    data = json.load(open(challenges))
    used = {t for rank in plan["ranks"] for t, _ in rank}
    out = []
    for rank in plan["ranks"]:
        row = []
        for t, order in rank:
            sub = None
            if t not in data:
                cands = [s for s in plan["substitutes"] if s["t"] in data and s["t"] not in used]
                want = plan["dfs"].get(t, 0.0)
                cands.sort(key=lambda s: abs(s["dfs"] - want))
                if not cands:
                    print(f"[rows8] {t} missing and no substitute left", flush=True)
                    continue
                sub, t = t, cands[0]["t"]
                used.add(t)
                print(f"[rows8] {sub} is not in {challenges}: substitute {t} (dfs {cands[0]['dfs']:.0f} s, "
                      f"ctx {cands[0]['ctx']:.0f})", flush=True)
            est = plan.get("est", {}).get(t)
            row.append((t, order, sub, dict(est, nout=len(data[t].get("test", []))) if est else None))
        out.append(row)
    return out


def fold_plan(plan, gpus=0, only=()):
    """Single-GPU / smoke override (defaults: the plan unchanged). only: keep these tasks (by id or the id they
    substitute for). gpus N with 0 < N < len(plan): rank r's tasks go to GPU r % N, appended in plan order, so the
    later tasks of a GPU follow the earlier ones as on Kaggle (Budget sees every later task of its GPU)."""
    if only:
        plan = [[row for row in r if row[0] in only or row[2] in only] for r in plan]
        plan = [r for r in plan if r]
    if gpus and 0 < gpus < len(plan):
        out = [[] for _ in range(gpus)]
        for r, rows in enumerate(plan):
            out[r % gpus].extend(rows)
        plan = out
    return plan


def main():
    import multiprocessing
    import torch.multiprocessing as mp
    from multiprocessing.connection import wait as mp_wait
    ap = argparse.ArgumentParser()
    ap.add_argument("--deadline", type=float, required=True)
    ap.add_argument("--out", default="/kaggle/working/rows8")
    ap.add_argument("--challenges", required=True)
    ap.add_argument("--plan", default="plan.json")
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--marker", default="/tmp/rows8_worker")
    ap.add_argument("--merged", type=int, default=1, help="0: no merged-LoRA arms (the plan's M is ignored)")
    ap.add_argument("--gpus", type=int, default=int(os.environ.get("ROWS8_GPUS", "0") or 0),
                    help="0 (default, Kaggle 4x L4): one GPU per plan rank. N < ranks: the ranks' task lists are "
                         "concatenated in plan order onto N GPUs (rank r -> GPU r %% N), each GPU runs its tasks "
                         "sequentially, so N = 1 keeps the plan's ABBA order on GPU 0 (env ROWS8_GPUS)")
    ap.add_argument("--only", default=os.environ.get("ROWS8_ONLY", ""),
                    help="comma-separated task ids: run only these (smoke runs; default all; env ROWS8_ONLY)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    plan = resolve_plan(json.load(open(a.plan)), a.challenges)
    plan = fold_plan(plan, a.gpus, [t for t in a.only.split(",") if t])
    print(f"[rows8] plan {plan}; deadline in {(a.deadline - time.time()) / 60:.1f} min; merged arms {a.merged}; "
          f"host {meminfo()}", flush=True)
    for r in range(len(plan)):
        for m in (f"{a.marker}{r}", f"{a.marker}pin{r}"):
            try:
                os.remove(m)
            except OSError:
                pass
    before = set(multiprocessing.active_children())
    ctx = None
    try:
        ctx = mp.spawn(gpu_worker, args=(plan, a.deadline, a.out, a.challenges, a.model_dir, a.marker, a.merged),
                       nprocs=len(plan), join=False)
        kill_at = a.deadline + 60
        while time.time() < kill_at:
            alive = [p.sentinel for p in ctx.processes if p.is_alive()]
            if not alive:
                break
            mp_wait(alive, timeout=max(1.0, min(60.0, kill_at - time.time())))
    finally:
        procs = ctx.processes if ctx is not None else [p for p in multiprocessing.active_children() if p not in before]
        for p in procs:
            if p.is_alive():
                print(f"[rows8] terminating worker pid {p.pid} (deadline)", flush=True)
                p.terminate()
        for p in procs:
            p.join(timeout=15)
            if p.is_alive():
                p.kill()
    print("[rows8] BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
