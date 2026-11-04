# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-batch thinking token budget state; applied after penalties at sample time."""

from typing import TYPE_CHECKING, Any

import torch

from vllm.platforms import current_platform
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.sample.logits_processor.interface import (
    BatchUpdate,
    MoveDirectionality,
)

if TYPE_CHECKING:
    from vllm.config.reasoning import ReasoningConfig

# TB patch (ARC Prize 2026, forge/outside-in/make_tb_patch.py): incremental marker scan, end detection on the last
# token of reasoning_end_str, every end-string position forced by output position (MTP-safe, resumes after
# preemption), one row per request on draft-free steps, SWAP moves that never duplicate a state.
_TB_SCAN_MARGIN = 64  # tail re-read every step (spec/async placeholders); older committed tokens never change


def maybe_create_thinking_budget_state_holder(
    reasoning_config: "ReasoningConfig | None",
    max_num_seqs: int,
    num_spec_tokens: int,
    device: torch.device,
    is_pin_memory: bool,
) -> "ThinkingBudgetStateHolder | None":
    if reasoning_config is None:
        return None
    return ThinkingBudgetStateHolder(
        reasoning_config, max_num_seqs, num_spec_tokens, device, is_pin_memory
    )


class ThinkingBudgetStateHolder:
    """Tracks thinking sections and forces end tokens when budget is exceeded."""

    think_start_token_ids: list[int]
    think_end_token_ids: list[int]

    def __init__(
        self,
        reasoning_config: "ReasoningConfig | None",
        max_num_seqs: int,
        num_spec_tokens: int,
        device: torch.device,
        is_pin_memory: bool,
    ):
        _ = is_pin_memory  # API parity with logits processors
        max_num_reqs = max_num_seqs
        self.in_spec_mode = num_spec_tokens > 0
        self.num_spec_tokens = num_spec_tokens

        # No separate enable flag: a non-``None`` ``reasoning_config`` is the switch.
        self.is_enabled = reasoning_config is not None

        if reasoning_config is None:
            self.think_start_token_ids = []
            self.think_end_token_ids = []
        else:
            rs = reasoning_config.reasoning_start_token_ids
            re = reasoning_config.reasoning_end_token_ids
            self.think_start_token_ids = rs if rs else []
            self.think_end_token_ids = re if re else []

        self._end_detect_ids = self.think_end_token_ids[-1:]
        self.device = device
        self._state: dict[int, dict[str, Any]] = {}
        self.cu_num_tokens: dict[int, int] = {}

        if self.num_spec_tokens > 0:
            self._mask_capacity = max_num_reqs * (self.num_spec_tokens + 1)
        else:
            self._mask_capacity = max_num_reqs

    def has_tracked_requests(self) -> bool:
        """True when ``sync_batch`` has state for a ``thinking_token_budget`` row.

        Used to decide whether sampling needs output-token rows and spec combining;
        distinct from merely having a holder instance (reasoning may be on with no
        budgeted requests in this batch).
        """
        return bool(self._state)

    def sync_batch(self, batch_update: BatchUpdate | None) -> None:
        """Add/remove/move per-request state only (no _update_think_state)."""
        if not self.is_enabled or not batch_update:
            return
        for index in batch_update.removed:
            self._state.pop(index, None)

        for index, params, prompt_tok_ids, output_tok_ids in batch_update.added:
            thinking_token_budget = params.thinking_token_budget
            if thinking_token_budget is not None:
                self._state[index] = self._init_state_entry(
                    prompt_tok_ids, thinking_token_budget
                )
                self._state[index]["output_tok_ids"] = output_tok_ids
                self._state[index]["spec_token_ids"] = []
            else:
                self._state.pop(index, None)

        for i1, i2, direction in batch_update.moved:
            # TB patch: pop both rows' states first. Upstream kept a copy of a tracked state on the other row of a
            # SWAP, and on a UNIDIRECTIONAL move (condense fills a freed row, which is then NOT in `removed`) left
            # the finished request's state on the destination when the moved request is untracked.
            state1 = self._state.pop(i1, None)
            state2 = self._state.pop(i2, None)
            if state1 is not None:
                self._state[i2] = state1
            if state2 is not None and direction == MoveDirectionality.SWAP:
                self._state[i1] = state2

    def update_state(
        self,
        output_token_ids: list[list[int]],
        spec_token_ids: list[list[int]] | None,
        repeat_indices: torch.Tensor | None = None,
    ) -> None:
        """Refresh output/spec from sampling rows and recompute think state."""
        if not self.is_enabled or not self._state:
            return

        spec_lists = spec_token_ids or []
        last_row_for_req: dict[int, int] | None = None
        if repeat_indices is not None:
            last_row_for_req = {}
            rpt = repeat_indices.cpu().tolist()
            for batch_row, req_i in enumerate(rpt):
                last_row_for_req[req_i] = batch_row

        for seq_idx, state in list(self._state.items()):
            state["_force"] = []
            if last_row_for_req is not None:
                output_row: int | None = last_row_for_req.get(seq_idx)
                if output_row is None or output_row >= len(output_token_ids):
                    continue
                state["output_tok_ids"] = output_token_ids[output_row]
            elif seq_idx >= len(output_token_ids):
                continue
            else:
                state["output_tok_ids"] = output_token_ids[seq_idx]
            if seq_idx < len(spec_lists):
                state["spec_token_ids"] = list(spec_lists[seq_idx])
            else:
                state["spec_token_ids"] = []
            state["in_spec_mode"] = self.in_spec_mode
            state["force_index"] = []
            self._update_think_state(state)

    def apply_to_logits(
        self,
        logits: torch.Tensor,
        predict_bonus_token: bool,
        spec_token_ids: list[list[int]] | None,
    ) -> torch.Tensor:
        """Mask and bump logits for forced end-of-thinking tokens."""
        if not self.is_enabled or not self._state:
            return logits
        spec_lists = spec_token_ids or []
        return self._apply_forcing_to_logits(logits, predict_bonus_token, spec_lists)

    @staticmethod
    def _find_last_in_window(target_list: list[int], token_ids: list[int], lo: int) -> int:
        """Last index >= lo where token_ids occurs in target_list (absolute index), else -1. No copy."""
        n = len(token_ids)
        if not n:
            return -1
        lo = max(0, lo)
        first = token_ids[0]
        for i in range(len(target_list) - n, lo - 1, -1):
            if target_list[i] == first and (n == 1 or target_list[i:i + n] == token_ids):
                return i
        return -1

    @staticmethod
    def _find_last_sequence_index(target_list: list[int], token_ids: list[int]) -> int:
        if not token_ids:
            return -1
        for i in range(len(target_list) - len(token_ids), -1, -1):
            if target_list[i : i + len(token_ids)] == token_ids:
                return i
        return -1

    def _init_state_entry(
        self, prompt_tok_ids: list[int] | None, thinking_token_budget: int
    ) -> dict[str, Any]:
        if prompt_tok_ids is None:
            last_start = -1
            last_end = -1
            in_think = False
            think_count = 0
            start_thinking = -1
            countdown = thinking_token_budget
            continue_thinking = False
            in_end = False
        else:
            start_thinking = -1
            countdown = thinking_token_budget
            continue_thinking = False
            in_end = False
            last_start = self._find_last_sequence_index(
                prompt_tok_ids, self.think_start_token_ids
            )
            last_end = self._find_last_sequence_index(
                prompt_tok_ids, self._end_detect_ids
            )
            in_think = last_start > last_end
            # load metrics such as think count, start thinking
            # if request is in thinking mode, already
            if in_think:
                think_count = len(prompt_tok_ids) - (
                    last_start + len(self.think_start_token_ids)
                )
                start_thinking = len(prompt_tok_ids) - think_count - 1
                countdown -= think_count
                continue_thinking = True
                # check if the token is exhausted within prompt
                token_exhausted = thinking_token_budget - think_count
                in_end = token_exhausted <= 0
            else:
                think_count = 0

        return {
            "in_think": in_think,
            "in_end": in_end,
            "check_count_down": countdown,
            "think_count": think_count,
            "end_count": 0,
            "prompt_tok_ids": prompt_tok_ids,
            "output_tok_ids": [],
            "thinking_token_budget": thinking_token_budget,
            "prev_output_length": 0,
            "spec_token_ids": [],
            "force_index": [],
            "start_thinking": start_thinking,
            "end_thinking": -1,
            "in_spec_mode": False,
            "bonus_token_forced": False,
            "continue_thinking": continue_thinking,
            "scan_offset": 0,
            # TB patch: output index of the end string's first token (-1 = not in end mode); budget exhausted
            # inside the prompt -> the first output token
            "_phrase_pos": 0 if in_end else -1,
            "_force": [],
        }

    def _update_think_state(self, state: dict[str, Any]) -> None:
        if state.get("thinking_token_budget", -1) == -1:
            return
        if len(self.think_end_token_ids) == 0:
            state["thinking_token_budget"] = -1
            state["in_end"] = False
            state["force_index"] = []
            return

        if state["start_thinking"] == -1:
            scan_offset = state.get("scan_offset", 0)
            start_thinking = self._find_last_in_window(
                state.get("output_tok_ids", []), self.think_start_token_ids,
                max(scan_offset, state.get("_scan_hi_s", 0) - _TB_SCAN_MARGIN),
            )
            state["_scan_hi_s"] = len(state.get("output_tok_ids", []))
            state["start_thinking"] = start_thinking
        if state["end_thinking"] == -1:
            scan_offset = state.get("scan_offset", 0)
            end_thinking = self._find_last_in_window(
                state.get("output_tok_ids", []), self._end_detect_ids,
                max(scan_offset, state.get("_scan_hi_e", 0) - _TB_SCAN_MARGIN),
            )
            state["_scan_hi_e"] = len(state.get("output_tok_ids", []))
            state["end_thinking"] = end_thinking

        if (
            not state.get("in_end", False)
            and state["start_thinking"] >= 0
            and state["end_thinking"] >= 0
            and state["end_thinking"] > state["start_thinking"]
            and not state.get("continue_thinking", False)
        ):
            state["in_think"] = False
            state["think_count"] = 0
            state["continue_thinking"] = False
            state["start_thinking"] = -1
            state["end_thinking"] = -1
            state["scan_offset"] = len(state.get("output_tok_ids", []))
            state["_scan_hi_s"] = state["_scan_hi_e"] = state["scan_offset"]
            state["check_count_down"] = state["thinking_token_budget"]
            return

        if state.get("in_end", False):  # TB patch: end mode by position
            self._tb_force_phrase(state)
            return

        if state["start_thinking"] == -1:
            return

        if state["continue_thinking"]:
            sampled_tokens_from_previous_step = len(
                state.get("output_tok_ids", [])
            ) - state.get("prev_output_length", 0)
        else:
            if state["prev_output_length"] == 0:
                sampled_tokens_from_previous_step = len(
                    state.get("output_tok_ids", [])
                ) - len(self.think_start_token_ids)
            else:
                sampled_tokens_from_previous_step = (
                    len(state.get("output_tok_ids", [])) - state["prev_output_length"]
                )
        current_step_countdown = (
            state["check_count_down"] - sampled_tokens_from_previous_step
        )
        predicted_countdown = current_step_countdown - len(state["spec_token_ids"]) - 1
        # We only proceed further if we have counted down the thinking budget
        # to 0 or less and when we are in the "in think" mode.
        # Exception: when continue_thinking=True and a natural </think> is
        # detected (end_thinking != -1), fall through to handle the exit,
        # even if the budget hasn't expired yet. For continue_thinking=False,
        # the early natural-end detection block above already handles it.
        natural_end_with_continue = (
            state.get("continue_thinking", False) and state["end_thinking"] != -1
        )
        if (
            not state.get("in_end", False)
            and predicted_countdown >= 0
            and state["start_thinking"] > -1
            and not natural_end_with_continue
        ):
            state["check_count_down"] = current_step_countdown
            state["prev_output_length"] = len(state.get("output_tok_ids", []))
            return
        output = state.get("output_tok_ids", [])
        if not output:
            # When in_end was set at init (budget=0, prompt already in think),
            # we must force the first generated token to be the end token;
            # otherwise apply() sees in_end=True but force_index=[] and
            # allows an extra thinking token.
            if state.get("in_end", False):
                state["force_index"] = [0]
            return

        # Track previous output length for incremental processing
        prev_length = state.get("prev_output_length", 0)
        current_length = len(output)

        if current_length <= prev_length:
            if state.get("in_end", False):
                remaining_budget = state["thinking_token_budget"] - state["think_count"]
                spec_len = len(state["spec_token_ids"])
                if spec_len > 0:
                    if 0 < remaining_budget < spec_len:
                        state["force_index"] = [remaining_budget]
                    elif remaining_budget <= 0:
                        state["force_index"] = [0]
                    else:
                        state["force_index"] = [spec_len]
                else:
                    state["force_index"] = [0]
            return

        state["prev_output_length"] = current_length

        start_len = len(self.think_start_token_ids)
        absolute_start_pos = state["start_thinking"]

        if state["continue_thinking"] and state["end_thinking"] > -1:
            absolute_end_pos = state["end_thinking"] + len(
                state.get("prompt_tok_ids") or []
            )
        else:
            absolute_end_pos = state["end_thinking"]
        if not state["in_end"]:
            if absolute_start_pos >= 0 and absolute_end_pos >= 0:
                # Case: ...<end>...<start>... - entering think mode
                if absolute_start_pos > absolute_end_pos:
                    new_think_count = current_length - (absolute_start_pos + start_len)
                    state["in_think"] = True
                    state["think_count"] = new_think_count
                else:
                    # Case: ...<start>...<end>... - exiting think mode
                    state["in_think"] = False
                    state["think_count"] = 0
                    state["continue_thinking"] = False
                    state["start_thinking"] = -1
                    state["end_thinking"] = -1
                    state["scan_offset"] = len(state.get("output_tok_ids", []))

            elif absolute_start_pos >= 0 and not state["continue_thinking"]:
                # Found think start - entering think mode
                new_think_count = current_length - (absolute_start_pos + start_len)
                state["in_think"] = True
                state["think_count"] = new_think_count

            elif absolute_end_pos >= 0:
                # Found think end - exiting think mode
                state["in_think"] = False
                state["think_count"] = 0
                state["continue_thinking"] = False
                state["start_thinking"] = -1
                state["end_thinking"] = -1
                state["scan_offset"] = len(state.get("output_tok_ids", []))

            elif state["in_think"]:
                # Continue thinking mode, increment count by new tokens
                prompt_tok_ids = state.get("prompt_tok_ids") or []
                think_tokens_in_prompt = len(prompt_tok_ids) - (
                    absolute_start_pos + start_len
                )
                state["think_count"] = (
                    len(state["output_tok_ids"]) + think_tokens_in_prompt
                )
            if state["in_think"]:
                remaining_budget = max(
                    0, state["thinking_token_budget"] - state["think_count"]
                )
                state["check_count_down"] = remaining_budget
            else:
                state["check_count_down"] = state["thinking_token_budget"]

            total_thinking_tokens = (
                state["think_count"] + len(state["spec_token_ids"]) + 1
            )
            # Check if need to transition to end mode
            # If we have more thinking tokens than the budget,
            # we need to transition to end mode
            if (
                state["in_think"]
                and total_thinking_tokens > state["thinking_token_budget"]
            ):
                # Calculate force_index: position within spec_token_ids where
                # forcing starts. If we're already over budget without spec
                # tokens, force from position 0. Force from the position
                # where budget is exceeded.
                state["in_think"] = False
                state["in_end"] = True
                state["end_count"] = 0
                state["check_count_down"] = state["thinking_token_budget"]
                remaining_budget = state["thinking_token_budget"] - state["think_count"]
                # TB patch: the end string starts at the output index where the budget is reached. A request
                # re-added past that index (preempted mid-phrase) resumes the part already emitted; any other
                # overshoot starts the end string at the next token, as upstream.
                pos = len(output) + remaining_budget
                if remaining_budget < 0:
                    emitted = -remaining_budget
                    if not (
                        pos >= 0
                        and emitted < len(self.think_end_token_ids)
                        and output[pos:] == self.think_end_token_ids[:emitted]
                    ):
                        pos = len(output)
                state["_phrase_pos"] = pos
                self._tb_force_phrase(state)

    def _tb_force_phrase(self, state: dict[str, Any]) -> None:
        """TB patch: end mode by output position. The end string occupies output indices
        _phrase_pos .. _phrase_pos + len(end) - 1; every one of them inside this step's window (draft positions
        0..k-1, then the bonus / next-token position k) is forced, drafts that already match included, so the
        rejection sampler can never replace an end-string token. Sets state["_force"] = [(window position, token)]."""
        output = state.get("output_tok_ids", [])
        end_ids = self.think_end_token_ids
        n_end, n_out = len(end_ids), len(output)
        if state["end_thinking"] >= 0:
            # thinking closed: by the forced end string's last token, or by a natural end in a free draft of the
            # last window before the budget; nothing more is forced
            self._tb_exit(state)
            return
        pos = state.get("_phrase_pos", -1)
        if pos < 0:
            pos = state["_phrase_pos"] = n_out
        done = n_out - pos
        if done > 0 and output[pos:pos + min(done, n_end)] != end_ids[:min(done, n_end)]:
            # an end-string token was replaced (cannot happen while every position is forced): restart it
            pos = state["_phrase_pos"] = n_out
            done = 0
        if done >= n_end:
            self._tb_exit(state)
            return
        spec = state.get("spec_token_ids", [])
        force = []
        for i in range(len(spec) + 1):
            j = n_out + i - pos
            if j >= n_end:
                break
            if j >= 0:
                force.append((i, end_ids[j]))
            elif i < len(spec) and spec[i] == self._end_detect_ids[0]:
                break  # a free draft ends thinking naturally: if it is accepted, nothing may follow it
        state["_force"] = force

    def _tb_exit(self, state: dict[str, Any]) -> None:
        """TB patch: leave end mode (upstream's end-of-forcing reset plus the patch's own keys)."""
        n_out = len(state.get("output_tok_ids", []))
        state.update(
            {
                "in_end": False,
                "in_think": False,
                "end_count": 0,
                "check_count_down": state["thinking_token_budget"],
                "start_thinking": -1,
                "end_thinking": -1,
                "think_count": 0,
                "continue_thinking": False,
                "scan_offset": n_out,
                "prev_output_length": n_out,
                "force_index": [],
                "_scan_hi_s": n_out,
                "_scan_hi_e": n_out,
                "_phrase_pos": -1,
                "_force": [],
            }
        )

    def _apply_forcing_to_logits(
        self,
        logits: torch.Tensor,
        predict_bonus_token: bool,
        spec_token_ids_for_layout: list[list[int]],
    ) -> torch.Tensor:
        # TB patch: rows from each state's "_force" list. Window position i < len(spec) is draft i (target call:
        # len(spec) rows per request); i == len(spec) is the bonus / next-token position (bonus call, and any call
        # without drafts: non-spec mode, or a spec-mode step in which no request has drafts, where upstream's layout
        # put every request on row 0).
        target_call = (
            self.in_spec_mode
            and not predict_bonus_token
            and any(spec_token_ids_for_layout)
        )
        cumulative_total = 0
        self.cu_num_tokens.clear()

        n_layout = len(spec_token_ids_for_layout)
        if self._state:
            n_layout = max(n_layout, max(self._state.keys()) + 1)

        for index in range(n_layout):
            self.cu_num_tokens[index] = cumulative_total
            spec_tokens = (
                spec_token_ids_for_layout[index]
                if index < len(spec_token_ids_for_layout)
                else []
            )
            cumulative_total += len(spec_tokens) if target_call else 1

        # Build the active index / forced-token lists entirely on CPU so we
        # avoid per-iteration scalar sync writes to GPU tensors.
        active_indices_cpu: list[int] = []
        force_tokens_cpu: list[int] = []

        for seq_idx in sorted(self._state.keys()):
            if seq_idx not in self.cu_num_tokens:
                continue
            force = self._state[seq_idx].get("_force")
            if not force:
                continue
            n_spec = (
                len(spec_token_ids_for_layout[seq_idx])
                if seq_idx < len(spec_token_ids_for_layout)
                else 0
            )
            base = self.cu_num_tokens[seq_idx]
            for i, token in force:
                if target_call:
                    if i >= n_spec:
                        continue
                    mask_idx = base + i
                elif i == n_spec:
                    mask_idx = base
                else:
                    continue
                if mask_idx < self._mask_capacity and mask_idx < logits.shape[0]:
                    active_indices_cpu.append(mask_idx)
                    force_tokens_cpu.append(token)

        if active_indices_cpu:
            device = logits.device
            if current_platform.is_rocm() and logits.is_contiguous():
                # Flattened index_fill avoids ROCm faults seen with 2-D
                # advanced-indexing writes on the thinking-budget path.
                vocab_size = logits.shape[1]
                flat_indices_cpu = [
                    row * vocab_size + token
                    for row, token in zip(active_indices_cpu, force_tokens_cpu)
                ]
                flat_indices = async_tensor_h2d(
                    flat_indices_cpu, dtype=torch.long, device=device
                )
                logits.view(-1).index_fill_(0, flat_indices, 1e9)
            elif current_platform.is_rocm():
                fill = logits.new_tensor(1e9)
                for row, token in zip(active_indices_cpu, force_tokens_cpu):
                    logits[row, token] = fill
            else:
                active_indices = async_tensor_h2d(
                    active_indices_cpu, dtype=torch.long, device=device
                )
                force_tokens = async_tensor_h2d(
                    force_tokens_cpu, dtype=torch.long, device=device
                )
                # Avoid CPU->GPU sync.
                fill = logits.new_full((len(active_indices_cpu),), 1e9)
                logits.index_put_((active_indices, force_tokens), fill)

        return logits
