"""Build a patched copy of vLLM 0.27.1 vllm/v1/sample/thinking_budget_state.py (source fetched read-only from
GitHub tag v0.27.1 into vllm_src/; sha256 f7327426...f99c, the UPSTREAM_SHA that bench_tb.install_tb_patch checks).
All changes are inside ThinkingBudgetStateHolder; the module API (maybe_create_thinking_budget_state_holder,
has_tracked_requests, sync_batch, update_state, apply_to_logits) is unchanged, so it is a drop-in file.

1. INCREMENTAL SCAN (v1). Upstream re-slices and back-scans the WHOLE output (output_tok_ids[scan_offset:]) for the
   start/end marker on every engine step while the marker is absent, i.e. O(len(output)) Python work per request
   per step (~35-100 ms per step at 24 x 15-45K-token traces, tb_cpu_cost_output.txt). The patch remembers how far
   it has scanned (state['_scan_hi_s'/'_scan_hi_e']) and only searches the new tail plus a safety margin of
   64 tokens (late-filled async/spec placeholders at the tail are re-read). Result is identical as long as tokens
   older than the margin never change (they are committed outputs).

2. END DETECTION ON THE CLOSING TOKEN (v1). With a multi-token reasoning_end_str (our FORCE_COMMIT phrase), upstream
   only recognises the end of thinking when the WHOLE phrase appears, so a natural '</think>' is missed and answer
   tokens keep counting against the budget (the phrase could then be forced into the middle of an answer). The patch
   detects the end on the LAST token of reasoning_end_str (we configure the phrase to end with '</think>'), in the
   output and in the prompt, so a natural '</think>' ends thinking exactly as with the single-token default. For a
   single-token end string this is a no-op.

3. FORCE EVERY PHRASE POSITION (v2, G-TB0; the skeptic's tb_spec_fix.Fixed, folded in and made position based).
   Upstream, in end mode under spec decode, forces only the first draft position that does NOT already equal the next
   phrase token (or the bonus slot); matching drafts are left to the rejection sampler, which with MTP (no draft
   probs) keeps them only with the target's own probability, so a 20-token phrase came out exact in 0-65 of 96 forced
   commits (forge/verify/tb_skeptic/tb_spec_sim_output.txt). The patch fixes the phrase to output positions
   _phrase_pos .. _phrase_pos + len(end) - 1, where _phrase_pos is the output index at which the budget is reached,
   and forces every one of them that falls in a step's window (draft positions 0..k-1 and the bonus / next-token
   position k), matching drafts included: a forced row has target probability 1, so it is always accepted. The
   phrase index is recomputed from the output length every step, so nothing depends on the holder's copy of the
   drafts or on how many were accepted. Also:
   - preempt / re-add: a request re-added past its budget position (preemption mid-phrase) RESUMES the phrase from
     the tokens already emitted instead of restarting it from token 0 (upstream duplicated the emitted part);
   - a natural '</think>' as a free draft in the last window before the budget ends thinking: nothing is forced after
     it in that step, and the next step exits (upstream forced the phrase into the answer after it);
   - a step in which no request has drafts (plain sampler call in spec mode) lays out one row per request (upstream
     put every request's forced token on row 0, i.e. into another request).

4. ROW MOVES (v2). sync_batch kept a stale state on a row in two cases, so an untracked request (a two-stage commit,
   a probe, a guard fallback) could be forced with another request's end string: a SWAP where only one of the two
   rows is tracked (hybrid GDN models reorder with swap_states whenever a prefill sits among decodes, gdn_attn.py
   reorder_batch_threshold = 1), and a condense move of an untracked request into a freed row (the freed row is
   popped from `removed` by condense, so its finished request's state was never dropped). The patch pops both rows'
   states, as vLLM's own process_dict_updates (logits_processor/builtin.py) does. A batch of tracked requests only
   (every TB request) was never affected.

  python make_tb_patch.py   -> thinking_budget_state_patched.py + thinking_budget_state.patch (unified diff)
"""
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE / "vllm_src" / "vllm_v1_sample_thinking_budget_state.py"
DST = HERE / "thinking_budget_state_patched.py"

src = SRC.read_text(encoding="utf-8")


def sub(old, new, count=1):
    global src
    assert src.count(old) == count, ("upstream text changed", old[:80])
    src = src.replace(old, new)


# ---- 1. incremental scan + 2. end detection on the closing token (v1, unchanged)
sub('''        if state["start_thinking"] == -1:
            scan_offset = state.get("scan_offset", 0)
            output_slice = state.get("output_tok_ids", [])[scan_offset:]
            start_thinking = self._find_last_sequence_index(
                output_slice, self.think_start_token_ids
            )
            if start_thinking >= 0:
                start_thinking += scan_offset
            state["start_thinking"] = start_thinking
        if state["end_thinking"] == -1:
            scan_offset = state.get("scan_offset", 0)
            output_slice = state.get("output_tok_ids", [])[scan_offset:]
            end_thinking = self._find_last_sequence_index(
                output_slice, self.think_end_token_ids
            )
            if end_thinking >= 0:
                end_thinking += scan_offset
            state["end_thinking"] = end_thinking
''', '''        if state["start_thinking"] == -1:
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
''')

sub('''    @staticmethod
    def _find_last_sequence_index(target_list: list[int], token_ids: list[int]) -> int:''', '''    @staticmethod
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
    def _find_last_sequence_index(target_list: list[int], token_ids: list[int]) -> int:''')

# end-detection target = last token of the end string (the closing '</think>' in our configuration)
sub('''        self.device = device
        self._state: dict[int, dict[str, Any]] = {}''', '''        self._end_detect_ids = self.think_end_token_ids[-1:]
        self.device = device
        self._state: dict[int, dict[str, Any]] = {}''')

# the prompt's last end marker is found the same way (a prompt with an earlier '</think>' closes that block)
sub('''            last_end = self._find_last_sequence_index(
                prompt_tok_ids, self.think_end_token_ids
            )''', '''            last_end = self._find_last_sequence_index(
                prompt_tok_ids, self._end_detect_ids
            )''')

# scan watermarks must restart whenever scan_offset moves (think exit / forced end done)
sub('''            state["scan_offset"] = len(state.get("output_tok_ids", []))
            state["check_count_down"] = state["thinking_token_budget"]
            return''', '''            state["scan_offset"] = len(state.get("output_tok_ids", []))
            state["_scan_hi_s"] = state["_scan_hi_e"] = state["scan_offset"]
            state["check_count_down"] = state["thinking_token_budget"]
            return''')

sub('''if TYPE_CHECKING:
    from vllm.config.reasoning import ReasoningConfig
''', '''if TYPE_CHECKING:
    from vllm.config.reasoning import ReasoningConfig

# TB patch (ARC Prize 2026, forge/outside-in/make_tb_patch.py): incremental marker scan, end detection on the last
# token of reasoning_end_str, every end-string position forced by output position (MTP-safe, resumes after
# preemption), one row per request on draft-free steps, SWAP moves that never duplicate a state.
_TB_SCAN_MARGIN = 64  # tail re-read every step (spec/async placeholders); older committed tokens never change
''')

# house style of this repo: no em dash, even in an upstream comment the patch carries over
sub("fall through to handle the exit \u2014", "fall through to handle the exit,")

# ---- 4. moves: pop both states, as vLLM's own process_dict_updates (logits_processor/builtin.py) does
sub('''        for i1, i2, direction in batch_update.moved:
            if direction == MoveDirectionality.SWAP:
                state1 = self._state.get(i1)
                state2 = self._state.get(i2)
                if state1 is not None:
                    self._state[i2] = state1
                if state2 is not None:
                    self._state[i1] = state2
            else:
                state = self._state.pop(i1, None)
                if state is not None:
                    self._state[i2] = state
''', '''        for i1, i2, direction in batch_update.moved:
            # TB patch: pop both rows' states first. Upstream kept a copy of a tracked state on the other row of a
            # SWAP, and on a UNIDIRECTIONAL move (condense fills a freed row, which is then NOT in `removed`) left
            # the finished request's state on the destination when the moved request is untracked.
            state1 = self._state.pop(i1, None)
            state2 = self._state.pop(i2, None)
            if state1 is not None:
                self._state[i2] = state1
            if state2 is not None and direction == MoveDirectionality.SWAP:
                self._state[i1] = state2
''')

# ---- 3. forcing by output position
# stale forced positions never survive a step (a state update_state skips forces nothing)
sub('''        for seq_idx, state in list(self._state.items()):
            if last_row_for_req is not None:''', '''        for seq_idx, state in list(self._state.items()):
            state["_force"] = []
            if last_row_for_req is not None:''')

sub('''            "continue_thinking": continue_thinking,
            "scan_offset": 0,
        }''', '''            "continue_thinking": continue_thinking,
            "scan_offset": 0,
            # TB patch: output index of the end string's first token (-1 = not in end mode); budget exhausted
            # inside the prompt -> the first output token
            "_phrase_pos": 0 if in_end else -1,
            "_force": [],
        }''')

# end mode is handled entirely by _tb_force_phrase (dispatched before upstream's think-mode logic)
sub('''            state["check_count_down"] = state["thinking_token_budget"]
            return

        if state["start_thinking"] == -1:
            return
''', '''            state["check_count_down"] = state["thinking_token_budget"]
            return

        if state.get("in_end", False):  # TB patch: end mode by position
            self._tb_force_phrase(state)
            return

        if state["start_thinking"] == -1:
            return
''')

# upstream's end-mode revert check is replaced by the position test in _tb_force_phrase (a forced token that was not
# reached simply stays ahead of the output)
sub('''        # Update state based on recent sequences
        # This is the case where we are in end mode, but the rejection sampler
        # rejected a token before the end token,
        # so we need to go back to think mode and wait for the next end token
        # eg with 999: [2,4,5,999] -> [3,-1,-1,-1]
        if state["in_end"] and state["end_count"] == 0:
            new_tokens = output[prev_length:]
            stopping_thinking = (
                self.think_end_token_ids[state["end_count"]] in new_tokens
            )
            if not stopping_thinking:
                state["in_think"] = True
                state["in_end"] = False
                state["end_count"] = 0
                state["bonus_token_forced"] = False

''', '')

sub('''                remaining_budget = state["thinking_token_budget"] - state["think_count"]
                spec_len = len(state["spec_token_ids"])
                if 0 < remaining_budget < spec_len:
                    state["force_index"] = [remaining_budget]

                elif remaining_budget <= 0:
                    state["force_index"] = [0]

                else:
                    # remaining_budget >= spec_len: all spec tokens are within
                    # budget; force the bonus token position
                    state["force_index"] = [len(state["spec_token_ids"])]
''', '''                remaining_budget = state["thinking_token_budget"] - state["think_count"]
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
''')

sub('''
        else:
            state["force_index"] = []
            if len(state["spec_token_ids"]) > 0:
                for i, token_id in enumerate(state["spec_token_ids"]):
                    if state["end_count"] + 1 < len(self.think_end_token_ids):
                        if token_id == self.think_end_token_ids[state["end_count"] + 1]:
                            state["end_count"] += 1
                        else:
                            state["end_count"] += 1
                            state["force_index"] = [i]
                            break
                    else:
                        state["end_count"] += 1
                if len(state["force_index"]) == 0:
                    state["end_count"] += 1
                    state["force_index"] = [len(state["spec_token_ids"])]
            else:
                state["end_count"] += 1
                state["force_index"] = [0]
            if state["end_count"] >= len(self.think_end_token_ids):
                state.update(
                    {
                        "in_end": False,
                        "end_count": 0,
                        "check_count_down": state["thinking_token_budget"],
                        "start_thinking": -1,
                        "end_thinking": -1,
                        "think_count": 0,
                        "continue_thinking": False,
                        "scan_offset": len(state.get("output_tok_ids", [])),
                    }
                )
''', '')

# the forcing method: rows from each state's "_force" list
i0 = src.index("    def _apply_forcing_to_logits(")
i1 = src.index("        if active_indices_cpu:\n", i0)
src = src[:i0] + '''    def _tb_force_phrase(self, state: dict[str, Any]) -> None:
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

''' + src[i1:]

DST.write_text(src, encoding="utf-8", newline="\n")
import difflib
diff = difflib.unified_diff(SRC.read_text(encoding="utf-8").splitlines(True), src.splitlines(True),
                            "a/vllm/v1/sample/thinking_budget_state.py", "b/vllm/v1/sample/thinking_budget_state.py")
# review copy: the one non-ASCII upstream character (the em dash of a removed comment line) is written as \u2014
patch = "".join(diff).encode("ascii", "backslashreplace").decode("ascii")
(HERE / "thinking_budget_state.patch").write_text(patch, encoding="utf-8", newline="\n")
print("wrote", DST, "and thinking_budget_state.patch")
