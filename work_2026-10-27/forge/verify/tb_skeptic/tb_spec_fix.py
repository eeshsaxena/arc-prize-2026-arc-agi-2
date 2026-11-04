"""tb_skeptic: (1) harness check: with the 1-token end, '</think>' lands exactly at the budget under MTP k=2 (the
upstream-tested path) -> the mock spec-decode loop reproduces upstream's tested behaviour.
(2) a candidate fix for the multi-token phrase under spec decode: ALSO force the draft positions that upstream leaves
unforced because the draft already equals the next phrase token (upstream advances end_count over them but leaves
them to stochastic acceptance). Implemented as a subclass of the outside-in patched holder; same mock as tb_spec_sim."""
import sys, types, random, torch
sys.argv = [sys.argv[0]]
import tb_spec_sim as S

PA = S.PA


class Fixed(PA.ThinkingBudgetStateHolder):
    def _update_think_state(self, state):
        pre_in_end, c0 = state.get("in_end", False), state.get("end_count", 0)
        super()._update_think_state(state)
        state["_extra"] = []
        if not pre_in_end:
            return
        if state.get("in_end") is False and state.get("in_think"):
            return          # upstream reverted to think (forced token not seen)
        spec = state.get("spec_token_ids", [])
        fi = state.get("force_index") or []
        n = fi[0] if (fi and state.get("in_end")) else len(spec)
        n = min(n, len(spec))
        L = len(self.think_end_token_ids)
        state["_extra"] = [(j, self.think_end_token_ids[c0 + 1 + j]) for j in range(n) if c0 + 1 + j < L]

    def apply_to_logits(self, logits, predict_bonus_token, spec_token_ids):
        logits = super().apply_to_logits(logits, predict_bonus_token, spec_token_ids)
        if predict_bonus_token or not self._state:
            return logits
        for seq_idx, state in self._state.items():
            for j, tok in state.get("_extra", []):
                row = self.cu_num_tokens.get(seq_idx, None)
                if row is not None and row + j < logits.shape[0]:
                    logits[row + j, tok] = 1e9
        return logits


FX = types.SimpleNamespace(ThinkingBudgetStateHolder=Fixed)


def end_at_budget(mod, B, N, seeds, m, p):
    ok = 0
    for s in range(seeds):
        cfg = None
        res = S.run(mod, [S.THINK_END], B, N, m, p, s)
    return res


if __name__ == "__main__":
    B, N, SEEDS = 400, 24, 4
    # (1) 1-token end: count traces whose first </think> is exactly output index B-1
    import importlib
    def first_end_positions(mod, end_ids, m, p, seed):
        # re-run S.run but capture outputs: replicate by monkeypatching the result check
        cap = {}
        orig = S.run
        return None
    # simple re-implementation of the outcome for 1-token end using S.run internals: patch PHRASE temporarily
    saved = S.PHRASE
    S.PHRASE = [S.THINK_END]
    for tag, mod in (("upstream", S.UP), ("patched", S.PA)):
        tot = {}
        for s in range(SEEDS):
            for k, v in S.run(mod, [S.THINK_END], B, N, 0.5, 0.8, s).items():
                tot[k] = tot.get(k, 0) + v
        print(f"(1) 1-token end under MTP k=2, {tag:8s}: </think> exactly at budget {tot['EXACT']}/{N * SEEDS}  {tot}")
    S.PHRASE = saved
    print("(2) 20-token phrase, upstream-logic patched holder vs FIXED (force every phrase position):")
    for m in (0.3, 0.6, 0.9):
        for p in (0.6, 0.9):
            line = []
            for tag, mod in (("patched", S.PA), ("FIXED", FX)):
                tot = {}
                for s in range(SEEDS):
                    for k, v in S.run(mod, S.PHRASE, B, N, m, p, 100 + s).items():
                        tot[k] = tot.get(k, 0) + v
                line.append(f"{tag} exact {tot['EXACT']:3d} corrupt {tot['CORRUPT']:3d} no_end {tot['NO_END']:3d}")
            print(f"   m {m:.1f} p {p:.2f}: " + " | ".join(line))
