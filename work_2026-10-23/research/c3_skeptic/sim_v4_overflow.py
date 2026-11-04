"""C3 skeptic: per-output effective caps for v3/v4/true-60K on the G2c sample, and what v4 keeps if every
forced commit whose stage-1 cap was set by the max-model-len term is rejected by vLLM 0.27.1 (prompt > max_model_len - max_tokens).
G2c prompt_tokens include the chat template (+52 vs qwen_phase.route's count, verified on 17 shared keys)."""
import json, collections
B = "/c/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/qwen38/g2c_results/"
import sys
B = sys.argv[1] if len(sys.argv) > 1 else B
T = [json.loads(l) for l in open(B + "g2c_traces.jsonl")]
R = collections.defaultdict(dict)
for l in open(B + "g2c_replay.jsonl"):
    r = json.loads(l); R[r["key"]][r["cap"]] = r["correct"]
TEMPLATE, FC_MIN = 52, 19
def res(t, cap, rule):
    """correct at cap: natural if trace finished within cap, else forced-commit replay at the nearest replay cap"""
    if t["mode"] == "natural" and t["stage1_tokens"] <= cap:
        return t["correct"], "natural"
    caps = sorted(R[t["key"]])
    if cap >= 61440:
        return t["correct"], "forced"
    if rule == "floor":
        c = max([c for c in caps if c <= cap] or [min(caps)])
    else:
        c = min([c for c in caps if c >= cap] or [61440])
        if c == 61440:
            return t["correct"], "forced"
    return R[t["key"]].get(c, False), "forced"
out = {}
for name, think_cap, mml in [("v3_45K", 45056, 65536), ("v4_61440_mml65536", 61440, 65536), ("true60K_mml81920", 61440, 81920)]:
    for rule in ("floor", "ceil"):
        s = s_bug = n_forced_bind = 0; caps = []
        for t in T:
            n_route = t["prompt_tokens"] - TEMPLATE
            ml_term = mml - n_route - 6144 - 64
            cap = min(think_cap, ml_term)
            caps.append(cap)
            ok, how = res(t, cap, rule)
            s += ok
            # stage-2 prompt = (n_route+52) + cap + FC(>=19) vs limit mml-6144  -> overflow iff ml term binds and forced
            overflow = how == "forced" and cap == ml_term and (n_route + TEMPLATE + cap + FC_MIN) > mml - 6144
            n_forced_bind += overflow
            s_bug += ok and not overflow
        out[(name, rule)] = (s, s_bug, n_forced_bind, sum(caps) / len(caps))
        print(f"{name:20s} rule={rule:5s} solves {s}/48  with-overflow-bug {s_bug}/48  forced-overflow outputs {n_forced_bind}  mean cap {sum(caps)/len(caps):.0f}")
