"""CPU cost per engine step of vLLM 0.27.1 ThinkingBudgetStateHolder.update_state for budgeted requests
that have NOT yet produced the end sequence (the scan in _update_think_state re-reads the whole output
every step: `_find_last_sequence_index(output[scan_offset:], end_ids)`, scan_offset only moves on exit).
Replicates the two O(N) operations per request per step: the list slice copy and the backward search."""
import random, time, statistics

def find_last(target, needle):          # verbatim logic of _find_last_sequence_index
    if not needle:
        return -1
    for i in range(len(target) - len(needle), -1, -1):
        if target[i:i + len(needle)] == needle:
            return i
    return -1

def step_cost(lengths, needle, reps=3):
    outs = [[random.randrange(1000, 200000) for _ in range(n)] for n in lengths]
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        for o in outs:
            sl = o[0:]                      # output_tok_ids[scan_offset:]
            find_last(sl, needle)           # end_thinking scan (not found while thinking)
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)

random.seed(0)
end1 = [248069]                              # '</think>' single token
end21 = list(range(500, 521))                # FORCE_COMMIT-length phrase (21 tokens)
for C in (24,):
    for mean_len in (15000, 30000, 45000):
        lengths = [max(1, int(random.uniform(0, 2 * mean_len))) for _ in range(C)]
        for name, nd in (("1-tok end", end1), ("21-tok end", end21)):
            c = step_cost(lengths, nd)
            print(f"C={C} mean output {mean_len:6d} tok, {name}: {c*1000:7.1f} ms per engine step (CPU, this laptop)")
