import time, random
def _find_last_sequence_index(target_list, token_ids):
    if not token_ids:
        return -1
    for i in range(len(target_list) - len(token_ids), -1, -1):
        if target_list[i : i + len(token_ids)] == token_ids:
            return i
    return -1
random.seed(0)
for n in (15000, 30000, 60000):
    out = [random.randrange(150000) for _ in range(n)]
    t = time.perf_counter(); reps = 5
    for _ in range(reps):
        sl = out[0:]
        _find_last_sequence_index(sl, [151668])
    dt = (time.perf_counter() - t) / reps
    print(f'n={n}: {dt*1e3:.1f} ms per request-step; x24 requests = {dt*24*1e3:.0f} ms per engine step')
