import random, time
def find_last(target, tok):
    if not tok: return -1
    for i in range(len(target)-len(tok), -1, -1):
        if target[i:i+len(tok)] == tok: return i
    return -1
random.seed(0)
for L in (10000, 25000, 45000):
    lst=[random.randint(0,150000) for _ in range(L)]
    t=time.perf_counter(); n=20
    for _ in range(n): find_last(lst,[151668])
    dt=(time.perf_counter()-t)/n
    print(f"L={L}: {dt*1e3:.2f} ms per scan; x24 reqs = {dt*24*1e3:.0f} ms per step")
