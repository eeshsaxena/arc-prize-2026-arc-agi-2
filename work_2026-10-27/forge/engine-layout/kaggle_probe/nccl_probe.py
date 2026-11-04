"""EL-NCCL probe for Kaggle 4x L4 (no model, ~3-5 min). Answers: do the L4s have P2P, which NCCL transport does TP4 use,
and what does one all-reduce cost at our message sizes (decode MTP2 verify: 72 tok x 5120 x bf16 = 737 KB; no-spec /
drafter: 24 tok = 245 KB; prefill chunk 2048 tok = 21 MB; 680-tok mixed chunk = 7 MB), under NCCL env variants.

Run:  python nccl_probe.py            (parent: prints topology, then re-launches itself per env variant)
Conversion printed per variant: decode comm ms per step = 128 x t(737KB) + 4 x t(245KB) + logits gathers (72 + 2 x 24 rows); prefill AR s per 2048 chunk = 128 x t(21MB).
"""
import json, os, subprocess, sys, time

SIZES = {"245KB": 24 * 5120, "737KB": 72 * 5120, "7MB": 680 * 5120, "21MB": 2048 * 5120}   # bf16 elements
VARIANTS = {
    "default": {},
    "p2p_sys": {"NCCL_P2P_LEVEL": "SYS"},
    "shm_memcpy": {"NCCL_SHM_USE_CUDA_MEMCPY": "1"},
    "ch8": {"NCCL_MIN_NCHANNELS": "8", "NCCL_MAX_NCHANNELS": "8"},
    "proto_simple": {"NCCL_PROTO": "Simple"},
    "proto_ll": {"NCCL_PROTO": "LL"},
    "p2p_off": {"NCCL_P2P_DISABLE": "1"},
}


def worker(rank, world, port, out):
    import torch, torch.distributed as dist
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", world_size=world, rank=rank)
    res = {}
    for name, n in SIZES.items():
        x = torch.ones(n, dtype=torch.bfloat16, device="cuda")
        for _ in range(20):
            dist.all_reduce(x)
        torch.cuda.synchronize(); dist.barrier()
        it = 200 if n < 1_000_000 else 50
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(it):
            dist.all_reduce(x)
        e1.record(); torch.cuda.synchronize()
        res[name] = e0.elapsed_time(e1) / it * 1000.0      # microseconds
    # logits gather (LM head is vocab-parallel): target 72 x 248,320 bf16 = 35.8 MB/step, drafter 2 x 24 rows
    for name, rows in (("gather72", 72), ("gather24", 24)):
        part = torch.ones(rows * 248320 // world, dtype=torch.bfloat16, device="cuda")
        full = torch.empty(rows * 248320 // world * world, dtype=torch.bfloat16, device="cuda")
        for _ in range(10):
            dist.all_gather_into_tensor(full, part)
        torch.cuda.synchronize(); dist.barrier()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(30):
            dist.all_gather_into_tensor(full, part)
        e1.record(); torch.cuda.synchronize()
        res[name] = e0.elapsed_time(e1) / 30 * 1000.0
    if rank == 0:
        json.dump(res, open(out, "w"))
    dist.destroy_process_group()


def child(world, port, out):
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(world, port, out), nprocs=world, join=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]); sys.exit(0)
    import torch
    for cmd in (["nvidia-smi", "topo", "-m"], ["nvidia-smi", "topo", "-p2p", "r"], ["nvidia-smi", "topo", "-p2p", "w"]):
        try:
            print("$", " ".join(cmd)); print(subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout)
        except Exception as e:
            print("  failed:", e)
    n = torch.cuda.device_count()
    print("can_device_access_peer:", [[int(torch.cuda.can_device_access_peer(i, j)) if i != j else 1 for j in range(n)] for i in range(n)])
    rows = []
    port = 29600
    for world in (4, 2):
        for vname, extra in VARIANTS.items():
            port += 1
            out = f"/tmp/nccl_{world}_{vname}.json"
            env = dict(os.environ, NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT,GRAPH", **extra)
            t0 = time.time()
            p = subprocess.run([sys.executable, __file__, "--child", str(world), str(port), out], env=env,
                               capture_output=True, text=True, timeout=600)
            via = sorted({l.split(" via ")[1].strip() for l in (p.stdout + p.stderr).splitlines() if " via " in l})
            try:
                r = json.load(open(out))
            except Exception:
                print(f"world {world} {vname}: FAILED rc {p.returncode}: {(p.stderr or '')[-400:]}"); continue
            dec_ms = (128 * r["737KB"] + 4 * r["245KB"] + r["gather72"] + 2 * r["gather24"]) / 1000
            pf_s = 128 * r["21MB"] / 1e6
            rows.append((world, vname, r, dec_ms, pf_s, via))
            print(f"world {world} {vname:13s} " + " ".join(f"{k} {v:8.1f}us" for k, v in r.items())
                  + f" | decode AR/step {dec_ms:5.1f} ms | prefill AR/2048-chunk {pf_s:5.2f} s | via {via} | {time.time() - t0:.0f}s")
    print("NCCL_PROBE_DONE")
