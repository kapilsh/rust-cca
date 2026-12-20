"""Record golden allocator traces from PyTorch's native CUDA caching allocator.

Each scenario is a seeded random sequence of allocations, frees, cross-stream
uses and cache flushes. It runs in a fresh process with its own
PYTORCH_CUDA_ALLOC_CONF. After every operation the script records the
allocator statistics and a memory snapshot. At the end it records the trace
history. The Rust test `tests/golden.rs` replays the same operations on the
simulated backend, which hands out the device addresses recorded here, and
requires identical statistics, snapshots and traces.

Usage (needs a CUDA build of PyTorch and a GPU):
    python tools/golden/gen_golden.py --out crates/cca-core/tests/golden
"""

import argparse
import gzip
import json
import math
import os
import random
import subprocess
import sys

STAT_ARRAYS = [
    "allocation",
    "segment",
    "active",
    "inactive_split",
    "allocated_bytes",
    "reserved_bytes",
    "active_bytes",
    "inactive_split_bytes",
    "requested_bytes",
]
POOLS = ["all", "small_pool", "large_pool"]
FIELDS = ["current", "peak", "allocated", "freed"]
SCALARS = [
    "num_alloc_retries",
    "num_ooms",
    "num_sync_all_streams",
    "num_device_alloc",
    "num_device_free",
    "num_oom_rejections",
]
SINGLE_STATS = ["oversize_allocations", "oversize_segments"]

MB = 1 << 20

# name -> (alloc conf, memory fraction in bytes or None, streams, ops, size mix,
#          use MemPools)
SCENARIOS = {
    "small_only": ("", None, 1, 400, "small", False),
    "mixed_default": ("", None, 1, 400, "mixed", False),
    "mixed_streams": ("", None, 3, 400, "mixed", False),
    "large_only": ("", None, 2, 300, "large", False),
    "max_split_128": ("max_split_size_mb:128", None, 2, 400, "mixed_big", False),
    "max_split_40_rounding": (
        "max_split_size_mb:40,max_non_split_rounding_mb:64",
        None,
        1,
        400,
        "mixed_big",
        False,
    ),
    "roundup_4": ("roundup_power2_divisions:4", None, 2, 400, "mixed", False),
    "roundup_list": (
        "roundup_power2_divisions:[64:8,256:4,1024:2,>:1]",
        None,
        1,
        400,
        "mixed_big",
        False,
    ),
    "oom_fraction": ("", 300 * MB, 2, 400, "mixed_big", False),
    "oom_fraction_split": ("max_split_size_mb:64", 400 * MB, 2, 400, "mixed_big", False),
    "gc_threshold": ("garbage_collection_threshold:0.6", 500 * MB, 1, 500, "mixed_big", False),
    "gc_threshold_split": (
        "garbage_collection_threshold:0.5,max_split_size_mb:100",
        600 * MB,
        2,
        500,
        "mixed_big",
        False,
    ),
    "expandable": ("expandable_segments:True", None, 2, 400, "mixed_big", False),
    "expandable_oom": ("expandable_segments:True", 400 * MB, 2, 400, "mixed_big", False),
    "expandable_small": ("expandable_segments:True", None, 3, 400, "small", False),
    "mempool": ("", None, 2, 500, "mixed", True),
    "mempool_oom": ("max_split_size_mb:64", 300 * MB, 2, 500, "mixed_big", True),
    "mempool_expandable": ("expandable_segments:True", None, 2, 500, "mixed_big", True),
}


def pick_size(rng, mix):
    def log_uniform(lo, hi):
        return int(math.exp(rng.uniform(math.log(lo), math.log(hi))))

    r = rng.random()
    if mix == "small":
        size = log_uniform(1, MB)
    elif mix == "large":
        size = log_uniform(MB + 1, 64 * MB)
    elif mix == "mixed":
        size = log_uniform(1, MB) if r < 0.6 else log_uniform(MB, 40 * MB)
    else:  # mixed_big
        if r < 0.4:
            size = log_uniform(1, MB)
        elif r < 0.8:
            size = log_uniform(MB, 30 * MB)
        else:
            size = log_uniform(30 * MB, 200 * MB)
    # Exercise exact boundaries now and then.
    if rng.random() < 0.1:
        size = rng.choice([512, MB, MB + 1, 2 * MB, 10 * MB, 10 * MB - 1, 20 * MB, 64 * MB])
    elif rng.random() < 0.2:
        size = max(512, size // 512 * 512)
    return max(1, size)


def make_ops(name, n_streams, n_ops, mix, seed, pools):
    rng = random.Random(f"{name}:{seed}")
    ops = []
    live = []
    next_id = 0
    # MemPool bookkeeping: created pool keys, and the stack of entered ones.
    created = []
    entered = []
    next_pool = 0
    for _ in range(n_ops):
        r = rng.random()
        if pools and rng.random() < 0.08:
            q = rng.random()
            idle = [k for k in created if k not in entered]
            if q < 0.3 or not created:
                ops.append(["pool_create", next_pool, rng.random() < 0.3, rng.random() < 0.2])
                created.append(next_pool)
                next_pool += 1
            elif q < 0.6 and idle:
                k = rng.choice(idle)
                ops.append(["pool_enter", k])
                entered.append(k)
            elif q < 0.85 and entered:
                ops.append(["pool_exit", entered.pop()])
            elif idle:
                k = rng.choice(idle)
                ops.append(["pool_delete", k])
                created.remove(k)
            continue
        if r < 0.5 or not live:
            ops.append(["alloc", next_id, pick_size(rng, mix), rng.randrange(n_streams)])
            live.append(next_id)
            next_id += 1
        elif r < 0.88:
            victim = live.pop(rng.randrange(len(live)))
            ops.append(["free", victim])
        elif r < 0.95 and n_streams > 1:
            ops.append(["record_stream", rng.choice(live), rng.randrange(n_streams)])
        elif r < 0.98:
            ops.append(["empty_cache"])
        elif r < 0.99:
            ops.append(["reset_peak"])
        else:
            ops.append(["reset_accumulated"])
    # Free everything, leave and delete the pools, then flush.
    for victim in live:
        ops.append(["free", victim])
    while entered:
        ops.append(["pool_exit", entered.pop()])
    for k in created:
        ops.append(["pool_delete", k])
    ops.append(["empty_cache"])
    return ops


def collect_stats(torch):
    st = torch.cuda.memory_stats()
    out = []
    for name in STAT_ARRAYS:
        for pool in POOLS:
            for field in FIELDS:
                out.append(st[f"{name}.{pool}.{field}"])
    for name in SINGLE_STATS:
        for field in FIELDS:
            out.append(st[f"{name}.{field}"])
    for name in SCALARS:
        out.append(st[name])
    return out


def collect_snapshot(torch, stream_index):
    return collect_snapshot_of(torch, stream_index, None)


def collect_snapshot_of(torch, stream_index, mempool_id):
    segs = []
    for s in torch.cuda.memory_snapshot(mempool_id):
        segs.append(
            [
                s["address"],
                s["total_size"],
                s["allocated_size"],
                s["active_size"],
                s["requested_size"],
                stream_index[s["stream"]],
                s["segment_type"] == "large",
                list(s["segment_pool_id"]),
                [[b["size"], b["requested_size"], b["state"]] for b in s["blocks"]],
            ]
        )
    return segs


def run_scenario(name, seed):
    conf, fraction_bytes, n_streams, n_ops, mix, pools = SCENARIOS[name]
    import torch

    torch.cuda.init()
    total = torch.cuda.get_device_properties(0).total_memory
    fraction = None
    if fraction_bytes is not None:
        fraction = fraction_bytes / total
        torch.cuda.set_per_process_memory_fraction(fraction, 0)
    torch.cuda.memory._record_memory_history(max_entries=10**7, context=None, stacks="python")
    streams = [torch.cuda.default_stream()] + [torch.cuda.Stream() for _ in range(n_streams - 1)]
    stream_index = {s.cuda_stream: i for i, s in enumerate(streams)}

    ops = make_ops(name, n_streams, n_ops, mix, seed, pools)
    tensors = {}
    mempools = {}
    results = []
    # Expandable segment reservations in creation order, inferred from the
    # snapshots: a base address that appears after an operation is new.
    reservations = []
    live_bases = set()
    for op in ops:
        torch.cuda.synchronize()
        kind = op[0]
        outcome = "ok"
        if kind == "alloc":
            _, tid, size, si = op
            try:
                with torch.cuda.stream(streams[si]):
                    tensors[tid] = torch.empty(size, dtype=torch.uint8, device="cuda")
            except torch.OutOfMemoryError:
                outcome = "oom"
                tensors[tid] = None
        elif kind == "free":
            t = tensors.pop(op[1])
            del t
        elif kind == "record_stream":
            t = tensors[op[1]]
            if t is not None:
                t.record_stream(streams[op[2]])
        elif kind == "empty_cache":
            torch.cuda.empty_cache()
        elif kind == "reset_peak":
            torch.cuda.reset_peak_memory_stats()
        elif kind == "reset_accumulated":
            torch.cuda.reset_accumulated_memory_stats()
        elif kind == "pool_create":
            _, k, use_on_oom, no_split = op
            pool = torch.cuda.MemPool(use_on_oom=use_on_oom, no_split=no_split)
            mempools[k] = pool
            op.append(list(pool.id))
        elif kind == "pool_enter":
            torch._C._cuda_beginAllocateCurrentThreadToPool(0, mempools[op[1]].id)
        elif kind == "pool_exit":
            pid = mempools[op[1]].id
            torch._C._cuda_endAllocateToPool(0, pid)
            torch._C._cuda_releasePool(0, pid)
        elif kind == "pool_delete":
            pool = mempools.pop(op[1])
            del pool
        torch.cuda.synchronize()
        snapshot = collect_snapshot(torch, stream_index)
        result = {"outcome": outcome, "stats": collect_stats(torch), "snapshot": snapshot}
        if mempools:
            result["pool_snapshots"] = {
                str(k): collect_snapshot_of(torch, stream_index, p.id) for k, p in sorted(mempools.items())
            }
        results.append(result)
        bases = {seg["expandable_segment_base"] for seg in torch.cuda.memory_snapshot() if seg["is_expandable"]}
        reservations.extend(sorted(bases - live_bases))
        live_bases = bases

    snap = torch.cuda.memory._snapshot()
    trace = []
    for e in snap["device_traces"][0]:
        stream = stream_index.get(e["stream"], -1)
        addr = e["addr"] if "addr" in e else e["device_free"]
        trace.append([e["action"], addr, e["size"], stream])
    return {
        "name": name,
        "seed": seed,
        "conf": conf,
        "total_memory": total,
        "fraction": fraction,
        "streams": n_streams,
        "stream_handles": [s.cuda_stream for s in streams],
        "ops": ops,
        "results": results,
        "trace": trace,
        "reservations": reservations,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--only", default=None)
    p.add_argument("--child", nargs=2, metavar=("NAME", "SEED"))
    args = p.parse_args()

    if args.child:
        name, seed = args.child[0], int(args.child[1])
        data = run_scenario(name, seed)
        path = os.path.join(args.out, f"{name}_{seed}.json.gz")
        with gzip.open(path, "wt", compresslevel=9) as f:
            json.dump(data, f, separators=(",", ":"))
        print(f"wrote {path}: {len(data['ops'])} ops, {len(data['trace'])} trace entries")
        return

    os.makedirs(args.out, exist_ok=True)
    for name, (conf, *_rest) in SCENARIOS.items():
        if args.only and args.only != name:
            continue
        for seed in range(args.seeds):
            env = dict(os.environ)
            env["PYTORCH_CUDA_ALLOC_CONF"] = conf
            env.pop("PYTORCH_ALLOC_CONF", None)
            subprocess.run(
                [sys.executable, __file__, "--out", args.out, "--child", name, str(seed)],
                env=env,
                check=True,
            )


if __name__ == "__main__":
    main()
