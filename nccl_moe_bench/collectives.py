"""Multi-GPU NCCL collective benchmarks with synchronized CUDA-event timing."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from .roofline import MIB, algbw_gbps, bus_bytes_per_rank, busbw_gbps, pct_of_peak

DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}

COLLECTIVE_OPS = ("all_reduce", "all_gather", "reduce_scatter")


def planned_iters(size_mb: float, base_iters: int) -> int:
    """More repetitions for small messages so event timing is stable."""
    if size_mb <= 1:
        return max(base_iters, 200)
    if size_mb <= 8:
        return max(base_iters, 100)
    if size_mb <= 64:
        return max(base_iters, 30)
    return base_iters


def _gather_times(elapsed_ms: float, world_size: int, device: torch.device) -> list[float]:
    """Gather per-rank elapsed times with NCCL all_gather."""
    local = torch.tensor([elapsed_ms], dtype=torch.float64, device=device)
    gathered = [torch.zeros_like(local) for _ in range(world_size)]
    dist.all_gather(gathered, local)
    return [float(t.item()) for t in gathered]


def _time_op(op_fn, warmup: int, iters: int, device: torch.device) -> float:
    for _ in range(warmup):
        op_fn()
    dist.barrier()
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        op_fn()
    end.record()
    torch.cuda.synchronize(device)
    return float(start.elapsed_time(end)) / float(iters)


def benchmark_collectives(
    rank: int,
    world_size: int,
    device: torch.device,
    sizes_mb: list[float],
    dtypes: list[str],
    warmup_iters: int,
    base_iters: int,
    peak_gbps: float,
) -> list[dict[str, Any]]:
    """Run AllReduce, AllGather and ReduceScatter across sizes and dtypes.

    Every rank executes every case. Rank 0 receives the per-rank timing lists
    through an all_gather of a scalar tensor and records max and mean times.
    """
    records: list[dict[str, Any]] = []
    for dtype_name in dtypes:
        if dtype_name not in DTYPE_MAP:
            raise ValueError(f"unsupported dtype: {dtype_name}")
        dtype = DTYPE_MAP[dtype_name]
        elem_size = torch.tensor([], dtype=dtype).element_size()
        for size_mb in sizes_mb:
            payload_bytes = int(round(size_mb * MIB))
            numel = payload_bytes // elem_size
            # Keep per-rank payload identical across ranks and divisible by
            # world_size for reduce_scatter.
            numel = (numel // world_size) * world_size
            if numel <= 0:
                continue
            payload_bytes = numel * elem_size
            iters = planned_iters(size_mb, base_iters)

            for op in COLLECTIVE_OPS:
                if rank == 0:
                    print(
                        f"[collectives] op={op} dtype={dtype_name} "
                        f"size_mb={size_mb:g} iters={iters}",
                        flush=True,
                    )
                if op == "all_reduce":
                    buf = torch.ones(numel, dtype=dtype, device=device)

                    def op_fn():
                        dist.all_reduce(buf, op=dist.ReduceOp.SUM)

                elif op == "all_gather":
                    inp = torch.ones(numel, dtype=dtype, device=device)
                    out = torch.empty(numel * world_size, dtype=dtype, device=device)

                    def op_fn():
                        dist.all_gather_into_tensor(out, inp)

                else:
                    inp = torch.ones(numel, dtype=dtype, device=device)
                    out = torch.empty(numel // world_size, dtype=dtype, device=device)

                    def op_fn():
                        dist.reduce_scatter_tensor(out, inp)

                local_ms = _time_op(op_fn, warmup_iters, iters, device)
                per_rank_ms = _gather_times(local_ms, world_size, device)
                max_ms = max(per_rank_ms)
                mean_ms = sum(per_rank_ms) / len(per_rank_ms)
                time_s = max_ms / 1000.0
                bus_bytes = bus_bytes_per_rank(op, payload_bytes, world_size)
                record = {
                    "op": op,
                    "dtype": dtype_name,
                    "size_mb": float(size_mb),
                    "payload_bytes_per_rank": int(payload_bytes),
                    "bus_bytes_per_rank": float(bus_bytes),
                    "world_size": int(world_size),
                    "iters": int(iters),
                    "warmup_iters": int(warmup_iters),
                    "time_ms": max_ms,
                    "mean_ms": mean_ms,
                    "per_rank_ms": per_rank_ms,
                    "algbw_gbps": algbw_gbps(payload_bytes, time_s),
                    "busbw_gbps": busbw_gbps(op, payload_bytes, world_size, time_s),
                    "peak_gbps": float(peak_gbps),
                    "pct_peak": pct_of_peak(
                        busbw_gbps(op, payload_bytes, world_size, time_s), peak_gbps
                    ),
                }
                if rank == 0:
                    records.append(record)
                    print(
                        f"  time_ms={record['time_ms']:.4f} "
                        f"algbw={record['algbw_gbps']:.2f} GB/s "
                        f"busbw={record['busbw_gbps']:.2f} GB/s "
                        f"pct_peak={record['pct_peak']:.1f}%",
                        flush=True,
                    )
                del op_fn
                if op == "all_reduce":
                    del buf
                else:
                    del inp, out
                torch.cuda.empty_cache()
    return records
