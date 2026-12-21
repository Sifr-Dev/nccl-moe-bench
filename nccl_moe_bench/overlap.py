"""Single-GPU compute/communication overlap benchmark using real CUDA streams.

The compute workload is a chunked two-GEMM expert MLP in fp16. The communication
proxy is an asynchronous copy issued on a second CUDA stream. Two variants are
reported:

* d2d: device-to-device global memory copy via ``Tensor.copy_`` on a separate
  stream. On consumer GPUs this path competes with GEMMs for memory/SM
  resources and shows only partial overlap.
* pinned_h2d: host-to-device copy from pinned host memory on a separate stream.
  This uses the PCIe copy engine, so it can overlap nearly fully with SM compute.

Overlap efficiency is (compute + comm - overlapped) / max(compute, comm).
"""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn.functional as F

from .roofline import GB, overlap_efficiency, pct_of_peak


def _time_span_on_stream(
    fn: Callable[[], None],
    stream: torch.cuda.Stream,
    warmup: int,
    iters: int,
) -> float:
    for _ in range(warmup):
        with torch.cuda.stream(stream):
            fn()
    torch.cuda.synchronize()
    stream.wait_stream(torch.cuda.current_stream())
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(stream):
        start.record(stream)
        for _ in range(iters):
            fn()
        end.record(stream)
    stream.synchronize()
    return float(start.elapsed_time(end)) / float(iters)


def _overlap_once_ms(
    compute_fn: Callable[[], None],
    comm_fn: Callable[[], None],
    compute_stream: torch.cuda.Stream,
    comm_stream: torch.cuda.Stream,
) -> dict[str, float]:
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    end_compute = torch.cuda.Event(enable_timing=True)
    end_comm = torch.cuda.Event(enable_timing=True)
    start.record()
    compute_stream.wait_event(start)
    comm_stream.wait_event(start)
    with torch.cuda.stream(compute_stream):
        compute_fn()
        end_compute.record(compute_stream)
    with torch.cuda.stream(comm_stream):
        comm_fn()
        end_comm.record(comm_stream)
    current = torch.cuda.current_stream()
    current.wait_event(end_compute)
    current.wait_event(end_comm)
    end.record()
    torch.cuda.synchronize()
    return {
        "total_ms": float(start.elapsed_time(end)),
        "compute_stream_ms": float(start.elapsed_time(end_compute)),
        "comm_stream_ms": float(start.elapsed_time(end_comm)),
    }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _run_overlap_experiment(
    name: str,
    compute_fn: Callable[[], None],
    comm_fn: Callable[[], None],
    compute_stream: torch.cuda.Stream,
    comm_stream: torch.cuda.Stream,
    warmup: int,
    iters: int,
    comm_bytes: int,
    comm_peak_gbps: float,
    transfer_bytes_counted: int,
) -> dict[str, Any]:
    compute_ms = _time_span_on_stream(compute_fn, compute_stream, warmup, iters)
    comm_ms = _time_span_on_stream(comm_fn, comm_stream, warmup, iters)
    serial_ms = _time_span_on_stream(
        lambda: (compute_fn(), comm_fn()), compute_stream, warmup, iters
    )

    for _ in range(warmup):
        _overlap_once_ms(compute_fn, comm_fn, compute_stream, comm_stream)
    samples = [
        _overlap_once_ms(compute_fn, comm_fn, compute_stream, comm_stream)
        for _ in range(iters)
    ]
    total_samples = [s["total_ms"] for s in samples]
    compute_stream_samples = [s["compute_stream_ms"] for s in samples]
    comm_stream_samples = [s["comm_stream_ms"] for s in samples]
    overlapped_ms = _mean(total_samples)
    compute_s = compute_ms / 1000.0
    comm_s = comm_ms / 1000.0
    overlap_s = overlapped_ms / 1000.0
    efficiency = overlap_efficiency(compute_s, comm_s, overlap_s)
    time_saved_ms = compute_ms + comm_ms - overlapped_ms
    speedup = serial_ms / overlapped_ms if overlapped_ms > 0 else 0.0
    achieved_gbps = float(transfer_bytes_counted) / comm_s / GB if comm_s > 0 else 0.0
    return {
        "name": name,
        "comm_bytes": int(comm_bytes),
        "transfer_bytes_counted": int(transfer_bytes_counted),
        "compute_ms": compute_ms,
        "comm_ms": comm_ms,
        "serial_ms": serial_ms,
        "overlapped_ms": overlapped_ms,
        "overlapped_median_ms": _median(total_samples),
        "overlapped_compute_stream_ms": _mean(compute_stream_samples),
        "overlapped_comm_stream_ms": _mean(comm_stream_samples),
        "overlapped_samples_ms": total_samples,
        "time_saved_ms": time_saved_ms,
        "overlap_efficiency": efficiency,
        "speedup_vs_serial": speedup,
        "comm_achieved_gbps": achieved_gbps,
        "comm_peak_gbps": float(comm_peak_gbps),
        "comm_pct_peak": pct_of_peak(achieved_gbps, comm_peak_gbps),
        "iters": int(iters),
        "warmup_iters": int(warmup),
    }


def benchmark_memory(device: torch.device, peak_gbps: float, size_mb: float = 256.0, iters: int = 20) -> dict[str, Any]:
    numel = int(size_mb * 1024 * 1024) // 2
    src = torch.ones(numel, dtype=torch.float16, device=device)
    dst = torch.empty_like(src)
    stream = torch.cuda.Stream(device=device)
    time_ms = _time_span_on_stream(
        lambda: dst.copy_(src, non_blocking=True), stream, 3, iters
    )
    time_s = time_ms / 1000.0
    one_way_bytes = numel * 2
    one_way_gbps = float(one_way_bytes) / time_s / GB
    rw_gbps = 2.0 * one_way_gbps
    del src, dst
    torch.cuda.empty_cache()
    return {
        "size_mb": float(size_mb),
        "dtype": "float16",
        "iters": int(iters),
        "time_ms": time_ms,
        "one_way_gbps": one_way_gbps,
        "copy_rw_gbps": rw_gbps,
        "peak_gbps": float(peak_gbps),
        "pct_peak_rw": pct_of_peak(rw_gbps, peak_gbps),
    }


def benchmark_overlap(
    device: torch.device,
    *,
    memory_peak_gbps: float,
    pcie_peak_gbps_value: float,
    chunks: int = 16,
    batch: int = 256,
    hidden_dim: int = 2048,
    intermediate_dim: int = 4096,
    warmup: int = 3,
    iters: int = 10,
    seed: int = 7,
) -> dict[str, Any]:
    """Run the chunked GEMM MLP overlap experiment on one GPU."""
    dtype = torch.float16
    elem_size = 2
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(
        chunks * batch, hidden_dim, generator=gen, device=device, dtype=torch.float32
    ).to(dtype)
    w1 = (
        torch.randn(
            hidden_dim, intermediate_dim, generator=gen, device=device, dtype=torch.float32
        ).to(dtype)
        * 0.02
    )
    w2 = (
        torch.randn(
            intermediate_dim, hidden_dim, generator=gen, device=device, dtype=torch.float32
        ).to(dtype)
        * 0.02
    )
    out = torch.empty(chunks * batch, hidden_dim, device=device, dtype=dtype)
    compute_stream = torch.cuda.Stream(device=device)
    comm_stream = torch.cuda.Stream(device=device)

    def compute_fn() -> None:
        for i in range(chunks):
            start = i * batch
            end = start + batch
            a = x[start:end]
            h = F.silu(a @ w1)
            out[start:end] = h @ w2

    # Warm up GEMM kernels and measure compute-only time.
    compute_ms = _time_span_on_stream(compute_fn, compute_stream, warmup, iters)

    # Calibrate D2D transfer size so comm time is close to compute time.
    probe_bytes = 64 * 1024 * 1024
    probe_numel = probe_bytes // elem_size
    probe_src = torch.ones(probe_numel, dtype=dtype, device=device)
    probe_dst = torch.empty_like(probe_src)
    probe_ms = _time_span_on_stream(
        lambda: probe_dst.copy_(probe_src, non_blocking=True), comm_stream, 2, 5
    )
    d2d_one_way_gbps = float(probe_bytes) / (probe_ms / 1000.0) / GB
    target_d2d_bytes = int(compute_ms / 1000.0 * d2d_one_way_gbps * GB * 0.9)
    target_d2d_bytes = max(probe_bytes, min(target_d2d_bytes, 768 * 1024 * 1024))
    chunk_bytes = target_d2d_bytes // chunks
    chunk_bytes = (chunk_bytes // 256) * 256
    total_d2d_bytes = chunk_bytes * chunks
    del probe_src, probe_dst
    torch.cuda.empty_cache()

    d2d_src = torch.ones(total_d2d_bytes // elem_size, dtype=dtype, device=device)
    d2d_dst = torch.empty_like(d2d_src)

    def d2d_comm_fn() -> None:
        step = total_d2d_bytes // elem_size // chunks
        for i in range(chunks):
            lo = i * step
            hi = (i + 1) * step
            d2d_dst[lo:hi].copy_(d2d_src[lo:hi], non_blocking=True)

    d2d_result = _run_overlap_experiment(
        "d2d",
        compute_fn,
        d2d_comm_fn,
        compute_stream,
        comm_stream,
        warmup,
        iters,
        total_d2d_bytes,
        memory_peak_gbps,
        2 * total_d2d_bytes,
    )
    del d2d_src, d2d_dst
    torch.cuda.empty_cache()

    # Calibrate pinned host-to-device transfer size with the same approach.
    probe_host_bytes = 16 * 1024 * 1024
    probe_host = torch.ones(probe_host_bytes // elem_size, dtype=dtype, pin_memory=True)
    probe_dev = torch.empty(probe_host_bytes // elem_size, dtype=dtype, device=device)
    probe_h_ms = _time_span_on_stream(
        lambda: probe_dev.copy_(probe_host, non_blocking=True), comm_stream, 2, 5
    )
    h2d_gbps = float(probe_host_bytes) / (probe_h_ms / 1000.0) / GB
    target_h_bytes = int(compute_ms / 1000.0 * h2d_gbps * GB * 0.9)
    target_h_bytes = max(probe_host_bytes, min(target_h_bytes, 512 * 1024 * 1024))
    host_chunk_bytes = target_h_bytes // chunks
    host_chunk_bytes = (host_chunk_bytes // 256) * 256
    total_h_bytes = host_chunk_bytes * chunks
    del probe_host, probe_dev
    torch.cuda.empty_cache()

    host_src = torch.ones(total_h_bytes // elem_size, dtype=dtype, pin_memory=True)
    dev_dst = torch.empty(total_h_bytes // elem_size, dtype=dtype, device=device)

    def pinned_h2d_comm_fn() -> None:
        step = total_h_bytes // elem_size // chunks
        for i in range(chunks):
            lo = i * step
            hi = (i + 1) * step
            dev_dst[lo:hi].copy_(host_src[lo:hi], non_blocking=True)

    pinned_result = _run_overlap_experiment(
        "pinned_h2d",
        compute_fn,
        pinned_h2d_comm_fn,
        compute_stream,
        comm_stream,
        warmup,
        iters,
        total_h_bytes,
        pcie_peak_gbps_value,
        total_h_bytes,
    )
    del host_src, dev_dst

    # Recompute compute-only time without the extra warmup effects.
    final_compute_ms = _time_span_on_stream(compute_fn, compute_stream, warmup, iters)
    d2d_result["compute_ms"] = final_compute_ms
    pinned_result["compute_ms"] = final_compute_ms
    for result in (d2d_result, pinned_result):
        c_s = final_compute_ms / 1000.0
        m_s = result["comm_ms"] / 1000.0
        o_s = result["overlapped_ms"] / 1000.0
        result["overlap_efficiency"] = overlap_efficiency(c_s, m_s, o_s)
        result["time_saved_ms"] = final_compute_ms + result["comm_ms"] - result["overlapped_ms"]
        result["speedup_vs_serial"] = (
            result["serial_ms"] / result["overlapped_ms"]
            if result["overlapped_ms"] > 0
            else 0.0
        )

    return {
        "config": {
            "chunks": int(chunks),
            "batch_per_chunk": int(batch),
            "hidden_dim": int(hidden_dim),
            "intermediate_dim": int(intermediate_dim),
            "dtype": "float16",
            "compute": "two GEMMs per chunk with SiLU activation",
            "warmup_iters": int(warmup),
            "iters": int(iters),
            "seed": int(seed),
        },
        "compute_only_ms": final_compute_ms,
        "d2d": d2d_result,
        "pinned_h2d": pinned_result,
        "formula": "overlap_efficiency = (compute + comm - overlapped) / max(compute, comm)",
    }


def benchmark_triton(
    device: torch.device,
    *,
    memory_peak_gbps: float,
    n_elements: int = 16 * 1024 * 1024,
    iters: int = 20,
) -> dict[str, Any]:
    """Optional Triton SiLU-mul kernel correctness and bandwidth check."""
    try:
        import triton
        import triton.language as tl
    except Exception as exc:  # pragma: no cover - depends on local environment
        return {"available": False, "error": f"triton import failed: {exc}"}

    try:
        @triton.jit
        def _silu_mul_kernel(a_ptr, b_ptr, out_ptr, n, BLOCK: tl.constexpr):
            pid = tl.program_id(0)
            offsets = pid * BLOCK + tl.arange(0, BLOCK)
            mask = offsets < n
            a = tl.load(a_ptr + offsets, mask=mask).to(tl.float32)
            b = tl.load(b_ptr + offsets, mask=mask).to(tl.float32)
            out = (a * tl.sigmoid(a) * b).to(tl.float16)
            tl.store(out_ptr + offsets, out, mask=mask)

        torch.manual_seed(11)
        a = torch.randn(n_elements, device=device, dtype=torch.float16)
        b = torch.randn(n_elements, device=device, dtype=torch.float16)
        out = torch.empty_like(a)
        grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK"]),)
        block = 1024
        warps = 4
        _silu_mul_kernel[grid](a, b, out, n_elements, BLOCK=block, num_warps=warps)
        torch.cuda.synchronize()
        ref = (F.silu(a.float()) * b.float()).to(torch.float16)
        max_abs_diff = float((out.float() - ref.float()).abs().max().item())
        ok = max_abs_diff < 5e-2

        for _ in range(3):
            _silu_mul_kernel[grid](a, b, out, n_elements, BLOCK=block, num_warps=warps)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            _silu_mul_kernel[grid](a, b, out, n_elements, BLOCK=block, num_warps=warps)
        end.record()
        torch.cuda.synchronize()
        time_ms = float(start.elapsed_time(end)) / float(iters)
        traffic_bytes = 3 * n_elements * 2
        gbps = float(traffic_bytes) / (time_ms / 1000.0) / GB
        result = {
            "available": True,
            "kernel": "silu_mul",
            "n_elements": int(n_elements),
            "dtype": "float16",
            "block_size": int(block),
            "num_warps": int(warps),
            "max_abs_diff": max_abs_diff,
            "correctness_ok": bool(ok),
            "iters": int(iters),
            "time_ms": time_ms,
            "effective_gbps": gbps,
            "memory_peak_gbps": float(memory_peak_gbps),
            "pct_peak": pct_of_peak(gbps, memory_peak_gbps),
            "triton_version": getattr(triton, "__version__", None),
        }
        del a, b, out, ref
        torch.cuda.empty_cache()
        return result
    except Exception as exc:  # pragma: no cover - depends on local environment
        return {"available": False, "error": str(exc)}
