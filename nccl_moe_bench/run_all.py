"""CLI entrypoint for local single-GPU and 2x T4 distributed benchmarks."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from .collectives import DTYPE_MAP as COLLECTIVE_DTYPES
from .collectives import benchmark_collectives
from .env import collect_env
from .moe import benchmark_moe
from .overlap import benchmark_memory, benchmark_overlap, benchmark_triton
from .roofline import pcie_peak_gbps, peak_assumptions
from .schema import SCHEMA_VERSION, validate_results

MIB = 1024 * 1024


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_int_list(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_float_list(value: str) -> list[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def parse_str_list(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nccl_moe_bench",
        description="Benchmark NCCL collectives, MoE all-to-all, and compute/comm overlap.",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "local", "kaggle"),
        default="auto",
        help="local runs the single-GPU overlap benchmark; kaggle runs 2-GPU NCCL and MoE.",
    )
    parser.add_argument("--out", default=None, help="Output JSON path.")
    parser.add_argument(
        "--sizes-mb",
        default="1,2,4,8,16,32,64,128,256,512",
        help="Comma-separated per-rank collective message sizes in MiB.",
    )
    parser.add_argument(
        "--dtypes",
        default="float16,float32",
        help="Comma-separated collective dtypes (bf16 is skipped below sm_80).",
    )
    parser.add_argument("--expert-counts", default="4,8")
    parser.add_argument("--tokens-per-rank", default="1024,4096,16384")
    parser.add_argument("--hidden-dim", type=int, default=2048)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--capacity-factor", type=float, default=1.25)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--skip-triton",
        action="store_true",
        help="Skip the optional Triton kernel benchmark in local mode.",
    )
    return parser


def write_json(path: str | Path, data: dict[str, Any]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")


def run_local(args: argparse.Namespace, out_path: str) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("local mode requires a CUDA GPU")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    env = collect_env([0])
    env_device = env["devices"][0]
    memory_peak = env_device.get("memory_peak_gbps") or 256.032
    pcie_gen = env_device.get("nvidia_smi_pcie_link_gen") or 4
    pcie_width = env_device.get("nvidia_smi_pcie_link_width") or 8
    if pcie_gen not in (1, 2, 3, 4, 5, 6):
        pcie_gen = 4
    pcie_peak = pcie_peak_gbps(int(pcie_gen), int(pcie_width))

    print(
        f"[local] gpu={env_device['name']} capability={env_device['capability']} "
        f"torch={env['torch_version']} cuda={env['torch_cuda_version']} "
        f"memory_peak={memory_peak:.2f} GB/s pcie_peak={pcie_peak:.2f} GB/s",
        flush=True,
    )

    memory = benchmark_memory(device, memory_peak, size_mb=256.0, iters=20)
    print(
        f"[local] memory copy_rw={memory['copy_rw_gbps']:.2f} GB/s "
        f"({memory['pct_peak_rw']:.1f}% of peak)",
        flush=True,
    )
    overlap = benchmark_overlap(
        device,
        memory_peak_gbps=memory_peak,
        pcie_peak_gbps_value=pcie_peak,
    )
    for key in ("d2d", "pinned_h2d"):
        item = overlap[key]
        print(
            f"[local] overlap {key}: compute={item['compute_ms']:.3f} ms "
            f"comm={item['comm_ms']:.3f} ms serial={item['serial_ms']:.3f} ms "
            f"overlapped={item['overlapped_ms']:.3f} ms "
            f"efficiency={item['overlap_efficiency']:.3f} "
            f"speedup={item['speedup_vs_serial']:.2f}x",
            flush=True,
        )
    if args.skip_triton:
        triton_result: dict[str, Any] = {"available": False, "skipped": True}
    else:
        triton_result = benchmark_triton(device, memory_peak_gbps=memory_peak)
        if triton_result.get("available"):
            print(
                f"[local] triton silu_mul: {triton_result['time_ms']:.3f} ms "
                f"{triton_result['effective_gbps']:.1f} GB/s "
                f"max_abs_diff={triton_result['max_abs_diff']:.5f} "
                f"ok={triton_result['correctness_ok']}",
                flush=True,
            )
        else:
            print(f"[local] triton unavailable: {triton_result.get('error')}", flush=True)

    assumptions = peak_assumptions()
    assumptions["measured_device_memory_peak_gbps"] = memory_peak
    assumptions["measured_pcie_peak_gbps"] = pcie_peak
    data = {
        "schema_version": SCHEMA_VERSION,
        "mode": "local_single_gpu",
        "created_utc": utc_now(),
        "env": env,
        "peak_assumptions": assumptions,
        "memory": memory,
        "overlap": overlap,
        "triton": triton_result,
        "summary": {
            "d2d_overlap_efficiency": overlap["d2d"]["overlap_efficiency"],
            "pinned_h2d_overlap_efficiency": overlap["pinned_h2d"]["overlap_efficiency"],
            "memory_copy_rw_gbps": memory["copy_rw_gbps"],
            "memory_pct_peak_rw": memory["pct_peak_rw"],
        },
    }
    validate_results(data, "local_single_gpu")
    write_json(out_path, data)
    print(f"[local] wrote {out_path}", flush=True)
    return data


def _distributed_worker(
    rank: int,
    world_size: int,
    init_method: str,
    out_path: str,
    worker_args: dict[str, Any],
) -> None:
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        backend="nccl",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=dt.timedelta(minutes=10),
    )
    try:
        props = torch.cuda.get_device_properties(rank)
        print(
            f"[rank {rank}] device={props.name} capability={props.major}.{props.minor} "
            f"backend={dist.get_backend()} world_size={world_size}",
            flush=True,
        )
        # Smoke test NCCL before long benchmarks.
        smoke = torch.ones(1024 * 1024, dtype=torch.float16, device=device)
        dist.all_reduce(smoke)
        torch.cuda.synchronize(device)
        if rank == 0:
            print("[rank 0] NCCL smoke all_reduce ok", flush=True)
        del smoke
        dist.barrier()

        collectives = benchmark_collectives(
            rank,
            world_size,
            device,
            sizes_mb=worker_args["sizes_mb"],
            dtypes=worker_args["dtypes"],
            warmup_iters=worker_args["warmup"],
            base_iters=worker_args["iters"],
            peak_gbps=worker_args["pcie_peak_gbps"],
        )
        moe_records = benchmark_moe(
            rank,
            world_size,
            device,
            expert_counts=worker_args["expert_counts"],
            tokens_per_rank_list=worker_args["tokens_per_rank"],
            hidden_dim=worker_args["hidden_dim"],
            top_k=worker_args["top_k"],
            capacity_factor=worker_args["capacity_factor"],
            dtype_name=worker_args["moe_dtype"],
            warmup_iters=worker_args["warmup"],
            base_iters=worker_args["iters"],
            seed=worker_args["seed"],
        )
        if rank == 0:
            assumptions = peak_assumptions()
            assumptions["t4_collective_peak_gbps"] = worker_args["pcie_peak_gbps"]
            data = {
                "schema_version": SCHEMA_VERSION,
                "mode": "kaggle_2x_t4",
                "created_utc": utc_now(),
                "env": worker_args["env"],
                "peak_assumptions": assumptions,
                "metadata": worker_args["metadata"],
                "collectives": collectives,
                "moe": moe_records,
            }
            validate_results(data, "kaggle_2x_t4")
            write_json(out_path, data)
            print(
                f"[rank 0] wrote {out_path} "
                f"collectives={len(collectives)} moe={len(moe_records)}",
                flush=True,
            )
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run_kaggle(args: argparse.Namespace, out_path: str) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("kaggle mode requires CUDA GPUs")
    device_count = torch.cuda.device_count()
    if device_count < args.world_size:
        raise RuntimeError(
            f"kaggle mode needs {args.world_size} GPUs, found {device_count}"
        )
    world_size = int(args.world_size)
    env = collect_env(list(range(world_size)))
    print(
        f"[kaggle] torch={env['torch_version']} cuda={env['torch_cuda_version']} "
        f"nccl={env['nccl_version']} device_count={device_count} cpu_count={env['cpu_count']}",
        flush=True,
    )
    for device in env["devices"]:
        print(
            f"[kaggle] gpu={device['index']} {device['name']} "
            f"capability={device['capability']} "
            f"memory_gb={device['total_memory_bytes'] / 1e9:.2f} "
            f"memory_peak={device.get('memory_peak_gbps')} "
            f"pcie_gen={device.get('nvidia_smi_pcie_link_gen')} "
            f"pcie_width={device.get('nvidia_smi_pcie_link_width')}",
            flush=True,
        )
    print(f"[kaggle] peer_access={env['peer_access']}", flush=True)

    dtypes = list(args.dtypes)
    skipped_dtypes: dict[str, str] = {}
    min_major = min(device["major"] for device in env["devices"])
    if min_major < 8 and "bfloat16" in dtypes:
        dtypes = [dtype for dtype in dtypes if dtype != "bfloat16"]
        skipped_dtypes["bfloat16"] = (
            "T4 is sm_75 and has no efficient bfloat16 tensor-core path; "
            "fp16 and fp32 are measured instead."
        )
    for dtype in dtypes:
        if dtype not in COLLECTIVE_DTYPES:
            raise ValueError(f"unsupported dtype: {dtype}")
    if "float16" not in dtypes:
        raise ValueError("kaggle mode requires float16 in --dtypes for MoE benchmark")
    print(f"[kaggle] collectives dtypes={dtypes} skipped={skipped_dtypes}", flush=True)

    # T4 ceiling: PCIe Gen3 x16 one-way theoretical bandwidth.
    pcie_peak = pcie_peak_gbps(3, 16)
    metadata = {
        "mode": "kaggle_2x_t4",
        "world_size": world_size,
        "collective_peak_gbps": pcie_peak,
        "collective_peak_assumption": (
            "Tesla T4 PCIe Gen3 x16 one-way theoretical bandwidth "
            "= 8.0 GT/s * 16 lanes * (128/130) / 8 = 15.754 GB/s. "
            "Ring bus bandwidth counts bytes sent per rank (one direction)."
        ),
        "collective_dtypes": dtypes,
        "skipped_dtypes": skipped_dtypes,
        "moe_dtype": "float16",
        "moe_expert_counts": list(args.expert_counts),
        "moe_tokens_per_rank": list(args.tokens_per_rank),
        "moe_hidden_dim": int(args.hidden_dim),
        "moe_top_k": int(args.top_k),
        "moe_capacity_factor": float(args.capacity_factor),
        "sizes_mb": list(args.sizes_mb),
        "warmup_iters": int(args.warmup),
        "base_iters": int(args.iters),
        "seed": int(args.seed),
    }

    # If P2P is unavailable, force NCCL through shared memory to avoid hangs.
    p2p_ok = all(env["peer_access"].values()) if env["peer_access"] else True
    if not p2p_ok:
        os.environ["NCCL_P2P_DISABLE"] = "1"
    os.environ.setdefault("NCCL_IB_DISABLE", "1")

    worker_args = {
        "sizes_mb": list(args.sizes_mb),
        "dtypes": dtypes,
        "expert_counts": list(args.expert_counts),
        "tokens_per_rank": list(args.tokens_per_rank),
        "hidden_dim": int(args.hidden_dim),
        "top_k": int(args.top_k),
        "capacity_factor": float(args.capacity_factor),
        "moe_dtype": "float16",
        "warmup": int(args.warmup),
        "iters": int(args.iters),
        "seed": int(args.seed),
        "pcie_peak_gbps": pcie_peak,
        "env": env,
        "metadata": metadata,
    }

    rendezvous_dir = tempfile.mkdtemp(prefix="nccl_moe_bench_")
    init_method = "file://" + os.path.join(rendezvous_dir, "rendezvous")
    torch.multiprocessing.spawn(
        _distributed_worker,
        nprocs=world_size,
        args=(world_size, init_method, out_path, worker_args),
        join=True,
    )
    if not Path(out_path).exists():
        raise RuntimeError(f"distributed run finished without writing {out_path}")
    with Path(out_path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    print(
        f"[kaggle] done collectives={len(data['collectives'])} moe={len(data['moe'])}",
        flush=True,
    )
    return data


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.sizes_mb = parse_float_list(args.sizes_mb)
    args.dtypes = parse_str_list(args.dtypes)
    args.expert_counts = parse_int_list(args.expert_counts)
    args.tokens_per_rank = parse_int_list(args.tokens_per_rank)

    mode = args.mode
    if mode == "auto":
        if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
            mode = "kaggle"
        else:
            mode = "local"
    if args.out is None:
        if mode == "local":
            args.out = "results/rtx4060_local.json"
        else:
            args.out = "results/kaggle_2xt4.json"
    print(f"[nccl_moe_bench] mode={mode} out={args.out}", flush=True)
    if mode == "local":
        run_local(args, args.out)
    else:
        run_kaggle(args, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
