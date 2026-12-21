"""Real distributed MoE All-to-All dispatch and combine benchmark.

The benchmark runs on two (or more) GPUs with torch.distributed and the NCCL
backend. Each rank owns `num_experts // world_size` experts. Tokens are routed
with top-k gating, capacity limited globally, permuted into destination-major
send buffers, exchanged with variable-size `dist.all_to_all_single`, processed
by local expert MLP weights, and returned with the reverse all-to-all split
sizes before weighted combine back to token order.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .roofline import GB, load_balance_factor
from .routing import (
    apply_capacity,
    build_destination_plan,
    build_send_counts,
    compute_capacity,
    permute_rows,
    recv_expert_ids_and_splits,
    route_tokens,
    weighted_index_add,
)

DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _gather_times(elapsed_ms: float, world_size: int, device: torch.device) -> list[float]:
    local = torch.tensor([elapsed_ms], dtype=torch.float64, device=device)
    gathered = [torch.zeros_like(local) for _ in range(world_size)]
    dist.all_gather(gathered, local)
    return [float(t.item()) for t in gathered]


def _timed_phase(fn, warmup: int, iters: int, device: torch.device, world_size: int) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    dist.barrier()
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize(device)
    local_ms = float(start.elapsed_time(end)) / float(iters)
    per_rank_ms = _gather_times(local_ms, world_size, device)
    return {
        "local_ms": local_ms,
        "per_rank_ms": per_rank_ms,
        "max_ms": max(per_rank_ms),
        "mean_ms": sum(per_rank_ms) / len(per_rank_ms),
    }


def _make_expert_weights(
    num_experts: int,
    hidden_dim: int,
    dtype: torch.dtype,
    device: torch.device,
    seed: int,
) -> list[torch.Tensor]:
    weights: list[torch.Tensor] = []
    for expert in range(num_experts):
        gen = torch.Generator(device=device).manual_seed(seed + 100 + expert)
        w = torch.randn(
            hidden_dim, hidden_dim, generator=gen, device=device, dtype=torch.float32
        ).to(dtype)
        w.mul_(1.0 / math.sqrt(hidden_dim))
        weights.append(w.contiguous())
    return weights


def benchmark_moe(
    rank: int,
    world_size: int,
    device: torch.device,
    *,
    expert_counts: list[int],
    tokens_per_rank_list: list[int],
    hidden_dim: int,
    top_k: int,
    capacity_factor: float,
    dtype_name: str,
    warmup_iters: int,
    base_iters: int,
    seed: int = 1234,
) -> list[dict[str, Any]]:
    """Run the MoE all-to-all suite and return records on rank 0."""
    if dtype_name not in DTYPE_MAP:
        raise ValueError(f"unsupported dtype: {dtype_name}")
    dtype = DTYPE_MAP[dtype_name]
    elem_size = torch.tensor([], dtype=dtype).element_size()
    records: list[dict[str, Any]] = []

    for num_experts in expert_counts:
        if num_experts % world_size != 0:
            raise ValueError(
                f"expert count {num_experts} must be divisible by world_size {world_size}"
            )
        local_experts = num_experts // world_size
        expert_weights = _make_expert_weights(
            local_experts,
            hidden_dim,
            dtype,
            device,
            seed + 5000 * rank,
        )

        for tokens_per_rank in tokens_per_rank_list:
            total_tokens = world_size * tokens_per_rank
            gen_gate = torch.Generator(device=device).manual_seed(seed + 7)
            gate_w = (
                torch.randn(
                    hidden_dim,
                    num_experts,
                    generator=gen_gate,
                    device=device,
                    dtype=torch.float32,
                ).to(dtype)
                / math.sqrt(hidden_dim)
            )
            gate_bias = torch.linspace(
                0.6, -0.6, num_experts, device=device, dtype=torch.float32
            ).to(dtype)
            gen_x = torch.Generator(device=device).manual_seed(
                seed + 1000 * (rank + 1) + tokens_per_rank
            )
            x = torch.randn(
                tokens_per_rank,
                hidden_dim,
                generator=gen_x,
                device=device,
                dtype=torch.float32,
            ).to(dtype)
            logits = torch.matmul(x, gate_w) + gate_bias
            topk_idx, topk_weights = route_tokens(logits, top_k)
            flat_experts = topk_idx.flatten()
            flat_weights = topk_weights.flatten()
            flat_tokens = torch.arange(tokens_per_rank, device=device, dtype=torch.int64)
            flat_tokens = flat_tokens.repeat_interleave(top_k)

            gathered_experts = [torch.empty_like(flat_experts) for _ in range(world_size)]
            dist.all_gather(gathered_experts, flat_experts)
            global_ids = torch.cat(gathered_experts).to("cpu", torch.int64)
            pre_counts = torch.bincount(global_ids, minlength=num_experts).tolist()
            capacity = compute_capacity(
                total_tokens, top_k, num_experts, capacity_factor
            )
            keep_global, post_counts = apply_capacity(
                global_ids, capacity, num_experts=num_experts
            )
            local_len = tokens_per_rank * top_k
            keep_local = keep_global[rank * local_len : (rank + 1) * local_len].to(device)
            kept_global = int(keep_global.sum().item())
            dropped_fraction = 1.0 - float(kept_global) / float(global_ids.numel())

            token_kept = flat_tokens[keep_local]
            experts_kept = flat_experts[keep_local]
            weights_kept = flat_weights[keep_local]

            dest, local, order = build_destination_plan(experts_kept, local_experts)
            token_sorted = token_kept[order]
            weights_sorted = weights_kept[order].contiguous()
            dest_sorted = dest[order]
            local_sorted = local[order]

            send_counts = build_send_counts(
                dest_sorted, local_sorted, world_size, local_experts
            )
            send_splits = [sum(row) for row in send_counts]
            all_send_counts: list[Any] = [None] * world_size
            dist.all_gather_object(all_send_counts, send_counts)
            recv_splits, recv_local_experts_list = recv_expert_ids_and_splits(
                all_send_counts, rank, world_size, local_experts
            )
            total_rows = sum(send_splits)
            total_recv_rows = sum(recv_splits)
            if total_rows != token_sorted.numel():
                raise RuntimeError("send split accounting mismatch")

            send_buf = permute_rows(x, token_sorted).contiguous()
            recv_buf = torch.empty(
                (total_recv_rows, hidden_dim), dtype=dtype, device=device
            )
            expert_out = torch.empty_like(recv_buf)
            comb_recv = torch.empty_like(send_buf)
            out_tokens = torch.empty_like(x)

            recv_experts_tensor = torch.tensor(
                recv_local_experts_list, dtype=torch.int64, device=device
            )
            expert_rows = [
                torch.nonzero(recv_experts_tensor == local, as_tuple=False).flatten()
                for local in range(local_experts)
            ]

            def run_expert_compute() -> None:
                for local in range(local_experts):
                    rows = expert_rows[local]
                    if rows.numel() == 0:
                        continue
                    gathered = recv_buf.index_select(0, rows)
                    projected = F.linear(gathered, expert_weights[local])
                    expert_out.index_copy_(0, rows, projected)

            def run_dispatch_alltoall() -> None:
                dist.all_to_all_single(
                    recv_buf,
                    send_buf,
                    output_split_sizes=recv_splits,
                    input_split_sizes=send_splits,
                )

            def run_combine_alltoall() -> None:
                dist.all_to_all_single(
                    comb_recv,
                    expert_out,
                    output_split_sizes=send_splits,
                    input_split_sizes=recv_splits,
                )

            def run_dispatch_total() -> None:
                torch.index_select(x, 0, token_sorted, out=send_buf)
                dist.all_to_all_single(
                    recv_buf,
                    send_buf,
                    output_split_sizes=recv_splits,
                    input_split_sizes=send_splits,
                )

            def run_combine_total() -> None:
                dist.all_to_all_single(
                    comb_recv,
                    expert_out,
                    output_split_sizes=send_splits,
                    input_split_sizes=recv_splits,
                )
                out_tokens.zero_()
                weighted = comb_recv * weights_sorted.to(dtype).unsqueeze(-1)
                out_tokens.index_add_(0, token_sorted, weighted)

            def run_total_layer() -> None:
                torch.index_select(x, 0, token_sorted, out=send_buf)
                dist.all_to_all_single(
                    recv_buf,
                    send_buf,
                    output_split_sizes=recv_splits,
                    input_split_sizes=send_splits,
                )
                run_expert_compute()
                dist.all_to_all_single(
                    comb_recv,
                    expert_out,
                    output_split_sizes=send_splits,
                    input_split_sizes=recv_splits,
                )
                out_tokens.zero_()
                weighted = comb_recv * weights_sorted.to(dtype).unsqueeze(-1)
                out_tokens.index_add_(0, token_sorted, weighted)

            iters = base_iters if tokens_per_rank >= 8192 else max(base_iters, 20)
            if rank == 0:
                print(
                    f"[moe] experts={num_experts} tokens_per_rank={tokens_per_rank} "
                    f"capacity={capacity} kept_global={kept_global} "
                    f"dropped={dropped_fraction:.4f} iters={iters}",
                    flush=True,
                )

            warmup = warmup_iters
            # Warm all code paths and reduce allocator noise before timing.
            for _ in range(warmup):
                run_total_layer()
            dist.barrier()
            torch.cuda.synchronize(device)

            t_dispatch_comm = _timed_phase(
                run_dispatch_alltoall, warmup, iters, device, world_size
            )
            t_combine_comm = _timed_phase(
                run_combine_alltoall, warmup, iters, device, world_size
            )
            t_expert = _timed_phase(
                run_expert_compute, warmup, iters, device, world_size
            )
            t_dispatch_total = _timed_phase(
                run_dispatch_total, warmup, iters, device, world_size
            )
            t_combine_total = _timed_phase(
                run_combine_total, warmup, iters, device, world_size
            )
            t_total = _timed_phase(
                run_total_layer, warmup, iters, device, world_size
            )

            send_bytes = total_rows * hidden_dim * elem_size
            remote_send_rows = total_rows - send_splits[rank]
            remote_send_bytes = remote_send_rows * hidden_dim * elem_size
            recv_bytes = total_recv_rows * hidden_dim * elem_size
            remote_recv_rows = total_recv_rows - recv_splits[rank]
            remote_recv_bytes = remote_recv_rows * hidden_dim * elem_size

            dispatch_comm_s = t_dispatch_comm["max_ms"] / 1000.0
            combine_comm_s = t_combine_comm["max_ms"] / 1000.0
            total_s = t_total["max_ms"] / 1000.0
            remote_fraction = (
                float(remote_send_bytes) / float(send_bytes) if send_bytes > 0 else 0.0
            )

            record = {
                "world_size": int(world_size),
                "dtype": dtype_name,
                "hidden_dim": int(hidden_dim),
                "top_k": int(top_k),
                "capacity_factor": float(capacity_factor),
                "capacity_per_expert": int(capacity),
                "num_experts": int(num_experts),
                "local_experts": int(local_experts),
                "tokens_per_rank": int(tokens_per_rank),
                "total_tokens": int(total_tokens),
                "kept_assignments_global": int(kept_global),
                "total_assignments_global": int(global_ids.numel()),
                "dropped_fraction": float(dropped_fraction),
                "pre_capacity_expert_counts": [int(c) for c in pre_counts],
                "post_capacity_expert_counts": [int(c) for c in post_counts],
                "load_balance_factor_pre": load_balance_factor(pre_counts),
                "load_balance_factor_post": load_balance_factor(post_counts),
                "send_rows_per_rank": int(total_rows),
                "recv_rows_per_rank": int(total_recv_rows),
                "send_splits": [int(v) for v in send_splits],
                "recv_splits": [int(v) for v in recv_splits],
                "send_bytes_per_rank": int(send_bytes),
                "remote_send_bytes_per_rank": int(remote_send_bytes),
                "recv_bytes_per_rank": int(recv_bytes),
                "remote_recv_bytes_per_rank": int(remote_recv_bytes),
                "remote_fraction": remote_fraction,
                "iters": int(iters),
                "warmup_iters": int(warmup_iters),
                "dispatch_alltoall_ms": t_dispatch_comm["max_ms"],
                "dispatch_alltoall_mean_ms": t_dispatch_comm["mean_ms"],
                "dispatch_alltoall_per_rank_ms": t_dispatch_comm["per_rank_ms"],
                "combine_alltoall_ms": t_combine_comm["max_ms"],
                "combine_alltoall_mean_ms": t_combine_comm["mean_ms"],
                "combine_alltoall_per_rank_ms": t_combine_comm["per_rank_ms"],
                "expert_compute_ms": t_expert["max_ms"],
                "expert_compute_mean_ms": t_expert["mean_ms"],
                "dispatch_total_ms": t_dispatch_total["max_ms"],
                "combine_total_ms": t_combine_total["max_ms"],
                "total_layer_ms": t_total["max_ms"],
                "total_layer_mean_ms": t_total["mean_ms"],
                "dispatch_payload_gbps": (
                    float(send_bytes) / dispatch_comm_s / GB if dispatch_comm_s > 0 else 0.0
                ),
                "dispatch_link_gbps": (
                    float(remote_send_bytes) / dispatch_comm_s / GB
                    if dispatch_comm_s > 0
                    else 0.0
                ),
                "combine_payload_gbps": (
                    float(recv_bytes) / combine_comm_s / GB if combine_comm_s > 0 else 0.0
                ),
                "combine_link_gbps": (
                    float(remote_recv_bytes) / combine_comm_s / GB
                    if combine_comm_s > 0
                    else 0.0
                ),
                "token_throughput_per_s": (
                    float(total_tokens) / total_s if total_s > 0 else 0.0
                ),
                "assignment_throughput_per_s": (
                    float(kept_global) / total_s if total_s > 0 else 0.0
                ),
            }
            if rank == 0:
                records.append(record)
                print(
                    f"  dispatch_comm_ms={record['dispatch_alltoall_ms']:.3f} "
                    f"combine_comm_ms={record['combine_alltoall_ms']:.3f} "
                    f"expert_ms={record['expert_compute_ms']:.3f} "
                    f"total_ms={record['total_layer_ms']:.3f} "
                    f"tokens/s={record['token_throughput_per_s']:.0f} "
                    f"dispatch_link={record['dispatch_link_gbps']:.2f} GB/s",
                    flush=True,
                )

            # Release per-config buffers before the next configuration.
            del (
                x,
                gate_w,
                gate_bias,
                topk_idx,
                topk_weights,
                flat_experts,
                flat_weights,
                flat_tokens,
                gathered_experts,
                global_ids,
                keep_global,
                keep_local,
                token_kept,
                experts_kept,
                weights_kept,
                dest,
                local,
                order,
                token_sorted,
                weights_sorted,
                dest_sorted,
                local_sorted,
                send_buf,
                recv_buf,
                expert_out,
                comb_recv,
                out_tokens,
                recv_experts_tensor,
                expert_rows,
            )
            torch.cuda.empty_cache()
        del expert_weights
        torch.cuda.empty_cache()
    return records
