"""MoE top-k routing, capacity control, and token permutation helpers.

These helpers are pure PyTorch (CPU or CUDA) so the same code path is covered
by CPU unit tests and by the distributed 2x T4 benchmark.
"""

from __future__ import annotations

import math

import torch


def compute_capacity(
    total_tokens: int,
    top_k: int,
    num_experts: int,
    capacity_factor: float,
) -> int:
    """Global per-expert capacity for a batch.

    capacity = ceil(capacity_factor * total_tokens * top_k / num_experts),
    matching the usual sparse MoE capacity formula. The capacity applies to
    the total number of token-expert assignments across all ranks.
    """
    if total_tokens <= 0 or top_k <= 0 or num_experts <= 0:
        raise ValueError("total_tokens, top_k and num_experts must be positive")
    if capacity_factor <= 0:
        raise ValueError("capacity_factor must be positive")
    return max(1, math.ceil(capacity_factor * total_tokens * top_k / num_experts))


def route_tokens(logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k routing over expert logits.

    Args:
        logits: float tensor of shape [num_tokens, num_experts].
        top_k: number of experts per token.

    Returns:
        (expert_indices, gate_weights), both of shape [num_tokens, top_k].
        Gate weights are softmax probabilities over all experts, selected at
        the top-k positions. They are not renormalized.
    """
    if logits.ndim != 2:
        raise ValueError("logits must have shape [num_tokens, num_experts]")
    num_experts = logits.shape[1]
    if top_k < 1 or top_k > num_experts:
        raise ValueError("top_k must satisfy 1 <= top_k <= num_experts")
    probs = torch.softmax(logits.float(), dim=-1)
    weights, indices = torch.topk(probs, k=top_k, dim=-1)
    return indices.to(torch.int64), weights


def apply_capacity(
    expert_ids: torch.Tensor,
    capacity: int,
    num_experts: int | None = None,
) -> tuple[torch.Tensor, list[int]]:
    """Apply per-expert capacity by keeping the first `capacity` assignments.

    Assignments are assumed to be in deterministic global order (rank-major,
    then token-major, then top-k slot). Each expert keeps at most `capacity`
    occurrences and later occurrences are marked as dropped.

    Returns:
        (keep_mask, kept_counts_per_expert)
    """
    if expert_ids.ndim != 1:
        raise ValueError("expert_ids must be 1D")
    if capacity < 0:
        raise ValueError("capacity must be non-negative")
    if num_experts is None:
        if expert_ids.numel() == 0:
            num_experts = 0
        else:
            num_experts = int(expert_ids.max().item()) + 1

    device = expert_ids.device
    ids_cpu = expert_ids.detach().to("cpu", dtype=torch.int64)
    keep_cpu = torch.zeros(ids_cpu.shape[0], dtype=torch.bool)
    counts = [0] * num_experts
    for expert in range(num_experts):
        positions = torch.nonzero(ids_cpu == expert, as_tuple=False).flatten()
        if positions.numel() == 0:
            continue
        take = min(capacity, int(positions.numel()))
        keep_cpu[positions[:take]] = True
        counts[expert] = take
    return keep_cpu.to(device), counts


def build_destination_plan(
    expert_ids: torch.Tensor,
    local_experts_per_rank: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map global expert ids to destination rank and local expert slot.

    Returns:
        (dest_rank, local_expert_id, sort_order)
        sort_order groups assignments by (dest_rank, local_expert_id) using a
        stable sort so all-to-all splits are contiguous.
    """
    if local_experts_per_rank <= 0:
        raise ValueError("local_experts_per_rank must be positive")
    dest = torch.div(expert_ids, local_experts_per_rank, rounding_mode="floor")
    local = torch.remainder(expert_ids, local_experts_per_rank)
    key = dest * local_experts_per_rank + local
    order = torch.argsort(key, stable=True)
    return dest, local, order


def build_send_counts(
    dest_ids: torch.Tensor,
    local_expert_ids: torch.Tensor,
    world_size: int,
    local_experts_per_rank: int,
) -> list[list[int]]:
    """Count assignments from this rank to each (destination, local expert).

    Returns a [world_size][local_experts_per_rank] nested list of Python ints.
    """
    if world_size <= 0 or local_experts_per_rank <= 0:
        raise ValueError("world_size and local_experts_per_rank must be positive")
    buckets = world_size * local_experts_per_rank
    if dest_ids.numel() == 0:
        return [[0] * local_experts_per_rank for _ in range(world_size)]
    key = (dest_ids.to("cpu", torch.int64) * local_experts_per_rank
           + local_expert_ids.to("cpu", torch.int64))
    counts = torch.bincount(key, minlength=buckets)
    return [
        [int(counts[dst * local_experts_per_rank + local].item())
         for local in range(local_experts_per_rank)]
        for dst in range(world_size)
    ]


def recv_expert_ids_and_splits(
    all_send_counts: list[list[list[int]]],
    rank: int,
    world_size: int,
    local_experts_per_rank: int,
) -> tuple[list[int], list[int]]:
    """Reconstruct local expert ids and split sizes for this rank's recv buffer.

    Args:
        all_send_counts: [world_size][world_size][local_experts_per_rank],
            where all_send_counts[src][dst][local] is the count sent by src to
            dst's local expert slot.
        rank: destination rank whose incoming buffer is being described.

    Returns:
        (recv_splits, recv_local_expert_ids), where recv_splits is indexed by
        source rank and recv_local_expert_ids has one entry per received row,
        matching the concatenation order of NCCL all_to_all_single output.
    """
    if rank < 0 or rank >= world_size:
        raise ValueError("rank out of range")
    recv_splits: list[int] = []
    recv_local_experts: list[int] = []
    for src in range(world_size):
        src_counts = all_send_counts[src][rank]
        if len(src_counts) != local_experts_per_rank:
            raise ValueError("send counts shape mismatch")
        total = 0
        for local, count in enumerate(src_counts):
            total += count
            recv_local_experts.extend([local] * count)
        recv_splits.append(total)
    return recv_splits, recv_local_experts


def permute_rows(tokens, row_indices):
    """Gather rows of tokens in the given order."""
    if tokens.ndim != 2:
        raise ValueError("tokens must have shape [num_tokens, hidden_dim]")
    if row_indices.ndim != 1:
        raise ValueError("row_indices must be 1D")
    return tokens.index_select(0, row_indices)


def weighted_index_add(
    rows: torch.Tensor,
    row_indices: torch.Tensor,
    row_weights: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """Combine assignment rows back to token order with gate weights.

    Duplicate row_indices are summed, which is the standard combine step for
    top-k > 1 routing.
    """
    if rows.ndim != 2:
        raise ValueError("rows must have shape [num_assignments, hidden_dim]")
    if row_indices.ndim != 1 or row_weights.ndim != 1:
        raise ValueError("row_indices and row_weights must be 1D")
    if not (rows.shape[0] == row_indices.shape[0] == row_weights.shape[0]):
        raise ValueError("rows, row_indices and row_weights must have matching length")
    out = torch.zeros(
        (num_tokens, rows.shape[1]), dtype=rows.dtype, device=rows.device
    )
    weighted = rows * row_weights.to(rows.dtype).unsqueeze(-1)
    out.index_add_(0, row_indices.to(torch.int64), weighted)
    return out
