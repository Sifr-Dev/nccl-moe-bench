import torch

from nccl_moe_bench.routing import (
    apply_capacity,
    build_destination_plan,
    build_send_counts,
    compute_capacity,
    permute_rows,
    recv_expert_ids_and_splits,
    route_tokens,
    weighted_index_add,
)


def test_compute_capacity():
    assert compute_capacity(8, 2, 4, 1.0) == 4
    assert compute_capacity(8, 2, 4, 1.25) == 5
    assert compute_capacity(1, 1, 8, 0.1) == 1
    for bad in [(0, 1, 1, 1.0), (1, 0, 1, 1.0), (1, 1, 0, 1.0), (1, 1, 1, 0.0)]:
        try:
            compute_capacity(*bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad}")


def test_route_tokens():
    logits = torch.tensor([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
    indices, weights = route_tokens(logits, top_k=2)
    assert indices.shape == (2, 2)
    assert weights.shape == (2, 2)
    assert indices[0, 0].item() == 0
    assert indices[1, 0].item() == 1
    assert torch.allclose(weights.sum(dim=-1), torch.tensor([1.0, 1.0]).to(weights.dtype) * weights.sum(dim=-1))
    # weights are probabilities in (0, 1)
    assert torch.all(weights > 0)
    assert torch.all(weights <= 1)


def test_route_tokens_validation():
    for logits, k in [(torch.zeros(3), 1), (torch.zeros(3, 2), 0), (torch.zeros(3, 2), 3)]:
        try:
            route_tokens(logits, k)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


def test_apply_capacity_keeps_first_assignments():
    expert_ids = torch.tensor([1, 0, 1, 1, 0, 1])
    keep, counts = apply_capacity(expert_ids, capacity=2, num_experts=3)
    assert keep.tolist() == [True, True, True, False, True, False]
    assert counts == [2, 2, 0]


def test_apply_capacity_zero_capacity():
    keep, counts = apply_capacity(torch.tensor([0, 1]), capacity=0, num_experts=2)
    assert keep.tolist() == [False, False]
    assert counts == [0, 0]


def test_destination_plan_and_send_counts():
    # 4 global experts on 2 ranks -> local_experts_per_rank = 2
    expert_ids = torch.tensor([0, 1, 2, 3, 2, 0])
    dest, local, order = build_destination_plan(expert_ids, local_experts_per_rank=2)
    assert dest.tolist() == [0, 0, 1, 1, 1, 0]
    assert local.tolist() == [0, 1, 0, 1, 0, 0]
    # stable sort groups by destination and local expert
    assert order.tolist() == [0, 5, 1, 2, 4, 3]
    counts = build_send_counts(dest, local, world_size=2, local_experts_per_rank=2)
    assert counts == [[2, 1], [2, 1]]


def test_recv_splits_reconstruct_incoming_rows():
    # src0 sends to dst0: [1, 0], to dst1: [2, 1]
    # src1 sends to dst0: [0, 2], to dst1: [1, 1]
    all_counts = [
        [[1, 0], [2, 1]],
        [[0, 2], [1, 1]],
    ]
    splits, experts = recv_expert_ids_and_splits(all_counts, rank=0, world_size=2, local_experts_per_rank=2)
    assert splits == [1, 2]
    assert experts == [0, 1, 1]
    splits1, experts1 = recv_expert_ids_and_splits(all_counts, rank=1, world_size=2, local_experts_per_rank=2)
    assert splits1 == [3, 2]
    assert experts1 == [0, 0, 1, 0, 1]
    assert sum(splits) == len(experts)
    assert sum(splits1) == len(experts1)


def test_permute_and_weighted_index_add():
    tokens = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    rows = permute_rows(tokens, torch.tensor([5, 0, 2]))
    assert rows.tolist() == [[10.0, 11.0], [0.0, 1.0], [4.0, 5.0]]

    assign_rows = torch.tensor([[1.0, 2.0], [3.0, 4.0], [10.0, 20.0]])
    out = weighted_index_add(
        assign_rows,
        row_indices=torch.tensor([0, 0, 2]),
        row_weights=torch.tensor([0.5, 0.5, 2.0]),
        num_tokens=4,
    )
    assert out[0].tolist() == [2.0, 3.0]
    assert out[1].tolist() == [0.0, 0.0]
    assert out[2].tolist() == [20.0, 40.0]
    assert out[3].tolist() == [0.0, 0.0]


def test_weighted_index_add_shape_validation():
    try:
        weighted_index_add(
            torch.zeros(2, 2),
            torch.tensor([0]),
            torch.tensor([1.0, 2.0]),
            num_tokens=2,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
