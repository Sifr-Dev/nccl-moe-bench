import copy

import pytest

from nccl_moe_bench.schema import (
    COLLECTIVE_RECORD_KEYS,
    MOE_RECORD_KEYS,
    OVERLAP_EXPERIMENT_KEYS,
    SCHEMA_VERSION,
    SchemaError,
    validate_results,
)


def _env():
    return {
        "hostname": "test",
        "platform": "linux",
        "python_version": "3.12.0",
        "cpu_count": 16,
        "torch_version": "2.16.0",
        "torch_cuda_version": "13.2",
        "cuda_available": True,
        "device_count": 1,
        "devices": [
            {
                "index": 0,
                "name": "Test GPU",
                "capability": "8.9",
                "total_memory_bytes": 8589934592,
            }
        ],
    }


def _overlap(name):
    record = {
        "name": name,
        "comm_bytes": 1_000_000,
        "compute_ms": 2.0,
        "comm_ms": 2.0,
        "serial_ms": 4.0,
        "overlapped_ms": 3.0,
        "time_saved_ms": 1.0,
        "overlap_efficiency": 0.5,
        "speedup_vs_serial": 4.0 / 3.0,
        "comm_achieved_gbps": 0.5,
        "comm_peak_gbps": 1.0,
        "comm_pct_peak": 50.0,
    }
    assert set(OVERLAP_EXPERIMENT_KEYS) <= set(record)
    return record


def _local_results():
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "local_single_gpu",
        "created_utc": "2026-01-01T00:00:00Z",
        "env": _env(),
        "peak_assumptions": {"note": "test"},
        "memory": {
            "size_mb": 256.0,
            "time_ms": 1.0,
            "copy_rw_gbps": 200.0,
            "peak_gbps": 256.0,
            "pct_peak_rw": 78.1,
        },
        "overlap": {
            "config": {},
            "compute_only_ms": 2.0,
            "d2d": _overlap("d2d"),
            "pinned_h2d": _overlap("pinned_h2d"),
        },
        "triton": {
            "available": True,
            "kernel": "silu_mul",
            "n_elements": 1024,
            "max_abs_diff": 0.001,
            "correctness_ok": True,
            "time_ms": 0.1,
            "effective_gbps": 200.0,
        },
    }


def _collective():
    return {
        "op": "all_reduce",
        "dtype": "float16",
        "size_mb": 16.0,
        "payload_bytes_per_rank": 16 * 1024 * 1024,
        "bus_bytes_per_rank": 16 * 1024 * 1024,
        "world_size": 2,
        "iters": 10,
        "time_ms": 1.2,
        "mean_ms": 1.2,
        "algbw_gbps": 13.98,
        "busbw_gbps": 13.98,
        "peak_gbps": 15.75,
        "pct_peak": 88.8,
    }


def _moe():
    return {
        "world_size": 2,
        "dtype": "float16",
        "hidden_dim": 2048,
        "top_k": 2,
        "capacity_factor": 1.25,
        "capacity_per_expert": 1024,
        "num_experts": 8,
        "local_experts": 4,
        "tokens_per_rank": 1024,
        "total_tokens": 2048,
        "kept_assignments_global": 3900,
        "total_assignments_global": 4096,
        "dropped_fraction": 0.0479,
        "post_capacity_expert_counts": [512] * 8,
        "load_balance_factor_pre": 1.05,
        "load_balance_factor_post": 1.0,
        "send_rows_per_rank": 1900,
        "recv_rows_per_rank": 1900,
        "send_splits": [950, 950],
        "recv_splits": [950, 950],
        "dispatch_alltoall_ms": 0.1,
        "combine_alltoall_ms": 0.1,
        "expert_compute_ms": 0.5,
        "total_layer_ms": 0.7,
        "dispatch_payload_gbps": 30.0,
        "dispatch_link_gbps": 15.0,
        "combine_payload_gbps": 30.0,
        "combine_link_gbps": 15.0,
        "token_throughput_per_s": 3000000.0,
    }


def _kaggle_results():
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "kaggle_2x_t4",
        "created_utc": "2026-01-01T00:00:00Z",
        "env": _env(),
        "peak_assumptions": {"note": "test"},
        "metadata": {"world_size": 2},
        "collectives": [_collective()],
        "moe": [_moe()],
    }


def test_validate_local_results():
    data = _local_results()
    validate_results(data, "local_single_gpu")
    assert set(_collective()) == set(COLLECTIVE_RECORD_KEYS)


def test_validate_kaggle_results():
    data = _kaggle_results()
    validate_results(data, "kaggle_2x_t4")
    assert set(_moe()) == set(MOE_RECORD_KEYS)


def test_local_results_reject_missing_keys():
    data = _local_results()
    del data["overlap"]["d2d"]["overlap_efficiency"]
    with pytest.raises(SchemaError):
        validate_results(data)


def test_kaggle_requires_world_size_two():
    data = _kaggle_results()
    data["collectives"][0]["world_size"] = 1
    with pytest.raises(SchemaError):
        validate_results(data)


def test_reject_non_finite_numbers():
    data = _local_results()
    data["memory"]["copy_rw_gbps"] = float("nan")
    with pytest.raises(SchemaError):
        validate_results(data)
    data2 = _local_results()
    data2["memory"]["copy_rw_gbps"] = float("inf")
    with pytest.raises(SchemaError):
        validate_results(data2)


def test_reject_wrong_mode_and_version():
    data = _local_results()
    bad = copy.deepcopy(data)
    bad["mode"] = "kaggle_2x_t4"
    with pytest.raises(SchemaError):
        validate_results(bad)
    bad2 = copy.deepcopy(data)
    bad2["schema_version"] = 999
    with pytest.raises(SchemaError):
        validate_results(bad2)
