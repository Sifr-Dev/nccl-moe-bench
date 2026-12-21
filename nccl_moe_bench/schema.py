"""Result schema validation shared by tests and the run entrypoint."""

from __future__ import annotations

import math
from typing import Any

SCHEMA_VERSION = 1

ENV_KEYS = (
    "hostname",
    "platform",
    "python_version",
    "cpu_count",
    "torch_version",
    "torch_cuda_version",
    "cuda_available",
    "device_count",
    "devices",
)

COLLECTIVE_RECORD_KEYS = (
    "op",
    "dtype",
    "size_mb",
    "payload_bytes_per_rank",
    "bus_bytes_per_rank",
    "world_size",
    "iters",
    "time_ms",
    "mean_ms",
    "algbw_gbps",
    "busbw_gbps",
    "peak_gbps",
    "pct_peak",
)

MOE_RECORD_KEYS = (
    "world_size",
    "dtype",
    "hidden_dim",
    "top_k",
    "capacity_factor",
    "capacity_per_expert",
    "num_experts",
    "local_experts",
    "tokens_per_rank",
    "total_tokens",
    "kept_assignments_global",
    "total_assignments_global",
    "dropped_fraction",
    "post_capacity_expert_counts",
    "load_balance_factor_pre",
    "load_balance_factor_post",
    "send_rows_per_rank",
    "recv_rows_per_rank",
    "send_splits",
    "recv_splits",
    "dispatch_alltoall_ms",
    "combine_alltoall_ms",
    "expert_compute_ms",
    "total_layer_ms",
    "dispatch_payload_gbps",
    "dispatch_link_gbps",
    "combine_payload_gbps",
    "combine_link_gbps",
    "token_throughput_per_s",
)

OVERLAP_EXPERIMENT_KEYS = (
    "name",
    "comm_bytes",
    "compute_ms",
    "comm_ms",
    "serial_ms",
    "overlapped_ms",
    "time_saved_ms",
    "overlap_efficiency",
    "speedup_vs_serial",
    "comm_achieved_gbps",
    "comm_peak_gbps",
    "comm_pct_peak",
)


class SchemaError(ValueError):
    """Raised when a results document does not match the expected schema."""


def _require_keys(obj: dict[str, Any], keys: tuple[str, ...], where: str) -> None:
    if not isinstance(obj, dict):
        raise SchemaError(f"{where} must be a dict")
    missing = [key for key in keys if key not in obj]
    if missing:
        raise SchemaError(f"{where} missing keys: {', '.join(missing)}")


def _check_finite(value: Any, where: str) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SchemaError(f"non-finite number at {where}: {value!r}")
    elif isinstance(value, dict):
        for key, child in value.items():
            _check_finite(child, f"{where}.{key}")
    elif isinstance(value, (list, tuple)):
        for idx, child in enumerate(value):
            _check_finite(child, f"{where}[{idx}]")


def _validate_env(env: dict[str, Any]) -> None:
    _require_keys(env, ENV_KEYS, "env")
    if not env["devices"]:
        raise SchemaError("env.devices must not be empty")
    for idx, device in enumerate(env["devices"]):
        _require_keys(
            device,
            ("index", "name", "capability", "total_memory_bytes"),
            f"env.devices[{idx}]",
        )


def validate_results(data: dict[str, Any], kind: str | None = None) -> None:
    """Validate a local or Kaggle results dictionary."""
    if not isinstance(data, dict):
        raise SchemaError("results must be a dict")
    _require_keys(
        data,
        ("schema_version", "mode", "created_utc", "env", "peak_assumptions"),
        "results",
    )
    if data["schema_version"] != SCHEMA_VERSION:
        raise SchemaError(f"unsupported schema_version: {data['schema_version']}")
    mode = data["mode"]
    if kind is not None and mode != kind:
        raise SchemaError(f"expected mode {kind!r}, got {mode!r}")
    _validate_env(data["env"])
    _check_finite(data, "results")

    if mode == "local_single_gpu":
        _require_keys(data, ("memory", "overlap", "triton"), "results")
        _require_keys(
            data["memory"],
            ("size_mb", "time_ms", "copy_rw_gbps", "peak_gbps", "pct_peak_rw"),
            "memory",
        )
        overlap = data["overlap"]
        _require_keys(overlap, ("config", "compute_only_ms", "d2d", "pinned_h2d"), "overlap")
        for key in ("d2d", "pinned_h2d"):
            _require_keys(overlap[key], OVERLAP_EXPERIMENT_KEYS, f"overlap.{key}")
            if overlap[key]["overlapped_ms"] <= 0:
                raise SchemaError(f"overlap.{key}.overlapped_ms must be positive")
        if overlap["compute_only_ms"] <= 0:
            raise SchemaError("overlap.compute_only_ms must be positive")
        triton = data["triton"]
        if not isinstance(triton, dict) or "available" not in triton:
            raise SchemaError("triton section must contain 'available'")
        if triton["available"]:
            _require_keys(
                triton,
                ("kernel", "n_elements", "max_abs_diff", "correctness_ok", "time_ms", "effective_gbps"),
                "triton",
            )
    elif mode == "kaggle_2x_t4":
        _require_keys(
            data,
            ("collectives", "moe", "metadata"),
            "results",
        )
        if not data["collectives"]:
            raise SchemaError("collectives must not be empty")
        for idx, record in enumerate(data["collectives"]):
            _require_keys(record, COLLECTIVE_RECORD_KEYS, f"collectives[{idx}]")
            if record["time_ms"] <= 0:
                raise SchemaError(f"collectives[{idx}].time_ms must be positive")
            if record["world_size"] < 2:
                raise SchemaError("collectives must run with world_size >= 2")
        if not data["moe"]:
            raise SchemaError("moe must not be empty")
        for idx, record in enumerate(data["moe"]):
            _require_keys(record, MOE_RECORD_KEYS, f"moe[{idx}]")
            if record["total_layer_ms"] <= 0:
                raise SchemaError(f"moe[{idx}].total_layer_ms must be positive")
            if record["world_size"] < 2:
                raise SchemaError("moe must run with world_size >= 2")
    else:
        raise SchemaError(f"unknown mode: {mode!r}")
