import math

import pytest

from nccl_moe_bench.roofline import (
    bus_bytes_per_rank,
    busbw_gbps,
    bytes_to_gbps,
    gpu_memory_peak_gbps,
    load_balance_factor,
    overlap_efficiency,
    pct_of_peak,
    pcie_peak_gbps,
    peak_assumptions,
)


def test_pcie_peak_values():
    # PCIe Gen3 x16: 8.0 GT/s * 16 * 128/130 / 8 = 15.753846...
    gen3 = pcie_peak_gbps(3, 16)
    assert math.isclose(gen3, 15.753846153846155, rel_tol=1e-12)
    gen4x8 = pcie_peak_gbps(4, 8)
    assert math.isclose(gen4x8, gen3, rel_tol=1e-12)
    gen5x16 = pcie_peak_gbps(5, 16)
    assert math.isclose(gen5x16, 63.01538461538462, rel_tol=1e-12)


def test_pcie_peak_rejects_bad_args():
    with pytest.raises(ValueError):
        pcie_peak_gbps(0, 16)
    with pytest.raises(ValueError):
        pcie_peak_gbps(4, 0)


def test_gpu_memory_peak_rtx4060():
    # 8001 MHz * 2 * 128 bits / 8 = 256.032 GB/s
    peak = gpu_memory_peak_gbps(8_001_000, 128)
    assert math.isclose(peak, 256.032, rel_tol=1e-12)
    with pytest.raises(ValueError):
        gpu_memory_peak_gbps(0, 128)
    with pytest.raises(ValueError):
        gpu_memory_peak_gbps(1_000_000, 0)


def test_bus_bytes_ring_accounting():
    payload = 16 * 1024 * 1024
    assert bus_bytes_per_rank("all_reduce", payload, 2) == payload
    assert bus_bytes_per_rank("all_gather", payload, 2) == payload / 2
    assert bus_bytes_per_rank("reduce_scatter", payload, 2) == payload / 2
    # world_size 4
    assert bus_bytes_per_rank("all_reduce", payload, 4) == 1.5 * payload
    assert bus_bytes_per_rank("all_gather", payload, 4) == 0.75 * payload
    with pytest.raises(ValueError):
        bus_bytes_per_rank("unknown", payload, 2)
    with pytest.raises(ValueError):
        bus_bytes_per_rank("all_reduce", payload, 0)
    with pytest.raises(ValueError):
        bus_bytes_per_rank("all_reduce", -1, 2)


def test_bandwidth_math():
    assert math.isclose(bytes_to_gbps(1_000_000_000, 1.0), 1.0)
    assert math.isclose(bytes_to_gbps(250_000_000, 0.5), 0.5)
    with pytest.raises(ValueError):
        bytes_to_gbps(1.0, 0.0)
    payload = 1024 * 1024
    seconds = 0.001
    assert math.isclose(busbw_gbps("all_reduce", payload, 2, seconds), payload / seconds / 1e9)
    assert math.isclose(pct_of_peak(8.0, 16.0), 50.0)
    with pytest.raises(ValueError):
        pct_of_peak(8.0, 0.0)


def test_overlap_efficiency():
    assert math.isclose(overlap_efficiency(6.0, 6.0, 6.0), 1.0)
    assert math.isclose(overlap_efficiency(4.0, 6.0, 6.0), 4.0 / 6.0)
    assert math.isclose(overlap_efficiency(4.0, 6.0, 10.0), 0.0)
    assert math.isclose(overlap_efficiency(4.0, 6.0, 12.0), -2.0 / 6.0)
    with pytest.raises(ValueError):
        overlap_efficiency(0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        overlap_efficiency(-1.0, 1.0, 1.0)


def test_load_balance_factor():
    assert load_balance_factor([1, 1, 1, 1]) == 1.0
    assert load_balance_factor([4, 0]) == 2.0
    assert load_balance_factor([]) == 0.0
    assert load_balance_factor([0, 0]) == 0.0


def test_peak_assumptions_documented():
    assumptions = peak_assumptions()
    assert "t4_pcie_gen3_x16" in assumptions
    assert "rtx4060_laptop_gddr6" in assumptions
    assert math.isclose(
        assumptions["t4_pcie_gen3_x16"]["one_way_gbps"],
        pcie_peak_gbps(3, 16),
        rel_tol=1e-12,
    )
    assert math.isclose(
        assumptions["rtx4060_laptop_gddr6"]["one_way_gbps"],
        256.032,
        rel_tol=1e-12,
    )
