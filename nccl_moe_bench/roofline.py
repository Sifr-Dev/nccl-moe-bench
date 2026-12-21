"""Roofline and interconnect accounting helpers.

All bandwidth values are decimal GB/s (1e9 bytes/s). Message sizes in result
records are MiB (1024 * 1024 bytes), unless a field name says otherwise.

Collective bus bandwidth accounting follows the standard ring algorithm
convention used by NCCL tests:

* AllReduce: each rank sends 2 * S * (P - 1) / P bytes
* AllGather: each rank sends S * (P - 1) / P bytes
* ReduceScatter: each rank sends S * (P - 1) / P bytes

where S is the payload size in bytes per rank and P is the world size.
"""

from __future__ import annotations

MIB = 1024 * 1024
GB = 1_000_000_000

PCI_GEN_GT_PER_S = {
    1: 2.5,
    2: 5.0,
    3: 8.0,
    4: 16.0,
    5: 32.0,
    6: 64.0,
}

PCI_ENCODING = {
    1: 8.0 / 10.0,
    2: 8.0 / 10.0,
    3: 128.0 / 130.0,
    4: 128.0 / 130.0,
    5: 128.0 / 130.0,
    6: 128.0 / 130.0,
}

def bytes_to_gbps(num_bytes: float, seconds: float) -> float:
    """Convert a byte count and duration to decimal GB/s."""
    if seconds <= 0:
        raise ValueError("seconds must be positive")
    return float(num_bytes) / float(seconds) / GB


def algbw_gbps(payload_bytes: float, seconds: float) -> float:
    """Algorithm bandwidth: payload bytes per rank divided by elapsed time."""
    return bytes_to_gbps(payload_bytes, seconds)


def bus_bytes_per_rank(op: str, payload_bytes: float, world_size: int) -> float:
    """Bytes sent per rank under ring collective accounting."""
    if world_size < 1:
        raise ValueError("world_size must be >= 1")
    if payload_bytes < 0:
        raise ValueError("payload_bytes must be >= 0")
    factor = (world_size - 1) / world_size
    if op == "all_reduce":
        return 2.0 * payload_bytes * factor
    if op in ("all_gather", "reduce_scatter"):
        return payload_bytes * factor
    raise ValueError(f"unknown collective op: {op!r}")


def busbw_gbps(op: str, payload_bytes: float, world_size: int, seconds: float) -> float:
    """Per-rank link bus bandwidth under ring collective accounting."""
    return bytes_to_gbps(bus_bytes_per_rank(op, payload_bytes, world_size), seconds)


def pct_of_peak(achieved_gbps: float, peak_gbps: float) -> float:
    """Achieved bandwidth as a percentage of a theoretical peak."""
    if peak_gbps <= 0:
        raise ValueError("peak_gbps must be positive")
    return 100.0 * float(achieved_gbps) / float(peak_gbps)


def overlap_efficiency(compute_seconds: float, comm_seconds: float, overlapped_seconds: float) -> float:
    """Fraction of the avoidable serial time removed by overlap.

    Formula: (compute + comm - overlapped) / max(compute, comm).
    A value of 1.0 means the overlapped run took max(compute, comm) seconds
    (perfect overlap). A value of 0.0 means no time was saved. Small negative
    values are possible if overlapping adds contention and are reported as is.
    """
    if compute_seconds < 0 or comm_seconds < 0 or overlapped_seconds < 0:
        raise ValueError("times must be non-negative")
    denom = max(compute_seconds, comm_seconds)
    if denom == 0:
        raise ValueError("max(compute, comm) must be positive")
    return (compute_seconds + comm_seconds - overlapped_seconds) / denom


def pcie_peak_gbps(generation: int, lanes: int) -> float:
    """Theoretical one-way PCIe bandwidth in decimal GB/s."""
    if generation not in PCI_GEN_GT_PER_S:
        raise ValueError(f"unsupported PCIe generation: {generation}")
    if lanes <= 0:
        raise ValueError("lanes must be positive")
    gt = PCI_GEN_GT_PER_S[generation]
    encoding = PCI_ENCODING[generation]
    return gt * lanes * encoding / 8.0


def gpu_memory_peak_gbps(memory_clock_khz: float, bus_width_bits: int) -> float:
    """Theoretical device memory bandwidth from clock and bus width.

    memory_clock_khz is the memory clock as reported by torch / nvidia-smi.
    GDDR6 transfers on both clock edges, hence the factor of 2.
    """
    if memory_clock_khz <= 0 or bus_width_bits <= 0:
        raise ValueError("clock and bus width must be positive")
    return memory_clock_khz * 1e3 * 2.0 * bus_width_bits / 8.0 / GB


def load_balance_factor(counts: list[int] | tuple[int, ...]) -> float:
    """max / mean of per-expert token counts. Returns 0.0 for empty traffic."""
    if not counts:
        return 0.0
    total = sum(counts)
    if total == 0:
        return 0.0
    mean = total / len(counts)
    return max(counts) / mean


def peak_assumptions() -> dict:
    """Documented hardware ceilings used for utilization percentages."""
    t4_one_way = pcie_peak_gbps(3, 16)
    return {
        "t4_pcie_gen3_x16": {
            "one_way_gbps": t4_one_way,
            "bidirectional_gbps": 2.0 * t4_one_way,
            "formula": "8.0 GT/s * 16 lanes * (128/130) / 8",
            "note": (
                "Tesla T4 is PCIe Gen3 x16. Collective bus bandwidth counts "
                "bytes sent per rank, which is one direction, so it is "
                "compared against the one-way ceiling."
            ),
        },
        "rtx4060_laptop_gddr6": {
            "one_way_gbps": gpu_memory_peak_gbps(8_001_000, 128),
            "formula": "8.001 GHz memory clock * 2 (DDR) * 128 bits / 8",
            "note": (
                "RTX 4060 Laptop GPU: 128-bit GDDR6 at 8.001 GHz memory clock "
                "(16 Gbps effective), 256.03 GB/s theoretical device memory "
                "bandwidth. Single-GPU overlap uses on-device and pinned host "
                "transfers, so the device memory ceiling applies to D2D and "
                "the PCIe Gen4 x8 ceiling applies to pinned H2D."
            ),
        },
        "rtx4060_laptop_pcie_gen4_x8": {
            "one_way_gbps": pcie_peak_gbps(4, 8),
            "bidirectional_gbps": 2.0 * pcie_peak_gbps(4, 8),
            "formula": "16.0 GT/s * 8 lanes * (128/130) / 8",
            "note": "Measured link on the test laptop: PCIe Gen4 x8.",
        },
    }
