"""Environment and hardware metadata collection."""

from __future__ import annotations

import os
import platform
import socket
import subprocess
from typing import Any

import torch

from .roofline import gpu_memory_peak_gbps


def _run_nvidia_smi(query: str) -> list[str] | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _as_int(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(float(value))
    except ValueError:
        return None


def _nccl_version() -> str | None:
    try:
        version = torch.cuda.nccl.version()
    except Exception:
        return None
    if isinstance(version, tuple):
        return ".".join(str(part) for part in version)
    return str(version)


def collect_env(gpu_indices: list[int] | None = None) -> dict[str, Any]:
    """Collect software, driver, and per-GPU metadata for a results file."""
    cuda_available = bool(torch.cuda.is_available())
    device_count = int(torch.cuda.device_count()) if cuda_available else 0
    if gpu_indices is None:
        gpu_indices = list(range(device_count))

    driver_versions = _run_nvidia_smi("driver_version") or []
    pcie_gens = _run_nvidia_smi("pcie.link.gen.current") or []
    pcie_widths = _run_nvidia_smi("pcie.link.width.current") or []
    mem_clocks = _run_nvidia_smi("clocks.mem") or []

    devices: list[dict[str, Any]] = []
    for i in gpu_indices:
        if i < 0 or i >= device_count:
            raise ValueError(f"GPU index {i} out of range for {device_count} device(s)")
        props = torch.cuda.get_device_properties(i)
        mem_clock_khz = int(getattr(props, "memory_clock_rate", 0))
        bus_width = int(getattr(props, "memory_bus_width", 0))
        peak = (
            gpu_memory_peak_gbps(mem_clock_khz, bus_width)
            if mem_clock_khz > 0 and bus_width > 0
            else None
        )
        devices.append(
            {
                "index": i,
                "name": props.name,
                "capability": f"{props.major}.{props.minor}",
                "major": int(props.major),
                "minor": int(props.minor),
                "total_memory_bytes": int(props.total_memory),
                "multi_processor_count": int(props.multi_processor_count),
                "l2_cache_bytes": int(getattr(props, "L2_cache_size", 0)),
                "memory_bus_width_bits": bus_width,
                "memory_clock_rate_khz": mem_clock_khz,
                "memory_peak_gbps": peak,
                "nvidia_smi_driver_version": (
                    driver_versions[i] if i < len(driver_versions) else None
                ),
                "nvidia_smi_pcie_link_gen": (
                    _as_int(pcie_gens[i]) if i < len(pcie_gens) else None
                ),
                "nvidia_smi_pcie_link_width": (
                    _as_int(pcie_widths[i]) if i < len(pcie_widths) else None
                ),
                "nvidia_smi_memory_clock_mhz": (
                    _as_int(mem_clocks[i]) if i < len(mem_clocks) else None
                ),
            }
        )

    peer_access: dict[str, bool] = {}
    if cuda_available and device_count > 1:
        for src in range(device_count):
            for dst in range(device_count):
                if src == dst:
                    continue
                try:
                    peer_access[f"{src}->{dst}"] = bool(
                        torch.cuda.can_device_access_peer(src, dst)
                    )
                except Exception:
                    peer_access[f"{src}->{dst}"] = False

    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version()
        if torch.backends.cudnn.is_available()
        else None,
        "nccl_version": _nccl_version(),
        "cuda_available": cuda_available,
        "device_count": device_count,
        "devices": devices,
        "peer_access": peer_access,
    }
