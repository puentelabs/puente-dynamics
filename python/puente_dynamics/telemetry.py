# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Read-only GPU telemetry helpers (task T1.54). Never changes power limits."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class NvmlSnapshot:
    available: bool
    device_index: int = 0
    name: str | None = None
    util_gpu_pct: float | None = None
    util_mem_pct: float | None = None
    mem_used_mb: float | None = None
    mem_total_mb: float | None = None
    temp_c: float | None = None
    power_w: float | None = None
    notes: str = "read-only"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def nvml_snapshot(device_index: int = 0) -> NvmlSnapshot:
    """Best-effort NVML read via ``pynvml`` or CuPy device attributes.

    Returns ``available=False`` rather than raising when NVML is missing.
    """
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            temp = float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
            try:
                power = float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
            except Exception:
                power = None
            return NvmlSnapshot(
                available=True,
                device_index=device_index,
                name=str(name),
                util_gpu_pct=float(util.gpu),
                util_mem_pct=float(util.memory),
                mem_used_mb=float(mem.used) / (1024 * 1024),
                mem_total_mb=float(mem.total) / (1024 * 1024),
                temp_c=temp,
                power_w=power,
            )
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
    except Exception as exc:
        # Fallback: CuPy mem info only
        try:
            import cupy as cp

            free, total = cp.cuda.runtime.memGetInfo()
            props = cp.cuda.runtime.getDeviceProperties(device_index)
            name = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
            return NvmlSnapshot(
                available=True,
                device_index=device_index,
                name=name,
                mem_used_mb=float(total - free) / (1024 * 1024),
                mem_total_mb=float(total) / (1024 * 1024),
                notes=f"cupy memGetInfo fallback; NVML unavailable ({type(exc).__name__})",
            )
        except Exception as exc2:
            return NvmlSnapshot(
                available=False,
                device_index=device_index,
                notes=f"telemetry unavailable: {type(exc).__name__}/{type(exc2).__name__}",
            )


__all__ = ["NvmlSnapshot", "nvml_snapshot"]
