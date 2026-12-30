"""Minimal timing helper for inference-latency logging (energy measurement needs real hardware)."""
from __future__ import annotations

import time
from typing import Callable, TypeVar

T = TypeVar("T")


def timed(fn: Callable[..., T], *args, **kwargs) -> tuple[T, float]:
    """Return (result, elapsed_ms)."""
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, (time.perf_counter() - t0) * 1e3
