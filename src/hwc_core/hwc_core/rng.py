"""Deterministic, named random streams. Streams are independent of the degradation profile
so that clean and degraded trials share the same world (paired comparison)."""
from __future__ import annotations

import zlib

import numpy as np

STREAMS = ("world", "audio", "vibration", "vision", "degradation")


def make_rngs(seed: int, scenario: str) -> dict[str, np.random.Generator]:
    ss = np.random.SeedSequence([int(seed), zlib.crc32(scenario.encode())])
    return {n: np.random.default_rng(c) for n, c in zip(STREAMS, ss.spawn(len(STREAMS)))}
