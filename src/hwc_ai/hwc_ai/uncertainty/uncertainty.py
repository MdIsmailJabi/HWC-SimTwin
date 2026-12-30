"""Provisional uncertainty heuristics (entropy + disagreement + low quality + missingness)."""
from __future__ import annotations

import math
from typing import Mapping, Sequence


def binary_entropy(p: float) -> float:
    """Entropy in bits, in [0, 1]."""
    p = min(max(p, 1e-9), 1 - 1e-9)
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def weighted_disagreement(f: Sequence[float], w: Sequence[float]) -> float:
    """Weighted std of modality evidence, scaled to [0, 1] (max std of values in [0,1] is 0.5)."""
    if len(f) < 2:
        return 0.0
    sw = sum(w)
    if sw <= 0:
        return 0.0
    mean = sum(wi * fi for wi, fi in zip(w, f)) / sw
    var = sum(wi * (fi - mean) ** 2 for wi, fi in zip(w, f)) / sw
    return min(1.0, 2.0 * math.sqrt(var))


def combined_uncertainty(p: float, f: Sequence[float], w: Sequence[float], q: Sequence[float],
                         n_expected: int, coeffs: Mapping[str, float]) -> float:
    """U in [0,1]. Coefficients come from config (provisional; not a calibrated quantity)."""
    if not f:
        return 1.0
    sw = sum(w) or 1.0
    q_mean = sum(wi * qi for wi, qi in zip(w, q)) / sw
    missing_frac = (n_expected - len(f)) / max(n_expected, 1)
    u = (coeffs["c_entropy"] * binary_entropy(p)
         + coeffs["c_disagreement"] * weighted_disagreement(f, w)
         + coeffs["c_quality"] * (1.0 - q_mean)
         + coeffs["c_missing"] * missing_frac)
    return float(min(max(u, 0.0), 1.0))
