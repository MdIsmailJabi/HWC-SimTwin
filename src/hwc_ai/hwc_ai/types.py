"""Shared data types for modality evidence and fusion output."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ModalityEvidence:
    """Evidence from one modality for one processing window.

    f: P(wildlife | this modality) in [0, 1]. quality: reliability proxy in [0, 1].
    class_scores: non-negative score per species group (unnormalised).
    """
    modality: str
    t: float
    available: bool
    f: float
    quality: float
    class_scores: dict[str, float] = field(default_factory=dict)


@dataclass
class FusionResult:
    t: float
    p_wild: float
    species: str
    species_conf: float
    weights: dict[str, float]
    active: list[str]
    missing: list[str]
    quality: dict[str, float]
    f: dict[str, float]
    uncertainty: float
    n_agreeing: int
    method: str
