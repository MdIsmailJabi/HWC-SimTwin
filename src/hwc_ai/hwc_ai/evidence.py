"""PROVISIONAL band-energy evidence estimator (stand-in for trained models).

It tracks a per-band noise floor (minimum-statistics style) and converts excess energy in
class-specific bands into class scores. Quality reflects the tracked noise-floor level.
Synthetic-mode performance with this estimator only validates pipeline mechanics.
"""
from __future__ import annotations

from collections import deque
from typing import Mapping

import numpy as np

from .types import ModalityEvidence


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


class BandEvidenceEstimator:
    def __init__(self, modality: str, fs: float, cfg: Mapping, wild_groups: list[str], window_n: int):
        self.modality, self.fs, self.cfg = modality, fs, cfg
        self.wild = set(wild_groups)
        self.groups = list(cfg["bands_hz"])
        self.win = np.hanning(window_n)
        self.wnorm = float(np.sum(self.win ** 2))
        freqs = np.fft.rfftfreq(window_n, 1.0 / fs)
        self.masks = {g: (freqs >= lo) & (freqs <= hi) & (freqs > 0) for g, (lo, hi) in cfg["bands_hz"].items()}
        for g, m in self.masks.items():
            if not m.any():
                raise ValueError(f"{modality}: band {g} contains no FFT bins")
        self.hist: deque[np.ndarray] = deque(maxlen=int(cfg["smooth_windows"]))
        self.floor: np.ndarray | None = None
        self.hold: deque[tuple[float, dict]] = deque(maxlen=int(cfg.get("hold_windows", 1)))

    def update(self, x: np.ndarray, t: float) -> ModalityEvidence:
        c = self.cfg
        p = np.abs(np.fft.rfft(x * self.win)) ** 2 / self.wnorm
        band = np.array([p[self.masks[g]].mean() for g in self.groups])
        self.hist.append(band)
        cur = 10 * np.log10(np.mean(self.hist, axis=0) + 1e-20)
        self.floor = cur.copy() if self.floor is None else np.minimum(cur, self.floor + c["rise_db_per_step"])
        excess = cur - self.floor
        s = np.array([_sigmoid((e - c["excess_thr_db"]) / c["slope_db"]) for e in excess])
        act = float(s.max())
        # class posterior from RELATIVE band excess (softmax), gated by overall activity
        z = np.exp((excess - excess.max()) / c.get("class_temp_db", 3.0))
        post = z / z.sum()
        ratio = float(sum(v for g, v in zip(self.groups, post) if g in self.wild))
        f = act * ratio + (1 - act) * c["idle_f"]
        self.hold.append((float(f), {g: float(a * act) for g, a in zip(self.groups, post)}))
        f, scores = max(self.hold, key=lambda x: x[0])  # intermittent events persist for hold_windows
        floor_db = float(np.mean(self.floor))
        q = float(np.clip(1.0 - (floor_db - c["clean_floor_db"]) / c["floor_range_db"], 0.0, 1.0))
        return ModalityEvidence(self.modality, t, True, float(f), q, scores)


def vision_evidence(detections: list[dict[str, float]], visibility: float, t: float, idle_f: float,
                    wild_groups: list[str]) -> ModalityEvidence:
    """Convert simulated per-detection class vectors into modality evidence (noisy-OR over detections)."""
    if not detections:
        return ModalityEvidence("vision", t, True, idle_f, visibility, {})
    not_wild = 1.0
    scores: dict[str, float] = {}
    for d in detections:
        pw = sum(v for g, v in d.items() if g in wild_groups)
        not_wild *= (1.0 - pw)
        for g, v in d.items():
            scores[g] = max(scores.get(g, 0.0), v)
    return ModalityEvidence("vision", t, True, float(1.0 - not_wild), visibility, scores)
