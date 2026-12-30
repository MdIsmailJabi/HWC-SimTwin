"""Audio bank: real (or explicitly labelled synthetic) recordings with full provenance."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .config import load_yaml

SOURCE_TYPES = ("public_real", "field_real", "replayed_real", "synthetic")
REAL_TYPES = ("public_real", "field_real", "replayed_real")
REQUIRED = ("id", "path", "species", "source_type")


class AudioBankError(RuntimeError):
    pass


@dataclass
class Clip:
    id: str
    species: str
    source_type: str
    samples: np.ndarray            # mono, unit RMS, at fs_proc
    orig_sr: int
    provenance: dict = field(default_factory=dict)


class AudioBank:
    def __init__(self, clips: list[Clip], fs_proc: int):
        self.clips, self.fs_proc = clips, fs_proc
        self._by_id = {c.id: c for c in clips}
        if len(self._by_id) != len(clips):
            raise AudioBankError("duplicate clip ids in audio bank")

    @classmethod
    def load(cls, manifest: Path, root: Path, fs_proc: int) -> "AudioBank":
        entries = load_yaml(manifest).get("clips") or []
        clips = []
        for e in entries:
            miss = [k for k in REQUIRED if k not in e]
            if miss:
                raise AudioBankError(f"clip entry missing {miss}: {e}")
            if e["source_type"] not in SOURCE_TYPES:
                raise AudioBankError(f"{e['id']}: invalid source_type {e['source_type']!r}")
            path = (root / e["path"]) if not Path(e["path"]).is_absolute() else Path(e["path"])
            if not path.exists():
                raise AudioBankError(f"{e['id']}: file not found: {path}")
            x, sr = sf.read(str(path), always_2d=True, dtype="float64")
            hist = [f"read {path.name} sr={sr}"]
            x = x.mean(axis=1); hist.append("mono_mixdown")
            a, b = int(float(e.get("start_s", 0.0)) * sr), e.get("end_s")
            x = x[a:int(float(b) * sr)] if b is not None else x[a:]
            hist.append(f"trim start_s={e.get('start_s', 0.0)} end_s={b}")
            if sr != fs_proc:
                g = math.gcd(int(sr), int(fs_proc))
                x = resample_poly(x, fs_proc // g, int(sr) // g); hist.append(f"resample_poly {sr}->{fs_proc}")
            rms = float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0
            if rms < 1e-9:
                raise AudioBankError(f"{e['id']}: empty or silent clip after trimming")
            x = x / rms; hist.append("rms_normalize")
            prov = {"source": e.get("source", "unknown"), "creator": e.get("creator", "unknown"),
                    "dataset": e.get("dataset", "unknown"), "original_filename": e.get("original_filename", path.name),
                    "license": e.get("license", "unknown"), "species": e["species"],
                    "location": e.get("location", "unknown"), "date": e.get("date", "unknown"),
                    "sample_rate_original": int(sr), "duration_s": float(len(x) / fs_proc),
                    "source_type": e["source_type"], "processing_history": hist}
            clips.append(Clip(e["id"], e["species"], e["source_type"], x.astype(np.float32), int(sr), prov))
        return cls(clips, fs_proc)

    def clips_for(self, species: str) -> list[Clip]:
        return [c for c in self.clips if c.species == species]

    def get(self, clip_id: str) -> Clip:
        if clip_id not in self._by_id:
            raise AudioBankError(f"unknown clip id {clip_id!r}")
        return self._by_id[clip_id]

    def provenance(self) -> list[dict]:
        return [dict(id=c.id, **c.provenance) for c in self.clips]
