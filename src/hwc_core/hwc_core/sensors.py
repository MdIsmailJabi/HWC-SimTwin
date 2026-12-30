"""Sensor simulators (audio, vibration, RGB observation model). All physical constants are
PROVISIONAL assumptions in config; none are calibrated against real measurements."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .audio_bank import AudioBank, AudioBankError, REAL_TYPES
from .world import Agent


def band_noise(n: int, fs: float, lo: float, hi: float, rng: np.random.Generator) -> np.ndarray:
    F = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / fs)
    F[(f < lo) | (f > hi)] = 0
    y = np.fft.irfft(F, n)
    return y / (np.std(y) + 1e-12)


def colored_noise(n: int, fs: float, alpha: float, rng: np.random.Generator) -> np.ndarray:
    F = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / fs); f[0] = f[1]
    y = np.fft.irfft(F / f ** (alpha / 2.0), n)
    return y / (np.std(y) + 1e-12)


def _dist(a: Agent, node: np.ndarray) -> float:
    return float(np.hypot(*(a.pos - node)))


class AudioSimulator:
    def __init__(self, cfg: dict, deg: dict, bank: AudioBank | None, rng: np.random.Generator):
        self.c, self.deg, self.bank, self.rng = cfg["audio"], deg["audio"], bank, rng
        self.fs = int(self.c["fs_proc"]); self.dt = float(cfg["sim"]["dt_s"])
        self.n = int(round(self.dt * self.fs)); self._cur: dict[str, tuple] = {}

    def _segment(self, a: Agent) -> tuple[np.ndarray, dict]:
        clips = self.bank.clips_for(a.species) if self.bank is not None else []
        if clips:
            if a.id not in self._cur:
                self._cur[a.id] = (clips[int(self.rng.integers(len(clips)))], 0)
            clip, pos = self._cur[a.id]
            seg = clip.samples[(pos + np.arange(self.n)) % len(clip.samples)]
            self._cur[a.id] = (clip, (pos + self.n) % len(clip.samples))
            return seg.astype(float), {"source_type": clip.source_type, "clip_id": clip.id, "offset_s": pos / self.fs}
        if self.c["require_real"] or (self.bank is not None and not self.c["allow_synthetic_fallback"]):
            raise AudioBankError(f"no real clip for species {a.species!r} and synthetic fallback disabled")
        lo, hi = a.spec["synthetic_audio_band_hz"]
        y = band_noise(self.n, self.fs, lo, hi, self.rng)
        L = int(self.n * self.rng.uniform(0.3, 1.0)); s0 = int(self.rng.integers(0, self.n - L + 1))
        env = np.zeros(self.n); env[s0:s0 + L] = np.hanning(L)
        seg = y * env; seg = seg / (np.sqrt(np.mean(seg[s0:s0 + L] ** 2)) + 1e-12) * (env > 0)
        return seg, {"source_type": "synthetic", "clip_id": "synthetic_bandnoise", "offset_s": 0.0}

    def render(self, t: float, agents: list[Agent], node: np.ndarray) -> tuple[np.ndarray, list[dict]]:
        mix, inj = np.zeros(self.n), []
        for a in agents:
            if not a.active or a.vocal_prob <= 0 or self.rng.random() >= a.vocal_prob:
                continue
            d = max(_dist(a, node), self.c["min_dist_m"])
            att_db = (self.c["excess_atten_db_per_m"] + self.deg["extra_atten_db_per_m"]) * d
            gain = (self.c["ref_dist_m"] / d) * 10 ** ((a.spec["audio_gain_db"] - att_db) / 20.0)
            seg, meta = self._segment(a)
            mix += gain * seg
            inj.append({"t": t, "agent": a.id, "species": a.species, "dist_m": d, "gain_lin": gain, **meta})
        noise_rms = 10 ** (-self.deg["snr_ref_db"] / 20.0)
        mix += noise_rms * colored_noise(self.n, self.fs, self.c["noise_alpha"], self.rng)
        return mix, inj


class VibrationSimulator:
    def __init__(self, cfg: dict, deg: dict, rng: np.random.Generator):
        self.c, self.deg, self.rng = cfg["vibration"], deg["vibration"], rng
        self.fs = float(self.c["fs"]); self.dt = float(cfg["sim"]["dt_s"])
        self.n = int(round(self.dt * self.fs)); self._phase: dict[str, float] = {}

    def render(self, t: float, agents: list[Agent], node: np.ndarray) -> np.ndarray:
        tt = t + np.arange(self.n) / self.fs
        x = np.zeros(self.n)
        for a in agents:
            if not a.active:
                continue
            d = max(_dist(a, node), self.c["min_dist_m"])
            att = math.exp(-self.c["ground_atten_per_m"] * d) / d ** self.c["spread_exp"]
            sp = a.spec
            if "vib_cont_hz" in sp:
                x += sp["vib_cont_amp"] * att * np.sin(2 * np.pi * sp["vib_cont_hz"] * tt)
            if a.speed_now > 0.05 and sp.get("stride_m", 0) > 0:
                ph = self._phase.get(a.id, 0.0) + a.speed_now / sp["stride_m"] * self.dt
                k = int(ph); self._phase[a.id] = ph - k
                for _ in range(k):
                    te = t + self.rng.uniform(0, self.dt)
                    fc = sp["vib_fc_hz"] * self.rng.uniform(0.9, 1.1)
                    m = tt >= te
                    x[m] += (sp["mass_kg"] * self.c["step_gain"] * att * np.exp(-(tt[m] - te) / self.c["impulse_tau_s"])
                             * np.sin(2 * np.pi * fc * (tt[m] - te)))
        x += self.rng.normal(0.0, self.c["noise_rms"] * self.deg["noise_scale"], self.n)
        return x


@dataclass
class VisionObs:
    detections: list[dict[str, float]] = field(default_factory=list)
    visibility: float = 1.0


class VisionSimulator:
    """Stochastic observation model (visibility, range, FOV, class confusion). NOT a rendered image
    and NOT a real detector; replace with Gazebo camera + trained detector in a later version."""
    def __init__(self, cfg: dict, deg: dict, rng: np.random.Generator):
        self.c, self.deg, self.rng = cfg["vision"], deg["vision"], rng
        self.groups = list(cfg["groups"])
        self.conf = {g: np.array(v, float) for g, v in self.c["confusion"].items()}
        for g, row in self.conf.items():
            if len(row) != len(self.groups) or abs(row.sum() - 1.0) > 1e-6:
                raise ValueError(f"confusion row {g} invalid")

    def observe(self, agents: list[Agent], node: np.ndarray) -> VisionObs:
        vis = (1.0 - self.deg["occlusion"]) * self.deg["illumination"]
        obs = VisionObs(visibility=vis)
        for a in agents:
            if not a.visible:
                continue
            rel = a.pos - node; d = float(np.hypot(*rel))
            if d > self.c["range_m"] or d < 0.5:
                continue
            ang = math.degrees(math.atan2(rel[1], rel[0]))
            if abs((ang - self.c["heading_deg"] + 180) % 360 - 180) > self.c["fov_deg"] / 2:
                continue
            if self.rng.random() >= self.c["p_detect_base"] * math.exp(-d / self.c["d_scale_m"]) * vis:
                continue
            row = self.conf[a.group]; k = int(self.rng.choice(len(row), p=row))
            sc = (1 - self.c["self_conf"]) * row.copy(); sc[k] += self.c["self_conf"]
            obs.detections.append({g: float(v) for g, v in zip(self.groups, sc)})
        return obs
