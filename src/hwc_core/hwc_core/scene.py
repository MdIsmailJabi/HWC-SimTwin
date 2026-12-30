"""Scene providers: simulated world (synthetic/hybrid) or real-audio replay."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .audio_bank import AudioBank
from .sensors import AudioSimulator, VibrationSimulator, VisionObs, VisionSimulator, colored_noise
from .world import World


@dataclass
class Observation:
    audio: np.ndarray | None
    vibration: np.ndarray | None
    vision: VisionObs | None
    gt_intrusion: bool


class SimScene:
    kind = "sim"

    def __init__(self, cfg: dict, scenario: dict, deg: dict, rngs: dict, bank: AudioBank | None):
        self.cfg, self.dt = cfg, float(cfg["sim"]["dt_s"])
        self.world = World(cfg, scenario, rngs["world"])
        self.node = np.array(cfg["world"]["node_pos"], float)
        self.audio = AudioSimulator(cfg, deg, bank, rngs["audio"])
        self.vib = VibrationSimulator(cfg, deg, rngs["vibration"])
        self.vision = VisionSimulator(cfg, deg, rngs["vision"])
        self.n_steps = int(round(scenario["duration_s"] / self.dt))
        self.injections: list[dict] = []

    @property
    def transitions(self) -> list[dict]:
        return self.world.transitions

    def step(self, i: int, deterrence: bool) -> Observation:
        t = i * self.dt
        self.world.step(t, self.dt, deterrence)
        ag = self.world.agents
        a, inj = self.audio.render(t, ag, self.node)
        self.injections.extend(inj)
        return Observation(a, self.vib.render(t, ag, self.node), self.vision.observe(ag, self.node),
                           self.world.intrusion_now())


class ReplayScene:
    """Real-recording replay. Only audio is available; ground truth comes from the scenario's
    user-supplied annotations (`wildlife` flag per event), not from a simulated world."""
    kind = "replay"

    def __init__(self, cfg: dict, scenario: dict, deg: dict, rngs: dict, bank: AudioBank | None):
        if bank is None:
            raise ValueError("replay mode requires an audio bank")
        self.cfg, self.dt, self.bank, self.deg = cfg, float(cfg["sim"]["dt_s"]), bank, deg
        self.fs = int(cfg["audio"]["fs_proc"]); self.n = int(round(self.dt * self.fs))
        self.events, self.rng = scenario["events"], rngs["audio"]
        self.n_steps = int(round(scenario["duration_s"] / self.dt))
        self.injections: list[dict] = []; self.transitions: list[dict] = []

    def step(self, i: int, deterrence: bool) -> Observation:
        t = i * self.dt
        mix, gt = np.zeros(self.n), False
        for e in self.events:
            end = e.get("end_s", float("inf"))
            if not (e["start_s"] <= t < end):
                continue
            clip = self.bank.get(e["clip_id"])
            off = int((t - e["start_s"]) * self.fs)
            seg = clip.samples[(off + np.arange(self.n)) % len(clip.samples)].astype(float)
            d = max(float(e.get("distance_m", 1.0)), self.cfg["audio"]["min_dist_m"])
            gain = (self.cfg["audio"]["ref_dist_m"] / d) * 10 ** (float(e.get("gain_db", 0.0)) / 20.0)
            mix += gain * seg
            gt = gt or bool(e.get("wildlife", False))
            self.injections.append({"t": t, "agent": e["clip_id"], "species": clip.species, "dist_m": d,
                                    "gain_lin": gain, "source_type": clip.source_type, "clip_id": clip.id,
                                    "offset_s": off / self.fs})
        mix += 10 ** (-self.deg["audio"]["snr_ref_db"] / 20.0) * colored_noise(self.n, self.fs, self.cfg["audio"]["noise_alpha"], self.rng)
        return Observation(mix, None, None, gt)
