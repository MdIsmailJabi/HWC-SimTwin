"""2-D agent world with transparent state machines (ASSUMED behaviour parameters)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Agent:
    id: str
    species: str
    role: str                      # wild | domestic | dog | distractor
    group: str
    spec: dict
    params: dict
    pos: np.ndarray
    state: str = "REST"
    active: bool = True
    done: bool = False
    speed_now: float = 0.0
    vocal_prob: float = 0.0
    deadline: float = 0.0          # generic timer (absolute time)
    stay_until: float = 0.0
    target: np.ndarray | None = None
    stimulus: dict | None = None

    @property
    def visible(self) -> bool:
        return self.active and not (self.role == "wild" and self.state == "REST")


def _move(a: Agent, target: np.ndarray, speed: float, dt: float) -> bool:
    d = target - a.pos
    dist = float(np.hypot(*d))
    step = speed * dt
    if dist <= step:
        a.pos = target.astype(float).copy(); a.speed_now = dist / dt
        return True
    a.pos = a.pos + d / dist * step; a.speed_now = speed
    return False


class World:
    def __init__(self, cfg: dict, scenario: dict, rng: np.random.Generator):
        self.cfg, self.rng = cfg, rng
        w = cfg["world"]
        self.fmin, self.fmax = np.array(w["field_min"], float), np.array(w["field_max"], float)
        self.pmin, self.pmax = np.array(w["pasture_min"], float), np.array(w["pasture_max"], float)
        self.barn, self.spawn_y = np.array(w["barn"], float), float(w["spawn_y"])
        self.agents: list[Agent] = []
        self.transitions: list[dict[str, Any]] = []
        sp = cfg["species"]
        for a in scenario.get("agents", []):
            spec = sp[a["species"]]
            pos = (np.array([a["entry_x"], self.spawn_y], float) if spec["role"] == "wild"
                   else np.array(a["pos"], float))
            self.agents.append(Agent(a["id"], a["species"], spec["role"], spec["group"], spec, a, pos))
        for d in scenario.get("distractors", []):
            spec = sp[d["species"]]
            self.agents.append(Agent(d["id"], d["species"], "distractor", spec["group"], spec, d,
                                     np.array(d["path"][0], float), active=False))
        if scenario.get("dog", {}).get("present", False):
            home = np.array(w["dog_home"], float)
            self.agents.append(Agent("dog1", "dog", "dog", "dog", sp["dog"], {}, home.copy()))
        self.home = np.array(w["dog_home"], float)

    # ---- helpers
    def _set(self, a: Agent, t: float, new: str) -> None:
        if a.state != new:
            self.transitions.append({"t": t, "agent": a.id, "from": a.state, "to": new})
            a.state = new

    def _u(self, lo_hi: list[float]) -> float:
        return float(self.rng.uniform(lo_hi[0], lo_hi[1]))

    def _pt(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        return self.rng.uniform(lo, hi)

    def in_field(self, a: Agent) -> bool:
        return bool(np.all(a.pos >= self.fmin) and np.all(a.pos <= self.fmax))

    def intrusion_now(self) -> bool:
        return any(a.role == "wild" and self.in_field(a) for a in self.agents)

    # ---- per-role updates
    def _wild(self, a: Agent, t: float, dt: float, deterrence: bool) -> None:
        sp, b = a.spec["speeds"], self.cfg["behavior"]["boar"]
        if deterrence and a.state in ("APPROACH", "ENTER", "MOVE", "FEED"):
            if self.rng.random() < self.cfg["behavior"]["deterrence"]["p_retreat_per_step"]:
                self._set(a, t, "RETREAT")
        s = a.state
        if s == "REST" and not a.done and t >= a.params["start_s"]:
            self._set(a, t, "APPROACH"); a.target = np.array([a.pos[0], self.fmin[1] - 1.0])
        elif s == "APPROACH":
            if _move(a, a.target, sp["APPROACH"], dt):
                self._set(a, t, "ENTER")
                a.target = np.array([a.pos[0] + self.rng.uniform(-5, 5), self.fmin[1] + 5.0])
        elif s == "ENTER":
            if _move(a, a.target, sp["ENTER"], dt):
                self._set(a, t, "MOVE"); a.stay_until = t + self._u(b["stay_s"])
                a.target = self._pt(self.fmin, self.fmax)
        elif s == "MOVE":
            if t >= a.stay_until:
                self._set(a, t, "RETREAT")
            elif _move(a, a.target, sp["MOVE"], dt):
                self._set(a, t, "FEED"); a.deadline = t + self._u(b["feed_s"])
        elif s == "FEED":
            a.speed_now = sp["FEED"]
            if t >= a.deadline:
                if t >= a.stay_until:
                    self._set(a, t, "RETREAT")
                else:
                    self._set(a, t, "MOVE"); a.target = self._pt(self.fmin, self.fmax)
        if a.state == "RETREAT":
            if a.target is None or a.target[1] != self.spawn_y:
                a.target = np.array([a.pos[0], self.spawn_y])
            if _move(a, a.target, sp["RETREAT"], dt):
                self._set(a, t, "REST"); a.done = True
        if a.state == "REST":
            a.speed_now = 0.0

    def _domestic(self, a: Agent, t: float, dt: float) -> None:
        sp, b = a.spec["speeds"], self.cfg["behavior"]["domestic"]
        s = a.state
        if s == "REST" and not a.done and t >= a.params["start_s"]:
            self._set(a, t, "MOVE"); a.stay_until = t + self._u(b["stay_s"])
            a.target = self._pt(self.pmin, self.pmax)
        elif s == "MOVE":
            if _move(a, a.target, sp["MOVE"], dt):
                self._set(a, t, "GRAZE"); a.deadline = t + self._u(b["graze_s"])
        elif s == "GRAZE":
            if t >= a.deadline:
                if t >= a.stay_until:
                    self._set(a, t, "EXIT"); a.target = self.barn.copy()
                else:
                    self._set(a, t, "MOVE"); a.target = self._pt(self.pmin, self.pmax)
        elif s == "EXIT":
            if _move(a, a.target, sp["EXIT"], dt):
                self._set(a, t, "REST"); a.done = True

    def _distractor(self, a: Agent, t: float, dt: float) -> None:
        p = a.params
        a.active = p["t_start"] <= t <= p["t_end"]
        a.state = "ACTIVE" if a.active else "REST"
        if not a.active:
            return
        pts = np.array(p["path"], float)
        seg = np.hypot(*np.diff(pts, axis=0).T)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        frac = (t - p["t_start"]) / (p["t_end"] - p["t_start"])
        s = frac * cum[-1]
        i = int(min(np.searchsorted(cum, s, side="right") - 1, len(seg) - 1))
        a.pos = pts[i] + (pts[i + 1] - pts[i]) * ((s - cum[i]) / max(seg[i], 1e-9))
        a.speed_now = cum[-1] / (p["t_end"] - p["t_start"])

    def _category(self, o: Agent) -> str | None:
        if o.role == "wild": return "wild"
        if o.role == "domestic": return "domestic"
        if o.role == "distractor": return "human" if o.species == "human" else "vehicle"
        return None

    def _dog(self, a: Agent, t: float, dt: float) -> None:
        dc = self.cfg["behavior"]["dog"]
        s = a.state
        if s == "REST":
            a.speed_now = 0.0
            for o in self.agents:
                cat = self._category(o)
                if o is a or cat is None or not o.active or o.speed_now <= 0.05:
                    continue
                if np.hypot(*(o.pos - a.pos)) > dc["detect_radius_m"]:
                    continue
                if self.rng.random() < 1 - np.exp(-dc["bark_rate_per_s"][cat] * dt):
                    a.stimulus = {"cat": cat, "id": o.id}; self._set(a, t, "DETECT_ACTIVITY"); a.deadline = t + dt
                    return
            if self.rng.random() < 1 - np.exp(-dc["env_false_alarm_per_min"] / 60.0 * dt):
                a.stimulus = {"cat": "env", "id": None}; self._set(a, t, "DETECT_ACTIVITY"); a.deadline = t + dt
        elif s == "DETECT_ACTIVITY":
            if t >= a.deadline:
                self._set(a, t, "BARK"); a.deadline = t + self._u(dc["bark_s"])
        elif s == "BARK":
            if t >= a.deadline:
                tgt = next((o for o in self.agents if o.id == (a.stimulus or {}).get("id")), None)
                if (tgt is not None and a.stimulus["cat"] == "wild" and tgt.active
                        and np.hypot(*(tgt.pos - a.pos)) < dc["chase_radius_m"]
                        and self.rng.random() < dc["chase_prob"]):
                    self._set(a, t, "CHASE"); a.deadline = t + dc["chase_max_s"]
                else:
                    self._set(a, t, "RETURN")
        elif s == "CHASE":
            tgt = next(o for o in self.agents if o.id == a.stimulus["id"])
            _move(a, tgt.pos.copy(), a.spec["speeds"]["CHASE"], dt)
            if np.hypot(*(tgt.pos - a.pos)) <= 3.0 or t >= a.deadline:
                self._set(a, t, "RETURN")
        elif s == "RETURN":
            if _move(a, self.home, a.spec["speeds"]["RETURN"], dt):
                self._set(a, t, "REST")

    def step(self, t: float, dt: float, deterrence: bool = False) -> None:
        for a in self.agents:
            a.speed_now = 0.0
            if a.role == "wild": self._wild(a, t, dt, deterrence)
            elif a.role == "domestic": self._domestic(a, t, dt)
            elif a.role == "distractor": self._distractor(a, t, dt)
            elif a.role == "dog": self._dog(a, t, dt)
            vp = a.spec.get("vocal_prob", {})
            a.vocal_prob = float(vp.get("ACTIVE" if a.role == "distractor" else a.state, 0.0)) if a.active else 0.0
