"""Decision state machine: MONITOR→SUSPECTED→VERIFY→CONFIRMED→INTERVENE→OBSERVE→RESOLVED→RETURN→DOCKED.
UAV actions are LOGICAL states in V0.1. All thresholds come from config."""
from __future__ import annotations

from dataclasses import dataclass

from hwc_ai.types import FusionResult

STATES = ("MONITOR", "SUSPECTED", "VERIFY", "CONFIRMED", "INTERVENE", "OBSERVE", "RESOLVED", "RETURN", "DOCKED")


@dataclass
class Transition:
    step: int
    t: float
    from_state: str
    to_state: str
    reason: str


class DecisionEngine:
    def __init__(self, cfg: dict):
        self.c, self.state = cfg, "MONITOR"
        self.dwell = self.hold = self.confirm_n = self.clear_n = 0
        self.n_interventions = 0
        self.transitions: list[Transition] = []

    def _go(self, i: int, t: float, new: str, reason: str) -> None:
        self.transitions.append(Transition(i, t, self.state, new, reason))
        self.state, self.dwell = new, 0
        self.hold = self.confirm_n = self.clear_n = 0
        if new == "INTERVENE":
            self.n_interventions += 1

    @property
    def intervention_active(self) -> bool:
        return self.state == "INTERVENE"

    def step(self, i: int, t: float, r: FusionResult) -> str:
        c, s = self.c, self.state
        self.dwell += 1
        cleared = r.p_wild < c["clear_p"]
        self.clear_n = self.clear_n + 1 if cleared else 0
        if s == "MONITOR":
            if r.p_wild >= c["suspect_p"]:
                self._go(i, t, "SUSPECTED", "p>=suspect_p")
        elif s == "SUSPECTED":
            if self.clear_n >= c["clear_steps"]:
                self._go(i, t, "MONITOR", "evidence_cleared")
            elif r.p_wild >= c["suspect_p"]:
                self.hold += 1
                if self.hold >= c["suspect_hold_steps"]:
                    self._go(i, t, "VERIFY", "suspicion_persisted")
            else:
                self.hold = 0
        elif s == "VERIFY":
            ok = (r.p_wild >= c["confirm_p"] and r.uncertainty <= c["max_uncertainty_confirm"]
                  and r.n_agreeing >= c["min_agreeing_modalities"])
            self.confirm_n = self.confirm_n + 1 if ok else 0
            if self.confirm_n >= c["confirm_steps"]:
                self._go(i, t, "CONFIRMED", "p_high_u_low_multi_modality_agreement")
            elif self.clear_n >= c["clear_steps"]:
                self._go(i, t, "MONITOR", "evidence_cleared")
            elif self.dwell >= c["verify_timeout_steps"]:
                self._go(i, t, "MONITOR", "verify_timeout_insufficient_agreement")
        elif s == "CONFIRMED":
            self._go(i, t, "INTERVENE", "confirmed")
        elif s == "INTERVENE":
            if self.dwell >= c["intervene_steps"]:
                self._go(i, t, "OBSERVE", "intervention_complete")
        elif s == "OBSERVE":
            if self.clear_n >= c["clear_steps"]:
                self._go(i, t, "RESOLVED", "evidence_cleared_after_intervention")
            elif self.dwell >= c["observe_steps"]:
                if self.n_interventions < c["max_interventions"]:
                    self._go(i, t, "INTERVENE", "persistent_after_observe")
                else:
                    self._go(i, t, "RESOLVED", "max_interventions_reached_unresolved")
        elif s == "RESOLVED":
            self._go(i, t, "RETURN", "resolved")
        elif s == "RETURN":
            if self.dwell >= c["return_steps"]:
                self._go(i, t, "DOCKED", "returned")
        elif s == "DOCKED":
            if self.dwell >= c["dock_steps"]:
                self.n_interventions = 0
                self._go(i, t, "MONITOR", "ready")
        return self.state
