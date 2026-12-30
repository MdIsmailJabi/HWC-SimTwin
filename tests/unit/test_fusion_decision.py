import pytest
from hwc_ai.fusion.fusers import fuse
from hwc_ai.types import FusionResult, ModalityEvidence
from hwc_ai.uncertainty.uncertainty import binary_entropy, weighted_disagreement
from hwc_core.config import load_experiment
from hwc_core.decision import DecisionEngine


@pytest.fixture(scope="module")
def cfg(root):
    return load_experiment(root / "experiments/exp03_adaptive_fusion/experiment.yaml", root)


def ev(m, f, q=1.0, avail=True):
    return ModalityEvidence(m, 0.0, avail, f, q, {"boar": f, "dog": 1 - f})


def run(cfg, evs, method):
    return fuse(evs, 0.0, method, cfg["fusion"], cfg["uncertainty"], cfg["decision"]["agree_f"])


def test_entropy_bounds():
    assert binary_entropy(0.5) == pytest.approx(1.0) and binary_entropy(1.0) < 0.01


def test_disagreement_zero_when_equal():
    assert weighted_disagreement([.5, .5], [1, 1]) == 0.0


def test_conflict_raises_uncertainty(cfg):
    agree = run(cfg, {"audio": ev("audio", .9), "vibration": ev("vibration", .9), "vision": ev("vision", .9)}, "fixed_fusion")
    conflict = run(cfg, {"audio": ev("audio", .9), "vibration": ev("vibration", .9), "vision": ev("vision", .05)}, "fixed_fusion")
    assert conflict.uncertainty > agree.uncertainty


def test_adaptive_downweights_low_quality(cfg):
    evs = {"audio": ev("audio", .9, q=1.0), "vibration": ev("vibration", .1, q=0.05), "vision": ev("vision", .9, q=1.0)}
    fixed, adap = run(cfg, evs, "fixed_fusion"), run(cfg, evs, "adaptive_fusion")
    assert adap.weights["vibration"] < fixed.weights["vibration"] and adap.p_wild > fixed.p_wild


def test_missing_modality_reported_and_weights_sum_to_one(cfg):
    r = run(cfg, {"audio": ev("audio", .8), "vibration": None, "vision": ev("vision", .7, avail=False)}, "adaptive_fusion")
    assert r.active == ["audio"] and set(r.missing) == {"vibration", "vision"}
    assert sum(r.weights.values()) == pytest.approx(1.0)


def test_no_modalities_gives_prior_and_max_uncertainty(cfg):
    r = run(cfg, {}, "fixed_fusion")
    assert r.p_wild == cfg["fusion"]["prior_p"] and r.uncertainty == 1.0


def _res(p, u, n_agree):
    return FusionResult(0, p, "boar", .9, {}, [], [], {}, {}, u, n_agree, "fixed_fusion")


def _drive(cfg, seq):
    eng = DecisionEngine(cfg["decision"])
    for i, (p, u, n) in enumerate(seq):
        eng.step(i, i * .5, _res(p, u, n))
    return eng


def test_full_cycle_reaches_docked_and_intervenes(cfg):
    hi = [(0.9, 0.2, 3)] * 6
    lo = [(0.05, 0.1, 0)] * 80
    eng = _drive(cfg, hi + lo)
    visited = [t.to_state for t in eng.transitions]
    for s in ["SUSPECTED", "VERIFY", "CONFIRMED", "INTERVENE", "OBSERVE", "RESOLVED", "RETURN", "DOCKED", "MONITOR"]:
        assert s in visited


def test_single_sensor_never_confirms(cfg):
    eng = _drive(cfg, [(0.95, 0.1, 1)] * 60)
    assert "CONFIRMED" not in [t.to_state for t in eng.transitions]
    assert "verify_timeout_insufficient_agreement" in [t.reason for t in eng.transitions]


def test_high_uncertainty_blocks_confirmation(cfg):
    eng = _drive(cfg, [(0.9, 0.9, 3)] * 60)
    assert "INTERVENE" not in [t.to_state for t in eng.transitions]
