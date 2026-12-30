import numpy as np
from hwc_core.config import load_experiment, load_scenario
from hwc_core.rng import make_rngs
from hwc_core.world import World


def _world(root, name, seed=0):
    cfg = load_experiment(root / "experiments/exp03_adaptive_fusion/experiment.yaml", root)
    sc = load_scenario(name, root)
    return World(cfg, sc, make_rngs(seed, name)["world"]), sc, cfg


def _run(w, sc, dt=0.5):
    gt = []
    for i in range(int(sc["duration_s"] / dt)):
        w.step(i * dt, dt); gt.append(w.intrusion_now())
    return np.array(gt)


def test_boar_state_machine_order_and_intrusion(root):
    w, sc, _ = _world(root, "s01_boar_only")
    gt = _run(w, sc)
    seq = [t["to"] for t in w.transitions if t["agent"] == "boar1"]
    assert seq[:4] == ["APPROACH", "ENTER", "MOVE", "FEED"] and seq[-1] == "REST" and "RETREAT" in seq
    assert gt.any()


def test_no_dog_when_absent_and_dog_present_when_configured(root):
    w0, _, _ = _world(root, "s01_boar_only"); w1, _, _ = _world(root, "s02_boar_with_dog")
    assert not any(a.role == "dog" for a in w0.agents) and any(a.role == "dog" for a in w1.agents)


def test_domestic_and_distractors_are_never_ground_truth_intrusion(root):
    for n in ("s03_domestic_only", "s04_hard_negative"):
        w, sc, _ = _world(root, n); assert not _run(w, sc).any()


def test_dog_barks_without_wildlife_false_alarm(root):
    """Dog barking must occur in some negative scenarios (bark != wildlife)."""
    barks = 0
    for seed in range(5):
        w, sc, _ = _world(root, "s04_hard_negative", seed); _run(w, sc)
        barks += sum(1 for t in w.transitions if t["agent"] == "dog1" and t["to"] == "BARK")
    assert barks > 0


def test_deterrence_makes_boar_retreat_early(root):
    w, sc, _ = _world(root, "s01_boar_only")
    for i in range(int(sc["duration_s"] / 0.5)):
        w.step(i * .5, .5, deterrence=(80 < i * .5 < 120))
    t_retreat = next(t["t"] for t in w.transitions if t["to"] == "RETREAT")
    assert t_retreat < 130
