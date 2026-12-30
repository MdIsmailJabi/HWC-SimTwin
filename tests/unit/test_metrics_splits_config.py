import numpy as np
import pytest
from hwc_core import metrics as M
from hwc_core.config import config_hash, deep_merge
from hwc_core.splits import group_kfold


def test_auroc_perfect_and_random_tie():
    y = np.array([0, 0, 1, 1]); assert M.auroc(y, np.array([.1, .2, .8, .9])) == 1.0
    assert M.auroc(y, np.full(4, .5)) == 0.5


def test_auprc_perfect():
    assert M.auprc(np.array([0, 1, 0, 1]), np.array([.1, .9, .2, .8])) == 1.0


def test_ece_perfectly_confident_and_correct_is_zero():
    assert M.ece(np.array([1, 0, 1, 0]), np.array([1.0, 0.0, 1.0, 0.0])) == 0.0


def test_event_metrics_latency_and_false_alarm():
    y = np.array([0, 0, 1, 1, 1, 0, 0, 0])
    pred = np.array([0, 0, 0, 1, 1, 0, 1, 0])
    e = M.event_metrics(y, pred, dt=0.5)
    assert e["n_events"] == 1 and e["n_detected"] == 1
    assert e["detection_latency_s"] == pytest.approx(0.5) and e["false_alarm_events"] == 1


def test_missed_event():
    e = M.event_metrics(np.array([0, 1, 1, 0]), np.zeros(4), 1.0)
    assert e["missed_intrusion_rate"] == 1.0


def test_false_intervention_counted():
    y = np.zeros(20); assert M.intervention_metrics([2.0], y, 0.5, 2.0)["n_false_interventions"] == 1


def test_group_kfold_has_no_group_leakage():
    groups = ["a", "a", "b", "b", "c", "c", "d"]
    for tr, te in group_kfold(groups, 2, seed=1):
        assert not ({groups[i] for i in tr} & {groups[i] for i in te})


def test_deep_merge_and_hash_stable():
    a = deep_merge({"x": {"y": 1, "z": 2}}, {"x": {"y": 3}})
    assert a == {"x": {"y": 3, "z": 2}} and config_hash(a) == config_hash({"x": {"z": 2, "y": 3}})
