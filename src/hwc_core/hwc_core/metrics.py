"""Detection, event-level, calibration and decision metrics (numpy only)."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    m = np.concatenate([[0], mask.astype(int), [0]])
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def step_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    y, pred = y.astype(bool), pred.astype(bool)
    tp, fp = int((y & pred).sum()), int((~y & pred).sum())
    fn, tn = int((y & ~pred).sum()), int((~y & ~pred).sum())
    nan = float("nan")
    prec = tp / (tp + fp) if tp + fp else nan
    rec = tp / (tp + fn) if tp + fn else nan
    f1_pos = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else nan
    f1_neg = 2 * tn / (2 * tn + fn + fp) if 2 * tn + fn + fp else nan
    f1s = [v for v in (f1_pos, f1_neg) if v == v]
    return {"precision": prec, "recall": rec, "macro_f1": float(np.mean(f1s)) if f1s else nan,
            "false_alarm_rate": fp / (fp + tn) if fp + tn else nan, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def event_metrics(y: np.ndarray, pred: np.ndarray, dt: float) -> dict:
    y, pred = y.astype(bool), pred.astype(bool)
    ev = _runs(y); lats = []
    for s, e in ev:
        idx = np.flatnonzero(pred[s:e])
        if idx.size:
            lats.append(idx[0] * dt)
    fa_events = sum(1 for s, e in _runs(pred) if not y[s:e].any())
    n = len(ev)
    return {"n_events": n, "n_detected": len(lats), "missed_intrusion_rate": (n - len(lats)) / n if n else float("nan"),
            "detection_latency_s": float(np.mean(lats)) if lats else float("nan"), "false_alarm_events": fa_events}


def auroc(y: np.ndarray, p: np.ndarray) -> float:
    y = y.astype(bool); n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auprc(y: np.ndarray, p: np.ndarray) -> float:
    """Average precision."""
    y = y.astype(bool)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-p, kind="stable")
    ys = y[order]; tp = np.cumsum(ys); prec = tp / np.arange(1, len(ys) + 1)
    return float((prec * ys).sum() / y.sum())


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    y = y.astype(float); edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)


def intervention_metrics(onsets_t: list[float], y: np.ndarray, dt: float, grace_s: float) -> dict:
    """An intervention onset is 'false' if no intrusion was ongoing within `grace_s` before it."""
    false = 0
    for t in onsets_t:
        i = int(round(t / dt)); lo = max(0, i - int(round(grace_s / dt)))
        if not y[lo:i + 1].any():
            false += 1
    ev = _runs(y.astype(bool))
    first = (onsets_t[0] - ev[0][0] * dt) if (onsets_t and ev) else float("nan")
    return {"n_interventions": len(onsets_t), "n_false_interventions": false,
            "first_intervention_latency_s": first}
