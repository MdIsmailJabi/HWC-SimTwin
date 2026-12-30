"""Grouped splitting utilities. Any future learned model MUST split by group (recording /
session / individual / site), never by random windows."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def group_kfold(groups: Sequence[str], k: int, seed: int = 0) -> list[tuple[list[int], list[int]]]:
    uniq = sorted(set(groups))
    if k < 2 or k > len(uniq):
        raise ValueError(f"need 2 <= k <= n_groups ({len(uniq)}), got {k}")
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(len(uniq)))
    folds = [set() for _ in range(k)]
    for i, gi in enumerate(order):
        folds[i % k].add(uniq[gi])
    out = []
    for fold in folds:
        test = [i for i, g in enumerate(groups) if g in fold]
        train = [i for i, g in enumerate(groups) if g not in fold]
        out.append((train, test))
    return out
