"""Fixed, adaptive, maximum-score, consistency, and soft-consistency fusion methods."""
from __future__ import annotations

from typing import Mapping

from ..types import FusionResult, ModalityEvidence
from ..uncertainty.uncertainty import combined_uncertainty


def _aggregate_species(
    evs: list[ModalityEvidence],
    w: Mapping[str, float],
) -> tuple[str, float]:
    tot: dict[str, float] = {}

    for e in evs:
        s = sum(e.class_scores.values())
        if s <= 0:
            continue

        weight = float(w.get(e.modality, 0.0))

        for g, v in e.class_scores.items():
            tot[g] = tot.get(g, 0.0) + weight * v / s

    if not tot:
        return "unknown", 0.0

    z = sum(tot.values())

    if z <= 0:
        return "unknown", 0.0

    g = max(tot, key=tot.get)

    return g, tot[g] / z


def fuse(
    evidence: Mapping[str, ModalityEvidence | None],
    t: float,
    method: str,
    fcfg: Mapping,
    ucfg: Mapping,
    agree_f: float,
) -> FusionResult:
    """Fuse available sensor evidence using the selected method."""

    mods = list(fcfg["modalities"])

    active_evs = [
        e
        for m in mods
        if (e := evidence.get(m)) is not None and e.available
    ]

    active = [e.modality for e in active_evs]

    missing = [
        m for m in mods
        if m not in active
    ]

    # ------------------------------------------------------------
    # No active modalities
    # ------------------------------------------------------------
    if not active_evs:
        return FusionResult(
            t,
            fcfg["prior_p"],
            "unknown",
            0.0,
            {},
            [],
            missing,
            {},
            {},
            1.0,
            0,
            method,
        )

    # Start with an explicit weight for EVERY active modality.
    w = {
        e.modality: 0.0
        for e in active_evs
    }

    # ------------------------------------------------------------
    # Fixed fusion
    # ------------------------------------------------------------
    if method == "fixed_fusion":

        raw = {
            e.modality: float(
                fcfg["fixed_weights"][e.modality]
            )
            for e in active_evs
        }

        if fcfg.get("fixed_renormalize", True):
            total = sum(raw.values())

            if total > 0:
                w = {
                    k: v / total
                    for k, v in raw.items()
                }
        else:
            w.update(raw)

    # ------------------------------------------------------------
    # Adaptive fusion
    # ------------------------------------------------------------
    elif method == "adaptive_fusion":

        a = fcfg["adaptive"]

        raw = {
            e.modality: (
                a["trust"][e.modality]
                * max(
                    e.quality,
                    a["eps"],
                ) ** a["gamma"]
            )
            for e in active_evs
        }

        total = sum(raw.values())

        if total > 0:
            w = {
                k: v / total
                for k, v in raw.items()
            }

    # ------------------------------------------------------------
    # Maximum-score fusion
    # ------------------------------------------------------------
    elif method == "max_fusion":

        winner = max(
            active_evs,
            key=lambda e: float(e.f),
        )

        w[winner.modality] = 1.0

    # ------------------------------------------------------------
    # Consistency fusion
    # ------------------------------------------------------------
    elif method == "consistency_fusion":

        # A modality independently supports wildlife when its
        # wildlife evidence reaches agree_f.
        supporting = [
            e
            for e in active_evs
            if float(e.f) >= float(agree_f)
        ]

        # Require at least TWO supporting modalities.
        if len(supporting) >= 2:

            raw = {
                e.modality: float(
                    fcfg["fixed_weights"][e.modality]
                )
                for e in supporting
            }

            total = sum(raw.values())

            if total > 0:
                for modality, value in raw.items():
                    w[modality] = value / total

    # ------------------------------------------------------------
    # Soft consistency fusion
    # ------------------------------------------------------------
    elif method in (
        "soft_consistency_05",
        "soft_consistency_075",
    ):

        # A modality independently supports wildlife when its
        # wildlife evidence reaches agree_f.
        supporting = [
            e
            for e in active_evs
            if float(e.f) >= float(agree_f)
        ]

        # --------------------------------------------------------
        # Case 1:
        # At least TWO modalities support wildlife.
        #
        # Use normal fixed fusion weights over the supporting
        # modalities.
        # --------------------------------------------------------
        if len(supporting) >= 2:

            raw = {
                e.modality: float(
                    fcfg["fixed_weights"][e.modality]
                )
                for e in supporting
            }

            total = sum(raw.values())

            if total > 0:
                for modality, value in raw.items():
                    w[modality] = value / total

        # --------------------------------------------------------
        # Case 2:
        # Fewer than TWO modalities support wildlife.
        #
        # Do NOT completely suppress the strongest evidence.
        # Instead retain a predefined fraction.
        # --------------------------------------------------------
        else:

            if method == "soft_consistency_05":
                retention = 0.50
            else:
                retention = 0.75

            winner = max(
                active_evs,
                key=lambda e: float(e.f),
            )

            w[winner.modality] = retention

    # ------------------------------------------------------------
    # Invalid method
    # ------------------------------------------------------------
    else:
        raise ValueError(
            f"unknown fusion method {method!r}"
        )

    # ------------------------------------------------------------
    # Final safety normalization
    #
    # Guarantees every active modality has a weight.
    # ------------------------------------------------------------
    w = {
        e.modality: float(
            w.get(e.modality, 0.0)
        )
        for e in active_evs
    }

    # ------------------------------------------------------------
    # Fused wildlife probability
    # ------------------------------------------------------------
    p = sum(
        w[e.modality] * float(e.f)
        for e in active_evs
    )

    p = min(
        max(p, 0.0),
        1.0,
    )

    # ------------------------------------------------------------
    # Per-modality evidence
    # ------------------------------------------------------------
    f = {
        e.modality: float(e.f)
        for e in active_evs
    }

    # ------------------------------------------------------------
    # Per-modality quality
    # ------------------------------------------------------------
    q = {
        e.modality: float(e.quality)
        for e in active_evs
    }

    # ------------------------------------------------------------
    # Uncertainty
    # ------------------------------------------------------------
    u = combined_uncertainty(
        p,
        list(f.values()),
        [
            w[m]
            for m in f
        ],
        list(q.values()),
        len(mods),
        ucfg,
    )

    # ------------------------------------------------------------
    # Species aggregation
    # ------------------------------------------------------------
    species, conf = _aggregate_species(
        active_evs,
        w,
    )

    # ------------------------------------------------------------
    # Number of modalities supporting wildlife
    # ------------------------------------------------------------
    n_agree = sum(
        1
        for e in active_evs
        if float(e.f) >= float(agree_f)
    )

    return FusionResult(
        t,
        p,
        species,
        conf,
        w,
        active,
        missing,
        q,
        f,
        u,
        n_agree,
        method,
    )