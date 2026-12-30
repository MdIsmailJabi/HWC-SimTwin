"""Experiment runner: (scenario Ã— degradation Ã— seed Ã— method) trials, logging, manifest."""
from __future__ import annotations
import json
import platform
import subprocess
import sys
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from hwc_ai.edge.profile import timed
from hwc_ai.evidence import BandEvidenceEstimator, vision_evidence
from hwc_ai.fusion.fusers import fuse
from hwc_ai.types import FusionResult, ModalityEvidence
from . import __version__, metrics as M
from .audio_bank import AudioBank
from .config import config_hash, deep_merge, load_degradation, load_experiment, load_scenario
from .decision import DecisionEngine
from .rng import make_rngs
from .scene import ReplayScene, SimScene
METHODS = (
    "audio_only",
    "vibration_only",
    "rgb_only",
    "fixed_fusion",
    "adaptive_fusion",
    "max_fusion",
    "consistency_fusion",
    "soft_consistency_05",
    "soft_consistency_075",
)
SINGLE = {
    "audio_only": "audio",
    "vibration_only": "vibration",
    "rgb_only": "vision",
}
MODS = ("audio", "vibration", "vision")
class Degrader:
    """Sensor-level (dropout, failure windows) and transport-level (packet loss, latency)."""
    def __init__(
        self,
        deg: dict,
        rng: np.random.Generator,
        dt: float,
    ):
        self.d, self.rng, self.dt = deg, rng, dt
        self.buf = {m: deque() for m in MODS}
    def sensor_up(self, m: str, i: int) -> bool:
        d = self.d[m]
        t = i * self.dt
        if any(a <= t < b for a, b in d["failure_windows_s"]):
            return False
        return not (self.rng.random() < d["dropout_prob"])
    def transport(
        self,
        m: str,
        i: int,
        ev: ModalityEvidence | None,
    ) -> ModalityEvidence | None:
        d = self.d[m]
        self.buf[m].append(ev)
        L = int(d["latency_steps"])
        out = self.buf[m].popleft() if len(self.buf[m]) > L else None
        if out is not None and self.rng.random() < d["packet_loss_prob"]:
            return None
        return out
def _estimators(cfg: dict):
    dt = cfg["sim"]["dt_s"]
    wild = cfg["wild_groups"]
    ev = cfg["evidence"]
    return {
        "audio": BandEvidenceEstimator(
            "audio",
            cfg["audio"]["fs_proc"],
            ev["audio"],
            wild,
            int(round(dt * cfg["audio"]["fs_proc"])),
        ),
        "vibration": BandEvidenceEstimator(
            "vibration",
            cfg["vibration"]["fs"],
            ev["vibration"],
            wild,
            int(round(dt * cfg["vibration"]["fs"])),
        ),
    }
def run_pass(
    cfg: dict,
    scenario: dict,
    deg: dict,
    seed: int,
    method: str,
    bank: AudioBank | None,
    closed_loop: bool,
    suspect_hold_steps: int | None = None,
    confirm_steps: int | None = None,
) -> dict:
    """One method over one (scenario, degradation, seed). Streams are method-independent in open loop."""
    rngs = make_rngs(seed, scenario["name"])
    dt = float(cfg["sim"]["dt_s"])
    scene = (
        ReplayScene if scenario["kind"] == "replay" else SimScene
    )(cfg, scenario, deg, rngs, bank)
    est = _estimators(cfg)
    degr = Degrader(
        deg,
        rngs["degradation"],
        dt,
    )
    fused = method in (
        "fixed_fusion",
        "adaptive_fusion",
        "max_fusion",
        "consistency_fusion",
        "soft_consistency_05",
        "soft_consistency_075",
    )
    decision_cfg = dict(cfg["decision"])
    if suspect_hold_steps is not None:
        decision_cfg["suspect_hold_steps"] = suspect_hold_steps
    if confirm_steps is not None:
        decision_cfg["confirm_steps"] = confirm_steps
    engine = DecisionEngine(decision_cfg) if fused else None
    prior = cfg["metrics"]["prior_p"]
    thr = cfg["metrics"]["detection_threshold"]
    rows = []
    lat_rows = []
    health = []
    for i in range(scene.n_steps):
        t = i * dt
        obs = scene.step(
            i,
            bool(
                engine
                and closed_loop
                and engine.intervention_active
            ),
        )
        local: dict[str, ModalityEvidence | None] = {
            m: None
            for m in MODS
        }
        lat = {}
        if obs.audio is not None and degr.sensor_up(
            "audio",
            i,
        ):
            local["audio"], lat["audio"] = timed(
                est["audio"].update,
                obs.audio,
                t,
            )
        if obs.vibration is not None and degr.sensor_up(
            "vibration",
            i,
        ):
            local["vibration"], lat["vibration"] = timed(
                est["vibration"].update,
                obs.vibration,
                t,
            )
        if obs.vision is not None and degr.sensor_up(
            "vision",
            i,
        ):
            local["vision"], lat["vision"] = timed(
                vision_evidence,
                obs.vision.detections,
                obs.vision.visibility,
                t,
                cfg["evidence"]["vision"]["idle_f"],
                cfg["wild_groups"],
            )
        recv = {
            m: degr.transport(
                m,
                i,
                local[m],
            )
            for m in MODS
        }
        row = {
            "step": i,
            "t": t,
            "gt_intrusion": int(obs.gt_intrusion),
        }
        for m in MODS:
            e = recv[m]
            row[f"f_{m}"] = (
                e.f if e else np.nan
            )
            row[f"q_{m}"] = (
                e.quality if e else np.nan
            )
            health.append(
                {
                    "step": i,
                    "t": t,
                    "modality": m,
                    "sensor_up": int(
                        local[m] is not None
                    ),
                    "delivered": int(
                        e is not None
                    ),
                    "quality": (
                        e.quality
                        if e
                        else np.nan
                    ),
                }
            )
        if fused:
            (res, fl) = timed(
                fuse,
                recv,
                t,
                method,
                cfg["fusion"],
                cfg["uncertainty"],
                decision_cfg["agree_f"],
            )
            state = engine.step(
                i,
                t,
                res,
            )
            row.update(
                p_wild=res.p_wild,
                uncertainty=res.uncertainty,
                species=res.species,
                species_conf=res.species_conf,
                active="|".join(res.active),
                missing="|".join(res.missing),
                state=state,
                **{
                    f"w_{m}": res.weights.get(
                        m,
                        np.nan,
                    )
                    for m in MODS
                },
            )
            lat["fusion"] = fl
        else:
            e = recv[SINGLE[method]]
            top = (
                max(
                    e.class_scores,
                    key=e.class_scores.get,
                )
                if (
                    e
                    and e.class_scores
                )
                else "unknown"
            )
            row.update(
                p_wild=(
                    e.f
                    if e
                    else prior
                ),
                uncertainty=np.nan,
                species=top,
                species_conf=np.nan,
                active=(
                    SINGLE[method]
                    if e
                    else ""
                ),
                missing=(
                    ""
                    if e
                    else SINGLE[method]
                ),
                state="NA",
            )
        rows.append(row)
        lat_rows.append(
            {
                "step": i,
                "t": t,
                **{
                    f"ms_{k}": v
                    for k, v in lat.items()
                },
            }
        )
    df = pd.DataFrame(rows)
    y = df["gt_intrusion"].to_numpy()
    p = df["p_wild"].to_numpy()
    pred = p >= thr
    out = {
        **M.step_metrics(
            y,
            pred,
        ),
        **M.event_metrics(
            y,
            pred,
            dt,
        ),
        "auroc": M.auroc(
            y,
            p,
        ),
        "auprc": M.auprc(
            y,
            p,
        ),
        "ece": M.ece(
            y,
            p,
            cfg["metrics"]["ece_bins"],
        ),
        "mean_infer_ms": float(
            np.nanmean(
                pd.DataFrame(
                    lat_rows
                )
                .drop(
                    columns=[
                        "step",
                        "t",
                    ]
                )
                .to_numpy(
                    dtype=float
                )
            )
        ),
    }
    if engine:
        onsets = [
            tr.t
            for tr in engine.transitions
            if (
                tr.to_state == "INTERVENE"
                and tr.from_state == "CONFIRMED"
            )
        ]
        out.update(
            M.intervention_metrics(
                onsets,
                y,
                dt,
                cfg["metrics"][
                    "intervention_gt_grace_s"
                ],
            )
        )
    return {
        "df": df,
        "lat": pd.DataFrame(
            lat_rows
        ),
        "health": pd.DataFrame(
            health
        ),
        "metrics": out,
        "decisions": [
            tr.__dict__
            for tr in engine.transitions
        ]
        if engine
        else [],
        "agent_transitions": scene.transitions,
        "injections": scene.injections,
    }
def _git(root: Path) -> dict:
    try:
        c = subprocess.run(
            [
                "git",
                "rev-parse",
                "HEAD",
            ],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        d = bool(
            subprocess.run(
                [
                    "git",
                    "status",
                    "--porcelain",
                ],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
        return {
            "commit": c,
            "dirty": d,
        }
    except (
        subprocess.CalledProcessError,
        FileNotFoundError,
    ):
        return {
            "commit": None,
            "dirty": None,
        }
def run_experiment(
    exp_path: Path,
    root: Path,
    out_root: Path | None = None,
    run_id: str | None = None,
) -> Path:
    cfg = load_experiment(
        exp_path,
        root,
    )
    bad = [
        m
        for m in cfg["methods"]
        if m not in METHODS
    ]
    if bad:
        raise ValueError(
            f"unknown methods {bad}"
        )
    scenarios = {
        n: load_scenario(
            n,
            root,
        )
        for n in cfg["scenarios"]
    }
    degs = {
        n: load_degradation(
            n,
            root,
        )
        for n in cfg["degradations"]
    }
    cfg["_resolved"] = {
        "scenarios": scenarios,
        "degradations": degs,
    }
    chash = config_hash(cfg)
    bank = None
    if cfg["audio"]["use_bank"]:
        bank = AudioBank.load(
            root / cfg["audio"]["bank_manifest"],
            root,
            int(
                cfg["audio"]["fs_proc"]
            ),
        )
    created = datetime.now(
        timezone.utc
    )
    run_id = (
        run_id
        or f"{cfg['experiment_id']}-"
        f"{created:%Y%m%dT%H%M%SZ}-"
        f"{chash[:8]}"
    )
    run_dir = (
        out_root
        or root / "results" / "runs"
    ) / run_id
    run_dir.mkdir(
        parents=True,
        exist_ok=False,
    )
    (
        run_dir / "config_snapshot.yaml"
    ).write_text(
        yaml.safe_dump(
            cfg,
            sort_keys=True,
        )
    )
    preds = []
    lats = []
    healths = []
    trial_m = []
    dec_rows = []
    scen_log = []
    inj_rows = []
    for sname, sc in scenarios.items():
        for dname, dg in degs.items():
            for seed in cfg["seeds"]:
                for k, method in enumerate(
                    cfg["methods"]
                ):
                    decision_overrides = cfg.get("decision_overrides", {})
                    supported_overrides = {"suspect_hold_steps", "confirm_steps"}
                    unsupported = set(decision_overrides) - supported_overrides
                    if unsupported:
                        raise ValueError(
                            f"Unsupported decision_overrides: {sorted(unsupported)}"
                        )
                    if len(decision_overrides) > 1:
                        raise ValueError(
                            "Sweep one decision override at a time; "
                            "multiple override keys would require a Cartesian-product sweep."
                        )

                    hold_override = "suspect_hold_steps" in decision_overrides
                    confirm_override = "confirm_steps" in decision_overrides
                    hold_values = (
                        decision_overrides["suspect_hold_steps"]
                        if hold_override
                        else [None]
                    )
                    confirm_values = (
                        decision_overrides["confirm_steps"]
                        if confirm_override
                        else [None]
                    )

                    for hold_steps in hold_values:
                        for confirm_n in confirm_values:
                            r = run_pass(
                                cfg,
                                sc,
                                dg,
                                seed,
                                method,
                                bank,
                                bool(cfg["closed_loop"]),
                                hold_steps,
                                confirm_n,
                            )
                            key = {
                                "scenario": sname,
                                "degradation": dname,
                                "seed": seed,
                                "method": method,
                            }
                            if hold_override:
                                key["suspect_hold_steps"] = hold_steps
                            if confirm_override:
                                key["confirm_steps"] = confirm_n

                            preds.append(
                                r["df"].assign(
                                    **key
                                )
                            )
                            lats.append(
                                r["lat"].assign(
                                    **key
                                )
                            )
                            healths.append(
                                r["health"].assign(
                                    **key
                                )
                            )
                            trial_m.append(
                                {
                                    **key,
                                    **r["metrics"],
                                }
                            )
                            dec_rows += [
                                {
                                    **key,
                                    **d,
                                }
                                for d in r["decisions"]
                            ]
                            inj_rows += [
                                {
                                    **key,
                                    **x,
                                }
                                for x in r["injections"]
                            ]
                            scen_log.append(
                                {
                                    **key,
                                    "agent_transitions":
                                        r[
                                            "agent_transitions"
                                        ],
                                }
                            )
    P = pd.concat(
        preds,
        ignore_index=True,
    )
    P.to_csv(
        run_dir / "predictions.csv",
        index=False,
    )
    pd.concat(
        lats,
        ignore_index=True,
    ).to_csv(
        run_dir / "latency.csv",
        index=False,
    )
    pd.concat(
        healths,
        ignore_index=True,
    ).to_csv(
        run_dir / "sensor_health.csv",
        index=False,
    )
    T = pd.DataFrame(
        trial_m
    )
    T.to_csv(
        run_dir / "metrics_trials.csv",
        index=False,
    )
    group_cols = [
        "scenario",
        "degradation",
        "method",
    ]
    if "suspect_hold_steps" in T.columns:
        group_cols.append("suspect_hold_steps")
    if "confirm_steps" in T.columns:
        group_cols.append("confirm_steps")

    num = [
        c
        for c in T.columns
        if c not in set(group_cols + ["seed"])
    ]

    agg = T.groupby(group_cols)[num].agg(
        [
            "mean",
            "std",
        ]
    )

    agg.columns = [
        f"{a}_{b}"
        for a, b in agg.columns
    ]
    agg.assign(
        n_seeds=T.groupby(group_cols).size()
    ).reset_index().to_csv(
        run_dir / "metrics.csv",
        index=False,
    )
    pd.DataFrame(
        dec_rows
    ).to_csv(
        run_dir / "decision_events.csv",
        index=False,
    )
    pd.DataFrame(
        inj_rows
    ).to_csv(
        run_dir / "audio_injections.csv",
        index=False,
    )
    (
        run_dir / "scenario_log.json"
    ).write_text(
        json.dumps(
            scen_log,
            indent=1,
            default=str,
        )
    )
    inj = pd.DataFrame(
        inj_rows
    )
    manifest = {
        "run_id": run_id,
        "experiment_id": cfg["experiment_id"],
        "created_utc": created.isoformat(),
        "mode": cfg["mode"],
        "closed_loop": cfg["closed_loop"],
        "seeds": cfg["seeds"],
        "scenarios": list(scenarios),
        "degradations": list(degs),
        "methods": cfg["methods"],
        "decision_overrides": cfg.get("decision_overrides", {}),
        "config_hash_sha256": chash,
        "git": _git(root),
        "software": {
            "hwc_simtwin": __version__,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "data_provenance": {
            "audio_bank": (
                bank.provenance()
                if bank
                else []
            ),
            "audio_injections_by_source_type": (
                inj["source_type"]
                .value_counts()
                .to_dict()
                if len(inj)
                else {}
            ),
            "vibration":
                "synthetic (provisional physical model)",
            "rgb":
                "synthetic (stochastic observation model, not rendered)",
            "world":
                "synthetic (assumed behaviour parameters, uncalibrated)",
        },
        "evidence_estimator":
            "provisional_band_energy_v0 (not a trained model)",
        "disclaimers": [
            "All results are SIMULATED unless data_provenance shows real audio; even then vibration/RGB/world are synthetic.",
            "Sensor and behaviour parameters are uncalibrated assumptions.",
            "Synthetic-mode metrics validate pipeline mechanics, not real-world performance.",
        ],
    }
    (
        run_dir / "run_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=1,
            default=str,
        )
    )
    return run_dir
