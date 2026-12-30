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