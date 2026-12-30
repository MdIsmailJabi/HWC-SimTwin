# Experiment protocol
- Experiments: `experiments/exp0X_*/experiment.yaml` (EXP06 cross-site not implemented; EXP07 UAV later).
- Trial = scenario × degradation × seed × method. Sensor/world RNG streams depend on (seed, scenario) only, so methods and degradation levels are paired.
- Open loop by default (`closed_loop: false`): decisions are logged but do not alter the world; closed loop applies an ASSUMED deterrence effect.
- No learned models in V0.1, hence no train/test split. Any learned model must use `hwc_core.splits.group_kfold` (group = recording/session/individual/site).
- Metrics: precision, recall, macro-F1, false-alarm rate, missed-intrusion rate (event level), detection latency, AUROC, AUPRC, ECE, mean inference latency, intervention counts/false interventions. Report mean±std over seeds; do not report accuracy alone.
- Synthetic-mode numbers validate pipeline behaviour only. Never quote them as field performance.
