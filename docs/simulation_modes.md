# Simulation modes
- **synthetic** (`configs/modes/synthetic.yaml`): all signals generated (band-limited noise calls, vibration model, RGB observation model). Implemented, tested.
- **hybrid**: real audio clips from `assets/audio_bank/manifest.yaml` + simulated world/vibration/RGB. Implemented; `require_real` enforced; **not exercised with real recordings** (none available). Tested only with a fixture labelled `synthetic`.
- **replay**: real recordings placed on a timeline (`kind: replay` scenarios), audio-only, ground truth from user annotations. Implemented (`ReplayScene`); **not run on real data**.
Every injected clip is logged with `source_type` in `audio_injections.csv` and summarised in `run_manifest.json`.
