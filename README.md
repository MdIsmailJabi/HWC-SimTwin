# HWC-SimTwin (V0.1)

Research instrument for adaptive, uncertainty-aware multimodal inference of wildlife intrusion (boar-first) under noisy, missing and conflicting sensing. Simulation results are **simulated**; nothing here is field evidence.

## Install and run
```bash
pip install -e ".[dev]"
pytest -q
hwc-sim run experiments/exp03_adaptive_fusion/experiment.yaml --root .   # writes results/runs/<run_id>/
```

## Status (honest)
| Component | Status |
|---|---|
| Config, provenance, seeded RNG, run manifests | implemented, tested |
| World + animal/dog/distractor state machines | implemented, tested (assumed parameters) |
| Audio bank + replay/hybrid/synthetic modes | implemented; **never run on real recordings** |
| Vibration model, RGB **observation model** (not rendered) | implemented, provisional |
| Evidence estimators | provisional band-energy stand-ins, **not trained models** |
| Fixed / adaptive fusion, uncertainty, decision FSM | implemented, tested |
| Degradation (SNR, dropout, failure windows, packet loss, latency, occlusion) | implemented, tested |
| Metrics + logger + EXP01–EXP05 configs | implemented |
| ROS 2 interfaces (msgs), Gazebo world | written, **unbuilt / untested** |
| ROS 2 nodes, Gazebo camera bridge, RViz | **not implemented** |
| PX4/UAV, thermal, federated, RL | out of V0.1 scope |

License: MIT. Third-party PX4 goes under `third_party/` (not vendored).
