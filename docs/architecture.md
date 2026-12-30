# Architecture (V0.1)

Data flow per 0.5 s window:

`SimScene | ReplayScene` → raw audio / vibration / RGB-observation → sensor degradation (dropout, failure windows) → per-modality **evidence estimator** (provisional band-energy; vision = observation-model noisy-OR) → transport degradation (packet loss, latency) → **fusion** (audio_only / vibration_only / rgb_only / fixed_fusion / adaptive_fusion) → **uncertainty** → **decision state machine** → logs.

Layers: `hwc_core` (world, sensors, scene, decision, metrics, runner) and `hwc_ai` (evidence, fusion, uncertainty, edge timing) are ROS-free and unit-tested. `src/ros2_ws` holds interface definitions only (unbuilt); node wrappers are future work.

Evidence class: **engineering implementation**. Fusion formula F = Σ w_m f_m is standard weighted averaging, not a novelty claim. Novelty requires a literature audit (not done).
