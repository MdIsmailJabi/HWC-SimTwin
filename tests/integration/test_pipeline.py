import json
import numpy as np, pandas as pd, pytest, yaml
from hwc_core.config import load_degradation, load_experiment, load_scenario
from hwc_core.runner import run_experiment, run_pass


@pytest.fixture(scope="module")
def cfg(root):
    return load_experiment(root / "experiments/exp03_adaptive_fusion/experiment.yaml", root)


@pytest.mark.parametrize("method", ["audio_only", "vibration_only", "rgb_only", "fixed_fusion", "adaptive_fusion"])
def test_same_seed_is_deterministic(cfg, root, method):
    sc, dg = load_scenario("s05_boar_and_cattle", root), load_degradation("clean", root)
    a = run_pass(cfg, sc, dg, 3, method, None, False)["df"]
    b = run_pass(cfg, sc, dg, 3, method, None, False)["df"]
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_differs(cfg, root):
    sc, dg = load_scenario("s01_boar_only", root), load_degradation("clean", root)
    a = run_pass(cfg, sc, dg, 0, "audio_only", None, False)["df"]
    b = run_pass(cfg, sc, dg, 1, "audio_only", None, False)["df"]
    assert not a["f_audio"].equals(b["f_audio"])


def test_vibration_unavailable_is_reported_missing(cfg, root):
    sc, dg = load_scenario("s01_boar_only", root), load_degradation("vibration_unavailable", root)
    df = run_pass(cfg, sc, dg, 0, "adaptive_fusion", None, False)["df"]
    assert df["f_vibration"].isna().all() and df["missing"].str.contains("vibration").all()


def test_noisy_audio_lowers_audio_quality(cfg, root):
    sc = load_scenario("s01_boar_only", root)
    q = {n: run_pass(cfg, sc, load_degradation(n, root), 0, "audio_only", None, False)["df"]["q_audio"].mean() for n in ("clean", "noisy_audio")}
    assert q["noisy_audio"] < q["clean"]


def test_packet_loss_and_latency_create_missing_windows(cfg, root):
    sc, dg = load_scenario("s01_boar_only", root), load_degradation("lossy_network", root)
    df = run_pass(cfg, sc, dg, 0, "adaptive_fusion", None, False)["df"]
    assert df["f_audio"].isna().mean() > 0.15 and df["f_audio"].iloc[:2].isna().all()


def test_negative_scenarios_never_intervene_in_fixed_or_adaptive(cfg, root):
    for s in ("s03_domestic_only", "s04_hard_negative"):
        for m in ("fixed_fusion", "adaptive_fusion"):
            r = run_pass(cfg, load_scenario(s, root), load_degradation("clean", root), 0, m, None, False)
            assert r["metrics"]["n_interventions"] == 0


def test_run_directory_contents_and_provenance(root, tmp_path):
    exp = yaml.safe_load((root / "experiments/exp03_adaptive_fusion/experiment.yaml").read_text())
    exp.update(scenarios=["s01_boar_only"], seeds=[0], methods=["audio_only", "adaptive_fusion"])
    p = tmp_path / "exp.yaml"; p.write_text(yaml.safe_dump(exp))
    d = run_experiment(p, root, out_root=tmp_path / "runs", run_id="unit_run")
    for f in ["run_manifest.json", "config_snapshot.yaml", "scenario_log.json", "predictions.csv", "metrics.csv",
              "metrics_trials.csv", "latency.csv", "sensor_health.csv", "decision_events.csv", "audio_injections.csv"]:
        assert (d / f).exists(), f
    m = json.loads((d / "run_manifest.json").read_text())
    assert m["mode"] == "synthetic" and m["seeds"] == [0] and "config_hash_sha256" in m
    assert set(m["data_provenance"]["audio_injections_by_source_type"]) == {"synthetic"}
    assert any("SIMULATED" in s for s in m["disclaimers"])
    with pytest.raises(FileExistsError):
        run_experiment(p, root, out_root=tmp_path / "runs", run_id="unit_run")
def test_confirm_steps_override_is_recorded_and_grouped(root, tmp_path):
    exp = yaml.safe_load(
        (root / "experiments/exp03_adaptive_fusion/experiment.yaml").read_text()
    )
    exp.update(
        scenarios=["s01_boar_only"],
        seeds=[0],
        methods=["max_fusion"],
        closed_loop=True,
        decision_overrides={"confirm_steps": [1, 2]},
    )

    config_path = tmp_path / "exp11_smoke.yaml"
    config_path.write_text(yaml.safe_dump(exp))

    run_dir = run_experiment(
        config_path,
        root,
        out_root=tmp_path / "runs",
        run_id="exp11_confirm_smoke",
    )

    trials = pd.read_csv(run_dir / "metrics_trials.csv")
    summary = pd.read_csv(run_dir / "metrics.csv")
    manifest = json.loads((run_dir / "run_manifest.json").read_text())

    assert set(trials["confirm_steps"]) == {1, 2}
    assert len(trials) == 2
    assert set(summary["confirm_steps"]) == {1, 2}
    assert summary["n_seeds"].eq(1).all()
    assert manifest["decision_overrides"]["confirm_steps"] == [1, 2]
