import numpy as np, pytest, soundfile as sf, yaml
from hwc_core.audio_bank import AudioBank, AudioBankError
from hwc_core.config import load_experiment
from hwc_core.rng import make_rngs
from hwc_core.scene import SimScene
from hwc_core.config import load_degradation, load_scenario


def _bank_dir(tmp_path, source_type, sr=22050, license_=None):
    x = np.random.default_rng(0).standard_normal(sr * 2) * 0.1
    sf.write(tmp_path / "boar.wav", x, sr)
    e = {"id": "fixture_boar", "path": "boar.wav", "species": "wild_boar", "source_type": source_type}
    if license_: e["license"] = license_
    (tmp_path / "m.yaml").write_text(yaml.safe_dump({"clips": [e]}))
    return tmp_path / "m.yaml"


def test_load_resamples_normalises_and_records_provenance(tmp_path):
    bank = AudioBank.load(_bank_dir(tmp_path, "synthetic"), tmp_path, 16000)
    c = bank.get("fixture_boar")
    assert c.orig_sr == 22050 and abs(np.sqrt(np.mean(c.samples ** 2)) - 1) < 1e-3
    p = bank.provenance()[0]
    assert p["license"] == "unknown" and p["sample_rate_original"] == 22050 and "resample_poly 22050->16000" in p["processing_history"]


def test_invalid_source_type_rejected(tmp_path):
    with pytest.raises(AudioBankError):
        AudioBank.load(_bank_dir(tmp_path, "made_up"), tmp_path, 16000)


def test_require_real_rejects_synthetic_labelled_bank_in_hybrid(root, tmp_path):
    """A synthetic-labelled clip must not silently satisfy a real-data mode for species lacking real clips."""
    cfg = load_experiment(root / "experiments/exp03_adaptive_fusion/experiment.yaml", root)
    cfg["audio"].update(use_bank=True, require_real=True, allow_synthetic_fallback=False)
    bank = AudioBank.load(_bank_dir(tmp_path, "synthetic"), tmp_path, 16000)
    sc = load_scenario("s02_boar_with_dog", root); deg = load_degradation("clean", root)
    scene = SimScene(cfg, sc, deg, make_rngs(0, sc["name"]), bank)
    with pytest.raises(AudioBankError):  # the dog has no clip in the bank
        for i in range(scene.n_steps):
            scene.step(i, False)


def test_bank_clip_is_injected_and_logged_with_source_type(root, tmp_path):
    cfg = load_experiment(root / "experiments/exp03_adaptive_fusion/experiment.yaml", root)
    cfg["audio"].update(use_bank=True, require_real=False, allow_synthetic_fallback=True)
    bank = AudioBank.load(_bank_dir(tmp_path, "synthetic"), tmp_path, 16000)
    sc = load_scenario("s01_boar_only", root); deg = load_degradation("clean", root)
    scene = SimScene(cfg, sc, deg, make_rngs(0, sc["name"]), bank)
    for i in range(scene.n_steps):
        scene.step(i, False)
    assert any(x["clip_id"] == "fixture_boar" and x["source_type"] == "synthetic" for x in scene.injections)
