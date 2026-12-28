"""The shipped configs must be consistent with each other and with how they were chosen."""
import json
from pathlib import Path

MODELS = Path(__file__).resolve().parent.parent / "models"
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]


def _configs():
    return {json.loads(p.read_text())["source_seed"]: json.loads(p.read_text()) for p in (MODELS / "configs").glob("seed*.json")}


def test_every_seed_config_is_complete_and_sane():
    cfgs = _configs()
    assert sorted(cfgs) == [1, 2, 42]
    for seed, c in cfgs.items():
        assert c["classes"] == CLASSES
        assert 1.0 <= c["glioma_weight"] <= 5.0 and 0.3 <= c["uncertain_threshold"] <= 0.99
        assert 0.9 < c["validation_ensemble_accuracy"] < 1.0 and c["tensorflow_version"].startswith("2.")
        rm = c["reported_metrics"]
        assert rm["glioma_recall_weighted"] > rm["glioma_recall_plain"]
        assert rm["flagged_percent_at_threshold"] < 25


def test_active_config_is_the_seed_with_the_best_validation_accuracy():
    cfgs = _configs()
    best = max(cfgs.values(), key=lambda c: c["validation_ensemble_accuracy"])
    active = json.loads((MODELS / "ensemble_config.json").read_text())
    assert active == best, "ensemble_config.json should be the seed chosen on validation accuracy"
    assert json.loads((MODELS / "ensemble_config.example.json").read_text()) == active
