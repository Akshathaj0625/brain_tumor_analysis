"""Numpy-only tests of the decision rule (no TensorFlow needed)."""
import numpy as np

from core.decision import decide, weighted_probs

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
NAMES = ["mobilenetv2", "efficientnetb0", "resnet50v2"]


def vec(g=0.0, m=0.0, n=0.0, p=0.0):
    v = np.array([g, m, n, p], float)
    return v / v.sum()


def test_all_models_agree_and_confident():
    r = decide([vec(n=0.95, m=0.05)] * 3, CLASSES, 1.0, 0.66, NAMES)
    assert r["predicted_class"] == "notumor" and r["agreement"] == 3 and not r["uncertain"]
    assert r["uncertain_reasons"] == [] and abs(sum(r["probabilities"].values()) - 1) < 1e-9


def test_low_confidence_is_flagged():
    r = decide([vec(1, 1, 1, 1.2)] * 3, CLASSES, 1.0, 0.66, NAMES)
    assert r["uncertain"] and r["uncertain_reasons"] == ["low_confidence"]


def test_model_disagreement_is_flagged_even_when_confident():
    good = vec(g=0.97, m=0.01, n=0.01, p=0.01)
    odd = vec(g=0.10, m=0.88, n=0.01, p=0.01)
    r = decide([good, good, odd], CLASSES, 1.0, 0.30, NAMES)
    assert r["agreement"] == 2 and r["uncertain"] and "models_disagree" in r["uncertain_reasons"]


def test_glioma_weight_can_flip_the_decision_and_stays_normalised():
    pm = [vec(g=0.40, m=0.45, n=0.10, p=0.05)] * 3
    assert decide(pm, CLASSES, 1.0, 0.5, NAMES)["predicted_class"] == "meningioma"
    r = decide(pm, CLASSES, 2.5, 0.5, NAMES)
    assert r["predicted_class"] == "glioma" and abs(sum(r["probabilities"].values()) - 1) < 1e-9


def test_models_that_agree_with_each_other_are_not_flagged_when_the_weight_flips_the_class():
    """Notebook rule: 'agree' means the three models agree among themselves, not with the weighted decision."""
    pm = [vec(g=0.40, m=0.55, n=0.03, p=0.02)] * 3          # all three say meningioma
    r = decide(pm, CLASSES, 2.5, 0.5, NAMES)
    assert r["predicted_class"] == "glioma" and r["agreement"] == 3 and not r["uncertain"]


def test_weighted_probs_batch_shape():
    q = weighted_probs(np.array([[0.4, 0.4, 0.1, 0.1], [0.1, 0.1, 0.1, 0.7]]), CLASSES, 2.0)
    assert q.shape == (2, 4) and np.allclose(q.sum(1), 1)


def test_server_predict_uses_the_shared_rule():
    from core.inference import EnsembleModel
    ens = EnsembleModel.__new__(EnsembleModel)
    ens.names, ens.class_names, ens.glioma_weight, ens.uncertain_threshold = NAMES, CLASSES, 2.5, 0.66
    ens.model_probs = lambda rgb: [np.array([vec(g=0.40, m=0.55, n=0.03, p=0.02)])] * 3
    r = ens.predict(np.zeros((224, 224, 3)))
    assert r == decide([vec(g=0.40, m=0.55, n=0.03, p=0.02)] * 3, CLASSES, 2.5, 0.66, NAMES)


def test_pi_predict_uses_the_shared_rule():
    from edge.pi_infer import EdgeEnsemble
    ed = EdgeEnsemble.__new__(EdgeEnsemble)
    ed.names, ed.kinds, ed.interps = NAMES, ["mobilenet_v2", "efficientnet", "resnet_v2"], [object()] * 3
    ed.class_names, ed.glioma_weight, ed.uncertain_threshold = CLASSES, 2.5, 0.66
    ed._run = lambda it, x: vec(g=0.40, m=0.55, n=0.03, p=0.02)
    r = ed.predict(np.zeros((224, 224, 3)))
    assert r == decide([vec(g=0.40, m=0.55, n=0.03, p=0.02)] * 3, CLASSES, 2.5, 0.66, NAMES)
