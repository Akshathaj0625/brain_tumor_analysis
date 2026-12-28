import io
import numpy as np
import cv2
import pytest

from core import preprocessing as pp


def fake_mri(size=300, seed=0):
    """Dark background, bright 'skull' ellipse with texture, like a cropped-able MRI slice."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.uint8)
    cv2.ellipse(img, (size // 2, size // 2), (size // 3, size // 2 - 40), 0, 0, 360, (140, 140, 140), -1)
    img = np.clip(img.astype(int) + rng.integers(0, 40, img.shape) * (img > 0), 0, 255).astype(np.uint8)
    return img


def png_bytes(img):
    return cv2.imencode(".png", img)[1].tobytes()


# ---------------------------------------------------------------- preprocessing parity with training
def test_backbone_preprocess_matches_keras():
    from tensorflow.keras.applications.efficientnet import preprocess_input as eff
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mob
    from tensorflow.keras.applications.resnet_v2 import preprocess_input as res
    x = np.random.default_rng(1).integers(0, 256, (2, 224, 224, 3)).astype(np.float32)
    assert np.allclose(pp.apply_backbone_preprocess(x, "mobilenet_v2"), mob(x.copy()), atol=1e-5)
    assert np.allclose(pp.apply_backbone_preprocess(x, "resnet_v2"), res(x.copy()), atol=1e-5)
    assert np.allclose(pp.apply_backbone_preprocess(x, "efficientnet"), eff(x.copy()), atol=1e-5)


def test_preprocess_does_not_modify_input():
    x = np.full((224, 224, 3), 200, np.uint8)
    before = x.copy()
    pp.apply_backbone_preprocess(x, "mobilenet_v2")
    assert np.array_equal(x, before)


def test_crop_removes_black_margin_and_output_shape():
    img = fake_mri()
    cropped = pp.crop_brain_region(img)
    assert cropped.shape[0] < img.shape[0] and cropped.shape[1] < img.shape[1]
    out = pp.to_model_ready(img)
    assert out.shape == (224, 224, 3) and out.dtype == np.uint8


def test_crop_fallback_on_black_image():
    black = np.zeros((100, 100, 3), np.uint8)
    assert pp.crop_brain_region(black).shape == black.shape


def test_decode_rejects_garbage():
    with pytest.raises(ValueError):
        pp.decode_image(b"not an image")


# ---------------------------------------------------------------- ensemble + XAI
@pytest.fixture(scope="module")
def ensemble(dummy_model_dir):
    from core.inference import EnsembleModel
    return EnsembleModel(dummy_model_dir)


def test_ensemble_output_is_valid(ensemble):
    r = ensemble.predict(pp.to_model_ready(fake_mri()))
    assert abs(sum(r["probabilities"].values()) - 1) < 1e-4
    assert r["predicted_class"] in ensemble.class_names
    assert 0 < r["confidence"] <= 1 and len(r["per_model"]) == 3 and 0 <= r["agreement"] <= 3


def test_glioma_weight_shifts_decision(ensemble):
    rgb = pp.to_model_ready(fake_mri())
    base = ensemble.predict(rgb)
    ensemble.glioma_weight = 1000.0
    try:
        assert ensemble.predict(rgb)["predicted_class"] == "glioma"
    finally:
        ensemble.glioma_weight = 1.0
    assert ensemble.predict(rgb)["predicted_class"] == base["predicted_class"]


def test_gradcam_files_and_not_blank(ensemble, tmp_path):
    from core import xai
    rgb = pp.to_model_ready(fake_mri())
    files = xai.gradcam_all(ensemble, rgb, 0, tmp_path, "t")
    assert set(files) == {"mobilenetv2", "efficientnetb0", "resnet50v2", "ensemble"}
    for fn in files.values():
        assert cv2.imread(str(tmp_path / fn)).shape == (224, 224, 3)
    assert all(gc.use_logits for gc in ensemble.gradcams)


def test_lime_writes_image(ensemble, tmp_path):
    from core import xai
    out = tmp_path / "lime.png"
    xai.lime_explanation(ensemble, pp.to_model_ready(fake_mri()), 0, out, num_samples=16)
    assert out.exists() and cv2.imread(str(out)).shape[:2] == (224, 224)
