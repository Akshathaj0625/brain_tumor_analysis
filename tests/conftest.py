import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(scope="session")
def dummy_model_dir(tmp_path_factory):
    """Randomly initialised models with the SAME architecture as the notebook (head: GAP, Dense, Dropout, Dense softmax).
    They test the plumbing (shapes, preprocessing, XAI, DB, sync), not accuracy."""
    import tensorflow as tf
    from tensorflow.keras.applications import EfficientNetB0, MobileNetV2, ResNet50V2
    from config import BACKBONES

    d = tmp_path_factory.mktemp("models")
    ctors = {"mobilenetv2": MobileNetV2, "efficientnetb0": EfficientNetB0, "resnet50v2": ResNet50V2}
    for name, spec in BACKBONES.items():
        tf.keras.utils.set_random_seed(1)
        base = ctors[name](weights=None, include_top=False, input_shape=(224, 224, 3))
        x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
        x = tf.keras.layers.Dense(16, activation="relu")(x)
        x = tf.keras.layers.Dropout(0.2)(x)
        out = tf.keras.layers.Dense(4, activation="softmax")(x)
        tf.keras.Model(base.input, out).save(d / spec["file"])
    return d


@pytest.fixture
def make_app(tmp_path, dummy_model_dir):
    from app import create_app

    def _make(**over):
        cfg = {"MODEL_DIR": dummy_model_dir, "DATA_DIR": tmp_path / "data", "DB_PATH": tmp_path / "data" / "t.db",
               "UPLOAD_DIR": tmp_path / "data" / "uploads", "RESULT_DIR": tmp_path / "data" / "results",
               "LIME_SAMPLES": 24, "TESTING": True, "SYNC_BACKEND": "file"}
        cfg.update(over)
        return create_app(cfg)
    return _make
