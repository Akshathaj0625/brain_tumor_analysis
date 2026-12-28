import numpy as np


def test_edge_tflite_matches_keras_and_writes_db(dummy_model_dir, tmp_path):
    """Convert the dummy models to dynamic-range TFLite, run the Pi code path, compare with the server ensemble."""
    import cv2
    import tensorflow as tf
    from config import BACKBONES, default_config
    from core.inference import EnsembleModel
    from core.preprocessing import to_model_ready
    from db import Database
    from edge.pi_infer import EdgeEnsemble, classify_file

    mdir = tmp_path / "m"
    mdir.mkdir()
    for spec in BACKBONES.values():
        m = tf.keras.models.load_model(dummy_model_dir / spec["file"], compile=False)
        conv = tf.lite.TFLiteConverter.from_keras_model(m)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        (mdir / spec["tflite"]).write_bytes(conv.convert())

    rng = np.random.default_rng(0)
    img = (rng.random((300, 280, 3)) * 255).astype("uint8")
    img[:, :20] = 0
    p = tmp_path / "scan.jpg"
    cv2.imwrite(str(p), img)

    edge = EdgeEnsemble(mdir, threads=1)
    keras_res = EnsembleModel(dummy_model_dir).predict(to_model_ready(img))
    cfg = default_config()
    cfg.update(UPLOAD_DIR=tmp_path / "up")
    db = Database(tmp_path / "e.db")
    pid, res = classify_file(p, edge, db, cfg)

    a = np.array([res["probabilities"][c] for c in edge.class_names])
    b = np.array([keras_res["probabilities"][c] for c in edge.class_names])
    assert np.abs(a - b).max() < 0.05
    row = db.get_prediction(pid)
    assert row["synced"] == 0 and row["lime_status"] == "skipped"
    assert db.user_by_email("device@local")["password_hash"] == "!disabled!"
