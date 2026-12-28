"""Check that this backend reproduces the NOTEBOOK's predictions for the trained models.

Run it once after copying the model files (needs TensorFlow, the original Kaggle Testing folder and,
ideally, the test_probs_seed<N>.npz file saved by the notebook):

    python tools/verify_models.py --testing-dir /path/to/Testing --probs test_probs_seed1.npz
    python tools/verify_models.py --testing-dir /path/to/Testing --limit 200      # quick smoke test
    python tools/verify_models.py --testing-dir /path/to/Testing --tflite         # also check the Pi models

PASS means: per-model probabilities match the notebook (same preprocessing, same files), and the ensemble
accuracy is close to the value in models/ensemble_config.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

EXTS = {".jpg", ".jpeg", ".png"}
MODEL_KEYS = {"mobilenetv2": "MobileNetV2", "efficientnetb0": "EfficientNetB0", "resnet50v2": "ResNet50V2"}


def list_test_images(root, classes):
    """Same order as Keras flow_from_directory: classes alphabetical, files sorted. Returns (paths, labels)."""
    root = Path(root)
    paths, labels = [], []
    for ci, cls in enumerate(sorted(classes)):
        folder = root / cls
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing class folder: {folder}")
        for p in sorted(folder.iterdir(), key=lambda q: q.name):
            if p.suffix.lower() in EXTS:
                paths.append(p)
                labels.append(ci)
    return paths, np.array(labels)


def compare_probs(ours, theirs):
    """ours/theirs: (N,C). Returns dict with max/mean abs difference and the share of identical argmax."""
    ours, theirs = np.asarray(ours, float), np.asarray(theirs, float)
    if ours.shape != theirs.shape:
        raise ValueError(f"shape mismatch {ours.shape} vs {theirs.shape}")
    return {"max_abs_diff": float(np.abs(ours - theirs).max()),
            "mean_abs_diff": float(np.abs(ours - theirs).mean()),
            "same_prediction": float(np.mean(ours.argmax(1) == theirs.argmax(1)))}


def accuracy(probs, y):
    return float(np.mean(np.asarray(probs).argmax(1) == y))


def check(report, name, ok, detail):
    report.append((bool(ok), name, detail))
    print(("PASS  " if ok else "FAIL  ") + name + " - " + detail)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--testing-dir", required=True, help="Kaggle 'Testing' folder (original images, class sub-folders)")
    ap.add_argument("--probs", help="test_probs_seed<N>.npz saved by the notebook (keys tuned_MobileNetV2, ...)")
    ap.add_argument("--limit", type=int, help="only use every k-th image so that about N images are used")
    ap.add_argument("--tflite", action="store_true", help="also verify the Raspberry Pi TFLite models")
    ap.add_argument("--model-dir", default=None)
    a = ap.parse_args()

    from config import default_config
    from core.decision import decide
    from core.preprocessing import decode_image, to_model_ready

    cfg = default_config()
    model_dir = Path(a.model_dir) if a.model_dir else cfg["MODEL_DIR"]
    conf_file = model_dir / "ensemble_config.json"
    config = json.loads(conf_file.read_text()) if conf_file.exists() else {}
    classes = config.get("classes", ["glioma", "meningioma", "notumor", "pituitary"])

    paths, y = list_test_images(a.testing_dir, classes)
    keep = np.arange(len(paths))
    if a.limit and a.limit < len(paths):
        keep = np.linspace(0, len(paths) - 1, a.limit).astype(int)
    imgs = np.stack([to_model_ready(decode_image(paths[i].read_bytes())) for i in keep])
    y_sub = y[keep]
    print(f"{len(keep)} images, config {config.get('version')} (seed {config.get('source_seed')}, "
          f"glioma weight {config.get('glioma_weight')}, threshold {config.get('uncertain_threshold')})")

    from core.inference import EnsembleModel
    ens = EnsembleModel(model_dir)
    per_model = ens.model_probs(imgs)                          # list of (N,4)
    mean = np.mean(per_model, axis=0)
    report = []

    for name, p in zip(ens.names, per_model):
        print(f"  {name}: accuracy {accuracy(p, y_sub):.4f}")
    plain_acc = accuracy(mean, y_sub)
    decisions = [decide([pm[i] for pm in per_model], ens.class_names, ens.glioma_weight, ens.uncertain_threshold, ens.names)
                 for i in range(len(keep))]
    pred_w = np.array([d["index"] for d in decisions])
    weighted_acc = float(np.mean(pred_w == y_sub))
    flagged = np.array([d["uncertain"] for d in decisions])
    print(f"  ensemble accuracy {plain_acc:.4f}, glioma-weighted {weighted_acc:.4f}, flagged uncertain {100 * flagged.mean():.1f}%")

    if a.probs:
        nb = np.load(a.probs)
        if not a.limit and not np.array_equal(nb["y_true"], y):
            check(report, "label order", False, "the notebook's y_true differs from this folder order")
        for key, pm, nm in zip(MODEL_KEYS, per_model, ens.names):
            theirs = nb[f"tuned_{MODEL_KEYS[key]}"][keep]
            c = compare_probs(pm, theirs)
            check(report, f"{nm} matches notebook", c["same_prediction"] >= 0.995 and c["mean_abs_diff"] < 0.01,
                  f"same prediction {100 * c['same_prediction']:.2f}%, mean |diff| {c['mean_abs_diff']:.5f}, max {c['max_abs_diff']:.4f}")
    rm = config.get("reported_metrics", {})
    if not a.limit and "tuned_ensemble_test_accuracy" in rm:
        check(report, "ensemble accuracy vs config", abs(plain_acc - rm["tuned_ensemble_test_accuracy"]) < 0.005,
              f"{plain_acc:.4f} vs reported {rm['tuned_ensemble_test_accuracy']:.4f}")
        check(report, "glioma-weighted accuracy vs config", abs(weighted_acc - rm["glioma_weighted_test_accuracy"]) < 0.005,
              f"{weighted_acc:.4f} vs reported {rm['glioma_weighted_test_accuracy']:.4f}")
    if a.limit:
        print("  (--limit used: comparing with the reported full-test accuracy is skipped)")

    if a.tflite:
        from edge.pi_infer import EdgeEnsemble
        edge = EdgeEnsemble(model_dir)
        e_pred = np.array([edge.predict(imgs[i])["index"] for i in range(len(keep))])
        e_acc = float(np.mean(e_pred == y_sub))
        check(report, "TFLite ensemble close to Keras", abs(e_acc - weighted_acc) < 0.01,
              f"TFLite {e_acc:.4f} vs Keras {weighted_acc:.4f} (glioma-weighted)")

    bad = [r for r in report if not r[0]]
    print("\nRESULT:", "ALL CHECKS PASSED" if report and not bad else ("NO COMPARISON CHECKS RUN" if not report else f"{len(bad)} CHECK(S) FAILED"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
