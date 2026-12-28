"""Loads the three tuned models and produces the soft-voting ensemble decision."""
import hashlib
import json
import threading
from pathlib import Path

import numpy as np

from config import BACKBONES, DEFAULT_CLASS_NAMES
from core.decision import decide, weighted_probs
from core.preprocessing import apply_backbone_preprocess


class ModelFilesMissing(RuntimeError):
    def __init__(self, missing):
        self.missing = list(missing)
        super().__init__("Missing model files: " + ", ".join(self.missing))


class EnsembleModel:
    """Soft voting over MobileNetV2, EfficientNetB0 and ResNet50V2 (equal weights).

    models/ensemble_config.json (optional) may contain:
      {"version": "...", "glioma_weight": 1.0, "uncertain_threshold": 0.6,
       "classes": [...], "reported_metrics": {...}}
    (see models/configs/ for the values chosen on validation data for each trained seed)
    glioma_weight > 1 boosts the glioma probability before the decision (choose it on validation data only).
    """

    def __init__(self, model_dir, uncertain_threshold=0.60):
        import tensorflow as tf  # imported here so tests of other modules stay light

        self.model_dir = Path(model_dir)
        cfg_file = self.model_dir / "ensemble_config.json"
        self.config = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
        cls_file = self.model_dir / "class_names.json"
        self.class_names = (json.loads(cls_file.read_text()) if cls_file.exists()
                            else self.config.get("classes", DEFAULT_CLASS_NAMES))
        self.uncertain_threshold = float(self.config.get("uncertain_threshold", uncertain_threshold))
        self.glioma_weight = float(self.config.get("glioma_weight", 1.0))

        missing = [spec["file"] for spec in BACKBONES.values() if not (self.model_dir / spec["file"]).exists()]
        if missing:
            raise ModelFilesMissing(missing)

        self.names, self.models, self.preprocess_kinds = [], [], []
        for name, spec in BACKBONES.items():
            self.names.append(name)
            self.models.append(tf.keras.models.load_model(self.model_dir / spec["file"], compile=False))
            self.preprocess_kinds.append(spec["preprocess"])

        self._lock = threading.Lock()   # TF models are not safe to call from two threads at once
        h = hashlib.sha1()
        for spec in BACKBONES.values():
            p = self.model_dir / spec["file"]
            h.update(f"{p.name}:{p.stat().st_size}".encode())
        self.version = self.config.get("version") or h.hexdigest()[:8]

        from core.xai import GradCam
        self.gradcams = [GradCam(m) for m in self.models]

    # ------------------------------------------------------------------ prediction
    def model_probs(self, rgb) -> list:
        """Per-model class probabilities for rgb (H,W,3) or (N,H,W,3) in 0-255. Returns list of (N,4)."""
        outs = []
        with self._lock:
            for m, kind in zip(self.models, self.preprocess_kinds):
                outs.append(m.predict(apply_backbone_preprocess(rgb, kind), batch_size=32, verbose=0))
        return outs

    def decision_probs(self, rgb) -> np.ndarray:
        """Ensemble probabilities after optional glioma weighting, renormalised. Shape (N,4). Used by LIME too."""
        mean = np.mean(self.model_probs(rgb), axis=0)
        return weighted_probs(mean, self.class_names, self.glioma_weight)

    def predict(self, rgb_uint8) -> dict:
        """Same rule as the notebook (see core/decision.py)."""
        per_model = [p[0] for p in self.model_probs(rgb_uint8)]
        return decide(per_model, self.class_names, self.glioma_weight, self.uncertain_threshold, self.names)

    def info(self) -> dict:
        return {
            "version": self.version,
            "classes": self.class_names,
            "models": self.names,
            "ensemble": "soft voting (equal weights) + glioma weight",
            "glioma_weight": self.glioma_weight,
            "uncertain_threshold": self.uncertain_threshold,
            "uncertain_rule": self.config.get("uncertain_rule", "confidence below threshold or the models disagree"),
            "source_seed": self.config.get("source_seed"),
            "tensorflow_version": self.config.get("tensorflow_version"),
            "reported_metrics": self.config.get("reported_metrics", {}),
        }
