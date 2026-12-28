"""Decision logic shared by the server (Keras) and the Raspberry Pi (TFLite). Pure numpy, no TensorFlow.

It mirrors the notebook exactly:
  1. average the three models' class probabilities (equal weights, soft voting)
  2. multiply the glioma probability by `glioma_weight` and renormalise
  3. predicted class = argmax of that; confidence = its probability
  4. uncertain = confidence < threshold  OR  the three models do not all predict the same class

`glioma_weight` and `threshold` are chosen on VALIDATION data in the notebook and stored in
models/ensemble_config.json. Keep this file in sync with the notebook's uncertainty cell.
"""
from collections import Counter

import numpy as np


def class_weights(class_names, glioma_weight):
    w = np.ones(len(class_names), dtype=np.float64)
    if "glioma" in class_names:
        w[class_names.index("glioma")] = float(glioma_weight)
    return w


def weighted_probs(mean_probs, class_names, glioma_weight):
    """mean_probs: (C,) or (N,C). Returns the glioma-weighted, renormalised probabilities (same shape)."""
    q = np.asarray(mean_probs, dtype=np.float64) * class_weights(class_names, glioma_weight)
    return q / q.sum(axis=-1, keepdims=True)


def decide(per_model, class_names, glioma_weight=1.0, threshold=0.60, names=None):
    """per_model: list of (C,) probability vectors, one per backbone, for ONE image."""
    per_model = [np.asarray(p, dtype=np.float64).reshape(-1) for p in per_model]
    names = list(names) if names is not None else [f"model{i + 1}" for i in range(len(per_model))]
    probs = weighted_probs(np.mean(per_model, axis=0), class_names, glioma_weight)
    idx = int(np.argmax(probs))
    confidence = float(probs[idx])
    votes = [int(np.argmax(p)) for p in per_model]
    agreement = max(Counter(votes).values())            # size of the biggest group of models voting alike
    models_agree = agreement == len(per_model)
    reasons = []
    if confidence < threshold:
        reasons.append("low_confidence")
    if not models_agree:
        reasons.append("models_disagree")
    return {
        "index": idx,
        "predicted_class": class_names[idx],
        "confidence": confidence,
        "probabilities": {c: float(probs[i]) for i, c in enumerate(class_names)},
        "per_model": [
            {"name": n, "predicted_class": class_names[v], "confidence": float(p[v]),
             "probabilities": {c: float(p[i]) for i, c in enumerate(class_names)}}
            for n, v, p in zip(names, votes, per_model)
        ],
        "agreement": agreement,
        "n_models": len(per_model),
        "uncertain": bool(reasons),
        "uncertain_reasons": reasons,
    }
