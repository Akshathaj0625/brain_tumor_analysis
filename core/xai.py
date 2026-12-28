"""Explanations: Grad-CAM per model + averaged ensemble map, and LIME on the ensemble."""
import cv2
import numpy as np


class GradCam:
    """Grad-CAM on the last feature map before global average pooling.

    Uses the pre-softmax score of the head when possible. Gradients of a saturated
    softmax are ~0 and produce blank maps; gradients of the logit do not.
    """

    def __init__(self, model):
        import tensorflow as tf
        self.tf = tf
        self.model = model
        self.layer_name = self._feature_layer_name(model)
        head = model.layers[-1]
        self.use_logits = (isinstance(head, tf.keras.layers.Dense)
                           and getattr(head.activation, "__name__", "") == "softmax"
                           and len(model.layers) >= 2)
        if self.use_logits:
            self.W, self.b = [tf.constant(w) for w in head.get_weights()]
            outputs = [model.get_layer(self.layer_name).output, model.layers[-2].output]
        else:
            outputs = [model.get_layer(self.layer_name).output, model.output]
        self.feat_model = tf.keras.Model(model.inputs, outputs)

    @staticmethod
    def _feature_layer_name(model):
        import tensorflow as tf
        for i, layer in enumerate(model.layers):
            if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D) and i > 0:
                return model.layers[i - 1].name
        raise ValueError("No GlobalAveragePooling2D layer found; cannot place Grad-CAM.")

    def heatmap(self, x, class_index):
        """x: preprocessed float32 batch of 1. Returns a (h,w) map in [0,1]."""
        tf = self.tf
        with tf.GradientTape() as tape:
            conv, out = self.feat_model(tf.cast(x, tf.float32), training=False)
            scores = (tf.matmul(out, self.W) + self.b) if self.use_logits else out
            target = scores[:, class_index]
        grads = tape.gradient(target, conv)
        weights = tf.reduce_mean(grads, axis=(0, 1, 2))
        heat = tf.maximum(tf.reduce_sum(conv[0] * weights, axis=-1), 0)
        m = tf.reduce_max(heat)
        return (heat / (m + 1e-8)).numpy()


def overlay_heatmap(rgb_uint8, heat, alpha=0.4):
    h = cv2.resize(heat.astype(np.float32), (rgb_uint8.shape[1], rgb_uint8.shape[0]))
    colour = cv2.applyColorMap(np.uint8(255 * np.clip(h, 0, 1)), cv2.COLORMAP_JET)   # BGR
    base = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
    return cv2.addWeighted(base, 1 - alpha, colour, alpha, 0)                      # BGR


def gradcam_all(ensemble, rgb_uint8, class_index, out_dir, stem):
    """Writes one overlay per model and one for the mean map. Returns {kind: filename}."""
    from core.preprocessing import apply_backbone_preprocess
    out_dir.mkdir(parents=True, exist_ok=True)
    files, maps = {}, []
    with ensemble._lock:
        for name, kind, gc in zip(ensemble.names, ensemble.preprocess_kinds, ensemble.gradcams):
            heat = gc.heatmap(apply_backbone_preprocess(rgb_uint8, kind), class_index)
            maps.append(cv2.resize(heat, (224, 224)))
            fn = f"{stem}_gradcam_{name}.png"
            cv2.imwrite(str(out_dir / fn), overlay_heatmap(rgb_uint8, heat))
            files[name] = fn
    mean = np.mean(maps, axis=0)
    mean = mean / (mean.max() + 1e-8)
    fn = f"{stem}_gradcam_ensemble.png"
    cv2.imwrite(str(out_dir / fn), overlay_heatmap(rgb_uint8, mean))
    files["ensemble"] = fn
    return files


def lime_explanation(ensemble, rgb_uint8, class_index, out_path, num_samples=1000, seed=42):
    """LIME on the whole ensemble (same decision path as /predict)."""
    from lime import lime_image
    from skimage.segmentation import mark_boundaries

    def predict_fn(batch):
        return ensemble.decision_probs(np.asarray(batch, dtype=np.float32))

    explainer = lime_image.LimeImageExplainer(random_state=seed)
    exp = explainer.explain_instance(
        rgb_uint8.astype("double"), predict_fn, labels=(class_index,), hide_color=0,
        num_samples=num_samples, batch_size=64, random_seed=seed)
    tmp, mask = exp.get_image_and_mask(class_index, positive_only=True, num_features=5, hide_rest=False)
    img = (mark_boundaries(tmp.astype("uint8") / 255.0, mask) * 255).astype("uint8")
    cv2.imwrite(str(out_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
