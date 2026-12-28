"""Input pipeline. This MUST reproduce the notebook's training pipeline exactly:

    cv2.imread (BGR) -> crop_brain_region -> cv2.resize(224) -> saved as JPEG -> loaded as RGB
    -> backbone-specific preprocess_input

Feeding raw 0-255 pixels to every model (what the old app did) gives wrong predictions.
The preprocess functions are plain numpy so the Raspberry Pi does not need TensorFlow for them.
"""
import cv2
import numpy as np

IMG_SIZE = (224, 224)


def decode_image(data: bytes) -> np.ndarray:
    """Decode uploaded bytes to a BGR array (same as cv2.imread). Raises ValueError if not an image."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise ValueError("Uploaded file is not a valid image.")
    return img


def crop_brain_region(img_bgr: np.ndarray) -> np.ndarray:
    """Same as the notebook: blur, threshold at 15, crop to the largest bright contour."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 15, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img_bgr
    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    return img_bgr[y:y + h, x:x + w]


def to_model_ready(img_bgr: np.ndarray) -> np.ndarray:
    """BGR image -> 224x224 RGB uint8, as the models saw it in training.

    The training images were written to disk as JPEG after resizing, so we repeat that
    JPEG round-trip (OpenCV default quality 95) to match the training distribution.
    """
    resized = cv2.resize(crop_brain_region(img_bgr), IMG_SIZE)
    ok, buf = cv2.imencode(".jpg", resized)
    if not ok:
        raise ValueError("Could not re-encode image.")
    resized = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def _tf_mode(x):          # MobileNetV2 and ResNet50V2: scale to [-1, 1]
    return x / 127.5 - 1.0


def _identity(x):         # EfficientNetB0 rescales inside the model (expects 0-255)
    return x


PREPROCESS = {"mobilenet_v2": _tf_mode, "resnet_v2": _tf_mode, "efficientnet": _identity}


def apply_backbone_preprocess(rgb: np.ndarray, kind: str) -> np.ndarray:
    """rgb: (H,W,3) or (N,H,W,3) in 0-255. Returns a NEW float32 batch (N,H,W,3)."""
    x = np.array(rgb, dtype=np.float32)          # always a copy
    if x.ndim == 3:
        x = x[None, ...]
    return PREPROCESS[kind](x).astype(np.float32)
