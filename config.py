"""Central configuration. Everything can be overridden with environment variables."""
import os
import secrets
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Order MUST match the training generators (alphabetical folder names).
DEFAULT_CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

DISPLAY_NAMES = {
    "glioma": "Glioma tumor",
    "meningioma": "Meningioma tumor",
    "notumor": "No tumor",
    "pituitary": "Pituitary tumor",
}

# One entry per backbone. 'preprocess' must match what the notebook generators used.
BACKBONES = {
    "mobilenetv2":    {"file": "mobilenetv2_tuned.keras",    "tflite": "mobilenetv2_dynq.tflite",    "preprocess": "mobilenet_v2"},
    "efficientnetb0": {"file": "efficientnetb0_tuned.keras", "tflite": "efficientnetb0_dynq.tflite", "preprocess": "efficientnet"},
    "resnet50v2":     {"file": "resnet50v2_tuned.keras",     "tflite": "resnet50v2_dynq.tflite",     "preprocess": "resnet_v2"},
}

IMG_SIZE = (224, 224)
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}


def _secret_key(data_dir: Path) -> str:
    """Use SECRET_KEY if set, else create one once and keep it in the instance folder (never in git)."""
    env = os.environ.get("SECRET_KEY")
    if env:
        return env
    data_dir.mkdir(parents=True, exist_ok=True)
    f = data_dir / "secret_key"
    if not f.exists():
        f.write_text(secrets.token_hex(32))
    return f.read_text().strip()


def default_config() -> dict:
    data_dir = Path(os.environ.get("DATA_DIR", BASE_DIR / "instance"))
    cfg = {
        "MODEL_DIR": Path(os.environ.get("MODEL_DIR", BASE_DIR / "models")),
        "DATA_DIR": data_dir,
        "DB_PATH": Path(os.environ.get("DB_PATH", data_dir / "app.db")),
        "UPLOAD_DIR": data_dir / "uploads",
        "RESULT_DIR": data_dir / "results",
        "MAX_CONTENT_LENGTH": 16 * 1024 * 1024,
        # LIME needs ~1000 samples to be meaningful; lower it (or skip LIME) on a Raspberry Pi.
        "LIME_SAMPLES": int(os.environ.get("LIME_SAMPLES", "1000")),
        # Below this ensemble confidence (or if the models disagree) a result is flagged "uncertain".
        # This is only the fallback. The real value is chosen on validation data and stored in models/ensemble_config.json.
        "UNCERTAIN_THRESHOLD": float(os.environ.get("UNCERTAIN_THRESHOLD", "0.60")),
        # Cloud sync: none | file | sheets | firebase
        "SYNC_BACKEND": os.environ.get("SYNC_BACKEND", "none"),
        "SYNC_INTERVAL_SECONDS": int(os.environ.get("SYNC_INTERVAL_SECONDS", "60")),
        "SYNC_AUTOSTART": os.environ.get("SYNC_AUTOSTART", "1") == "1",
        # E-mail for PDF reports (Gmail: smtp.gmail.com, port 587, App Password). Never put the password in the code.
        "SMTP_HOST": os.environ.get("SMTP_HOST", "smtp.gmail.com"),
        "SMTP_PORT": int(os.environ.get("SMTP_PORT", "587")),
        "SMTP_USER": os.environ.get("SMTP_USER", ""),
        "SMTP_PASSWORD": os.environ.get("SMTP_PASSWORD", ""),
        "SMTP_FROM": os.environ.get("SMTP_FROM", ""),
        # 1 = also e-mail the report to the account address automatically after every analysis. Default 0:
        # the user types an e-mail address on the result page and presses "Send report".
        "EMAIL_AUTO": os.environ.get("EMAIL_AUTO", "0") == "1",
        # Largest PDF to attach, in MB (Gmail allows 25 MB per message; keep well below that).
        "EMAIL_MAX_MB": float(os.environ.get("EMAIL_MAX_MB", "8")),
        "SESSION_COOKIE_HTTPONLY": True,
        "SESSION_COOKIE_SAMESITE": "Lax",
        "TESTING": False,
    }
    cfg["SECRET_KEY"] = _secret_key(data_dir)
    return cfg
