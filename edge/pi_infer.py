"""Raspberry Pi 4 inference, offline-first.

Uses the three *_dynq.tflite models (no TensorFlow needed), the same numpy preprocessing as the server,
and writes results into the SAME SQLite schema with synced=0. The sync worker / `python manage.py sync-once`
uploads them whenever the internet is available.

    python edge/pi_infer.py scan.jpg                 # classify one image
    python edge/pi_infer.py --watch /home/pi/incoming  # classify every new image dropped in a folder
    python edge/pi_infer.py --benchmark scan.jpg      # median latency on THIS device (use these numbers in the paper)

Install on the Pi:  pip install numpy opencv-python-headless ai-edge-litert   (or tflite-runtime)
Optional LEDs:      pip install gpiozero     (green GPIO 17 = no tumor, red GPIO 27 = tumor/uncertain)
"""
import argparse
import json
import re
import shutil
import sys
import time
import uuid as uuidlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import BACKBONES, DEFAULT_CLASS_NAMES, default_config  # noqa: E402
from core.decision import decide  # noqa: E402
from core.preprocessing import apply_backbone_preprocess, decode_image, to_model_ready  # noqa: E402
from db import Database  # noqa: E402

DEVICE_EMAIL = "device@local"


def _load_interpreter_class():
    try:
        from ai_edge_litert.interpreter import Interpreter
        return Interpreter
    except ImportError:
        pass
    try:
        from tflite_runtime.interpreter import Interpreter
        return Interpreter
    except ImportError:
        import tensorflow as tf
        return tf.lite.Interpreter


class EdgeEnsemble:
    def __init__(self, model_dir, threads=4):
        model_dir = Path(model_dir)
        cfg_file = model_dir / "ensemble_config.json"
        self.config = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
        cls_file = model_dir / "class_names.json"
        self.class_names = json.loads(cls_file.read_text()) if cls_file.exists() else DEFAULT_CLASS_NAMES
        self.glioma_weight = float(self.config.get("glioma_weight", 1.0))
        self.uncertain_threshold = float(self.config.get("uncertain_threshold", 0.60))
        self.version = (self.config.get("version") or "edge") + "-tflite"
        missing = [s["tflite"] for s in BACKBONES.values() if not (model_dir / s["tflite"]).exists()]
        if missing:
            sys.exit("Missing TFLite files in %s: %s" % (model_dir, ", ".join(missing)))
        Interpreter = _load_interpreter_class()
        self.names, self.kinds, self.interps = [], [], []
        for name, spec in BACKBONES.items():
            it = Interpreter(model_path=str(model_dir / spec["tflite"]), num_threads=threads)
            it.allocate_tensors()
            self.names.append(name)
            self.kinds.append(spec["preprocess"])
            self.interps.append(it)

    @staticmethod
    def _run(it, x):
        inp, out = it.get_input_details()[0], it.get_output_details()[0]
        it.set_tensor(inp["index"], x.astype(inp["dtype"]))
        it.invoke()
        return it.get_tensor(out["index"])[0]

    def predict(self, rgb):
        per_model = [self._run(it, apply_backbone_preprocess(rgb, k)) for it, k in zip(self.interps, self.kinds)]
        return decide(per_model, self.class_names, self.glioma_weight, self.uncertain_threshold, self.names)


class Leds:
    """Green = no tumor, red = tumor or uncertain. Silently does nothing if gpiozero/GPIO is unavailable."""

    def __init__(self, green=17, red=27):
        try:
            from gpiozero import LED
            self.green, self.red = LED(green), LED(red)
        except Exception:
            self.green = self.red = None

    def show(self, result):
        if not self.green:
            return
        clear = result["predicted_class"] == "notumor" and not result["uncertain"]
        (self.green.on if clear else self.green.off)()
        (self.red.off if clear else self.red.on)()


def _device_user(db):
    row = db.user_by_email(DEVICE_EMAIL)
    if row:
        return row["id"]
    db.create_user("Raspberry Pi device", DEVICE_EMAIL, "!disabled!", "user")   # "!" hash = cannot log in
    return db.user_by_email(DEVICE_EMAIL)["id"]


def classify_file(path, ens, db, cfg, leds=None):
    path = Path(path)
    data = path.read_bytes()
    result = ens.predict(to_model_ready(decode_image(data)))
    pid = uuidlib.uuid4().hex
    original = f"{pid}{path.suffix.lower() if path.suffix.lower() in ('.png', '.jpg', '.jpeg') else '.jpg'}"
    cfg["UPLOAD_DIR"].mkdir(parents=True, exist_ok=True)
    (cfg["UPLOAD_DIR"] / original).write_bytes(data)
    db.insert_prediction(
        uuid=pid, user_id=_device_user(db), image_name=re.sub(r"[^\w.\- ]", "_", path.name)[:120],
        predicted_class=result["predicted_class"], confidence=result["confidence"],
        probabilities=result["probabilities"], per_model=result["per_model"],
        agreement=result["agreement"], n_models=result["n_models"], uncertain=int(result["uncertain"]),
        model_version=ens.version, original_file=original,
        gradcam_status="skipped", gradcam_files={}, lime_status="skipped")   # XAI is generated on the server
    if leds:
        leds.show(result)
    return pid, result


def benchmark(ens, path, runs=20):
    rgb = to_model_ready(decode_image(Path(path).read_bytes()))
    ens.predict(rgb)  # warm-up
    t = []
    for _ in range(runs):
        s = time.perf_counter()
        ens.predict(rgb)
        t.append((time.perf_counter() - s) * 1000)
    print(f"Ensemble (3 models) median latency: {np.median(t):.1f} ms  (p95 {np.percentile(t, 95):.1f} ms, {runs} runs)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", nargs="?")
    ap.add_argument("--watch", metavar="DIR")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    cfg = default_config()
    cfg["DATA_DIR"].mkdir(parents=True, exist_ok=True)
    ens = EdgeEnsemble(cfg["MODEL_DIR"], a.threads)
    if a.benchmark and a.image:
        return benchmark(ens, a.image)
    db, leds = Database(cfg["DB_PATH"]), Leds()
    if a.watch:
        watch = Path(a.watch)
        done = watch / "done"
        done.mkdir(exist_ok=True)
        print("Watching", watch, "- Ctrl+C to stop")
        while True:
            for p in sorted(watch.iterdir()):
                if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    pid, r = classify_file(p, ens, db, cfg, leds)
                    print(f"{p.name}: {r['predicted_class']} ({r['confidence']:.0%}){' UNCERTAIN' if r['uncertain'] else ''}  [{pid[:8]}]")
                    shutil.move(str(p), str(done / p.name))
            time.sleep(1)
    elif a.image:
        pid, r = classify_file(a.image, ens, db, cfg, leds)
        print(json.dumps({"id": pid, **{k: r[k] for k in ("predicted_class", "confidence", "uncertain", "agreement")}}, indent=2))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
