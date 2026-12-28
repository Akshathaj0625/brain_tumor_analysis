"""Switch the backend to the models of another trained seed (42, 1 or 2).

    python tools/use_seed.py 1

Copies models/configs/seed<N>.json to models/ensemble_config.json. You still have to put that seed's model
files (mobilenetv2_tuned.keras, efficientnetb0_tuned.keras, resnet50v2_tuned.keras and the *_dynq.tflite files)
into models/ - they come from the Kaggle version that was run with SEED = N.
"""
import json
import shutil
import sys
from pathlib import Path

MODELS = Path(__file__).resolve().parent.parent / "models"


def main():
    configs = {json.loads(p.read_text())["source_seed"]: p for p in sorted((MODELS / "configs").glob("seed*.json"))}
    if len(sys.argv) != 2 or not sys.argv[1].lstrip("-").isdigit() or int(sys.argv[1]) not in configs:
        sys.exit(f"usage: python tools/use_seed.py <seed>   (available: {sorted(configs)})")
    seed = int(sys.argv[1])
    cfg = json.loads(configs[seed].read_text())
    shutil.copyfile(configs[seed], MODELS / "ensemble_config.json")
    print(f"models/ensemble_config.json is now seed {seed}: glioma weight {cfg['glioma_weight']}, "
          f"threshold {cfg['uncertain_threshold']}, validation ensemble accuracy {cfg['validation_ensemble_accuracy']:.4f}")
    print(f"Use TensorFlow {cfg['tensorflow_version']} and the model files from the Kaggle run with SEED = {seed}.")


if __name__ == "__main__":
    main()
