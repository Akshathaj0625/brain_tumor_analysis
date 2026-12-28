# models/

Put the files of ONE trained run here (all three from the same Kaggle run, with the matching config):

| File | Where it comes from (Kaggle `/kaggle/working`) | Needed for |
|---|---|---|
| `mobilenetv2_tuned.keras` | saved by the AutoML cell | server |
| `efficientnetb0_tuned.keras` | saved by the AutoML cell | server |
| `resnet50v2_tuned.keras` | saved by the AutoML cell | server |
| `mobilenetv2_dynq.tflite`, `efficientnetb0_dynq.tflite`, `resnet50v2_dynq.tflite` | TFLite section | Raspberry Pi |
| `ensemble_config.json` | already here (active run); other runs are in `configs/` | both |

`python tools/use_seed.py <seed>` switches the config. These large files are ignored by git (see `.gitignore`).
Download only those files from the finished Kaggle version's Output tab - not the whole `/kaggle/working` folder.
