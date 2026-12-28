# Brain Tumor Analysis – Backend (API first, no frontend yet)

Flask JSON API + offline-first SQLite + cloud sync + Raspberry Pi inference.
Research prototype – **not a medical diagnosis**.

## 1. Setup (laptop)
```
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Copy from the Kaggle output of the run you want to deploy into `models/`:
`mobilenetv2_tuned.keras`, `efficientnetb0_tuned.keras`, `resnet50v2_tuned.keras`
(and, for the Raspberry Pi, the three `*_dynq.tflite` files). `models/ensemble_config.json` is already set for the
deployed run - see **Trained models** below. Use the TensorFlow version printed in that notebook run.

### Trained models (Phase I)
Three runs of the final notebook (SEED 42, 1, 2) are described in `models/configs/seed<N>.json`: glioma weight and
uncertainty threshold chosen on **validation** data, plus the reported results. The active
`models/ensemble_config.json` is the run with the highest validation accuracy of the tuned ensemble.

| Seed | TensorFlow | Validation acc. (tuned ensemble) | Glioma weight | Threshold | Test acc. plain / weighted |
|---|---|---|---|---|---|
| **1 (active)** | 2.21.0 | **96.16%** | 2.5 | 0.66 | 92.81% / 93.25% |
| 42 | 2.20.0 | 95.62% | 2.4 | 0.72 | 93.12% / 93.75% |
| 2 | 2.21.0 | 95.45% | 2.3 | 0.74 | 93.06% / 93.94% |

The three runs differ by less than the run-to-run noise (about 0.2-0.3 points), so the choice is a convention, not a claim that
one run is better. Switch with `python tools/use_seed.py 42` and use that run's model files. Model files and
config must come from the same run.

**Verify the backend against the notebook** (needs TensorFlow, the original Kaggle `Testing` folder and the notebook's
`test_probs_seed<N>.npz`):
```
python tools/verify_models.py --testing-dir /path/to/Testing --probs test_probs_seed1.npz
python tools/verify_models.py --testing-dir /path/to/Testing --limit 200 --tflite     # quick check incl. Pi models
```

## 2. Run
```
python manage.py create-admin you@example.com "Your Name"     # reviewer account
python app.py                                                 # http://127.0.0.1:5000  (web interface: /app)
python demo_client.py path/to/scan.jpg                        # full flow without a frontend
pytest -q tests                                               # 31 tests: dummy models + numpy-only decision/config tests
```
The app starts even without models: `GET /api/v1/health` tells you what is missing.

## 3. API (`/api/v1`)
| Method | Path | Notes |
|---|---|---|
| GET | `/health`, `/model-info` | status, model version, metrics |
| POST | `/auth/register`, `/auth/login`, `/auth/logout` | JSON `{name,email,password}`; session cookie |
| GET | `/auth/me` | current user |
| POST | `/predict` | multipart `image` (+ `lime=0` to skip LIME) → prediction, Grad-CAM now, LIME in background |
| GET | `/predictions`, `/predictions/<id>` | own records (admin: `?all=1`) |
| GET | `/predictions/<id>/images/<kind>` | `original`, `gradcam_ensemble`, `gradcam_<model>`, `lime` |
| POST | `/predictions/<id>/review` | admin only: `{status: approved|rejected, note}` |
| GET | `/sync/status` · POST `/sync/run` (admin) | cloud sync |

Result fields the frontend needs: `predicted_class`, `confidence`, `probabilities`, `per_model`, `agreement` (e.g. "3/3"), `uncertain`, `indicator` (red/green/amber), `review`, `explanations` (image URLs + status), `sync`.

## 4. How it matches your notebook
Same pipeline as training: crop brain region → resize 224 → JPEG round-trip → RGB → per-model preprocessing
(MobileNetV2/ResNet50V2: x/127.5−1; EfficientNetB0: raw 0–255). Soft voting + optional glioma weight.
Grad-CAM is logit-based (avoids blank maps); LIME runs on the whole ensemble (1000 samples; `LIME_SAMPLES` env var).
`uncertain` = confidence < `uncertain_threshold` (from `ensemble_config.json`, chosen on validation) **or the three models
do not all predict the same class** → amber, needs human review. `uncertain_reasons` lists `low_confidence` and/or `models_disagree`.
`agreement` is the size of the largest group of models that voted alike (3/3 = all agree). The rule lives in `core/decision.py`
and is used by both the server and the Raspberry Pi, so they cannot drift apart; it mirrors the notebook's uncertainty cell.
Known limits (from the notebook, 3 runs): at the chosen threshold about 10-12% of cases are flagged and 58-65% of errors are caught,
but only about half of the gliomas missed as "no tumor" are flagged. It is a review aid, not a safety guarantee.

## 5. Offline-first + cloud sync
Every prediction is saved locally with `synced=0`. A background worker (or `python manage.py sync-once`) uploads
pending records when internet exists. Env vars:
`SYNC_BACKEND=none|file|sheets|firebase`, `SYNC_INTERVAL_SECONDS`, `SYNC_AUTOSTART`.
`file` writes `instance/sync_out.jsonl` (good for demos). `sheets` needs `pip install gspread` + a service-account JSON;
`firebase` needs `pip install firebase-admin` + credentials (see `sync.py` docstrings). Patient e-mail, passwords and images are never synced.

## 6. Raspberry Pi 4
```
pip install -r requirements-pi.txt
# copy the three *_dynq.tflite (+ ensemble_config.json) into models/
python edge/pi_infer.py scan.jpg
python edge/pi_infer.py --watch ~/incoming       # classify every new image, LEDs: green=no tumor, red=tumor/uncertain
python edge/pi_infer.py --benchmark scan.jpg     # report THESE latency numbers in the paper
```
It writes into the same SQLite schema (`synced=0`); Grad-CAM/LIME are generated by the server after sync.

## 7. Security notes
Passwords hashed, session cookie auth, upload type/size limits, path-traversal-safe image serving, users only see their own records,
review/sync-run are admin-only. For deployment: run behind HTTPS (gunicorn + nginx) and set `SECRET_KEY`.
Never commit `instance/` (database, uploads, secret key) – it is in `.gitignore`.
