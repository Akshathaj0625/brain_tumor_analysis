<div align="center">
  <h1>Brain Tumor MRI Analysis — Ensemble Backend &amp; Edge Inference</h1>
  <p>
    <strong>Offline-First Flask API, Explainable AI (Grad-CAM &amp; LIME), Uncertainty-Gated Clinical Review, and Raspberry Pi 4 TFLite Deployment</strong>
  </p>
  <p>
    <img src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/TensorFlow-2.21.0-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow" />
    <img src="https://img.shields.io/badge/Flask-3.0+-000000?logo=flask&logoColor=white" alt="Flask" />
    <img src="https://img.shields.io/badge/SQLite-Offline--First-003B57?logo=sqlite&logoColor=white" alt="SQLite" />
    <img src="https://img.shields.io/badge/Edge-TFLite%20(32.79%20MB)-4285F4?logo=raspberrypi&logoColor=white" alt="TFLite" />
  </p>
  <blockquote>
    <strong>Disclaimer:</strong> Research prototype for MRI classification — <strong>not a standalone medical diagnosis</strong>. Every prediction must be reviewed by a qualified specialist.
  </blockquote>
</div>

<hr />

<h2>1. Technology Stack &amp; Architecture Analysis</h2>

<table>
  <thead>
    <tr>
      <th>Layer</th>
      <th>Technologies Used</th>
      <th>Role in System</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Deep Learning Ensemble</strong></td>
      <td>TensorFlow (<code>2.21.0</code> / <code>>=2.20</code>), Keras (<code>.keras</code>)</td>
      <td>3-backbone soft-voting ensemble: <code>MobileNetV2</code>, <code>EfficientNetB0</code>, and <code>ResNet50V2</code> (224&times;224 RGB input with backbone-specific preprocessing).</td>
    </tr>
    <tr>
      <td><strong>Decision &amp; Calibration</strong></td>
      <td>NumPy (<code>core/decision.py</code>)</td>
      <td>Pure-NumPy shared decision engine (used identically by both server and Raspberry Pi): applies <code>glioma_weight</code> (<code>2.5</code>), renormalizes probabilities, and flags uncertainty.</td>
    </tr>
    <tr>
      <td><strong>Explainable AI (XAI)</strong></td>
      <td>OpenCV (<code>opencv-python-headless</code>), LIME, <code>scikit-image</code>, Pillow</td>
      <td>Logit-based <strong>Grad-CAM</strong> (avoids softmax saturation blank maps) per model + averaged ensemble heatmap, plus background <strong>LIME</strong> superpixel explanations (1,000 samples).</td>
    </tr>
    <tr>
      <td><strong>Backend API &amp; Web UI</strong></td>
      <td>Flask (<code>>=3.0</code>), HTML5 / Vanilla JS (<code>web/index.html</code>)</td>
      <td>REST API (<code>/api/v1/*</code>) with session-cookie auth, role-based access (<code>user</code> / <code>admin</code>), multipart scan upload, and built-in web interface at <code>/app</code>.</td>
    </tr>
    <tr>
      <td><strong>Offline-First Storage &amp; Sync</strong></td>
      <td>SQLite (<code>db.py</code>), optional <code>gspread</code> / <code>firebase-admin</code></td>
      <td>Every prediction is persisted locally first (<code>synced=0</code>) with UUIDs; background worker retries de-identified metadata sync to local JSONL, Google Sheets, or Firestore.</td>
    </tr>
    <tr>
      <td><strong>Edge Deployment</strong></td>
      <td><code>ai-edge-litert</code> (or <code>tflite-runtime</code>), <code>gpiozero</code></td>
      <td>Runs 3 dynamic-range quantized TFLite models (<code>*_dynq.tflite</code>, <code>32.79 MB</code> total) on Raspberry Pi 4 without TensorFlow, with folder-watch mode and GPIO LED indicators.</td>
    </tr>
    <tr>
      <td><strong>Reporting &amp; Testing</strong></td>
      <td><code>reportlab</code>, <code>smtplib</code>, <code>pytest</code></td>
      <td>Generates A4 PDF clinical summary reports (with Grad-CAM/LIME images) and emails them via SMTP; verified by 7 test modules in <code>tests/</code>.</td>
    </tr>
  </tbody>
</table>

<hr />

<h2>2. System Suitability Analysis</h2>

<h3>Clinical &amp; Research Suitability</h3>
<ul>
  <li><strong>High Confidence on Non-Tumor &amp; Pituitary Scans:</strong> On the 1,600-image test set, the weighted ensemble achieves <strong>97.20% F1</strong> (99.75% recall) on <code>notumor</code> and <strong>97.99% F1</strong> (97.50% recall) on <code>pituitary</code>.</li>
  <li><strong>Glioma Sensitivity Tuning:</strong> Because missing a glioma is clinically higher-risk than a false alarm, applying a validation-selected <code>glioma_weight = 2.5</code> increases glioma recall from <strong>76.75% &rarr; 81.25%</strong> (+4.50%) and glioma F1 from <strong>86.12% &rarr; 87.60%</strong>, while improving overall test accuracy from <strong>92.81% &rarr; 93.25%</strong>.</li>
  <li><strong>Uncertainty-Gated Human-in-the-Loop Review:</strong> Predictions are flagged <code>uncertain</code> (amber) when <code>confidence &lt; 0.66</code> <strong>or</strong> the 3 backbones disagree. On Seed 1, this flags <strong>9.9%</strong> of scans, catches <strong>58.3%</strong> of all errors, and raises accuracy on unflagged predictions to <strong>96.88%</strong> (ECE = <code>0.0177</code>).</li>
  <li><strong>Known Limitation:</strong> Even with weighting and uncertainty gating, only <strong>6 of 17</strong> gliomas misclassified as <code>notumor</code> are flagged by the uncertainty gate—making this suitable as a <em>decision-support / triage aid</em>, not an autonomous diagnostic system.</li>
</ul>

<h3>Operational &amp; Deployment Suitability</h3>
<ul>
  <li><strong>Low-Connectivity Clinics:</strong> SQLite-first persistence ensures zero data loss when internet is unavailable; sync pushes only de-identified metadata (never patient email, passwords, or raw MRI images).</li>
  <li><strong>Edge Hardware (Raspberry Pi 4):</strong> Dynamic-range quantization reduces the ensemble to <strong>32.79 MB</strong> with minimal accuracy drop (<code>93.25%</code> Keras vs <code>93.00%</code> TFLite weighted), while deferring heavy Grad-CAM/LIME generation to the server.</li>
  <li><strong>Security Posture:</strong> Hashed passwords, <code>HttpOnly</code> / <code>SameSite=Lax</code> session cookies, 16 MB upload cap, extension allow-listing (<code>png</code>, <code>jpg</code>, <code>jpeg</code>), path-traversal-safe image serving, and admin-only review/sync endpoints.</li>
</ul>

<hr />

<h2>3. Systematic File Structure</h2>

<pre><code>brain_backend/
├── app.py                          # Flask app factory, REST API (/api/v1/*), auth, upload &amp; background LIME/sync
├── config.py                       # Central config, env overrides, backbone definitions, secret key management
├── db.py                           # Offline-first SQLite schema &amp; queries (users, predictions, sync state)
├── manage.py                       # CLI admin tools: create-admin, promote, sync-once
├── report.py                       # ReportLab A4 PDF report generator + SMTP email delivery
├── sync.py                         # Pluggable cloud sync worker (none | file | sheets | firebase)
├── demo_client.py                  # End-to-end CLI client for testing API without frontend
├── requirements.txt                # Server dependencies (Flask, TensorFlow, OpenCV, LIME, etc.)
├── requirements-pi.txt             # Lightweight Raspberry Pi 4 dependencies (ai-edge-litert, gpiozero)
│
├── core/                           # Shared ML pipeline (preprocessing, inference, XAI, decision)
│   ├── __init__.py
│   ├── preprocessing.py            # Brain region cropping, 224x224 resize, JPEG round-trip, per-backbone scaling
│   ├── inference.py                # Keras ensemble loader &amp; prediction runner
│   ├── decision.py                 # Pure-NumPy soft voting, glioma weighting, agreement &amp; uncertainty rules
│   └── xai.py                      # Logit-based Grad-CAM (per-model + ensemble) &amp; LIME explainer
│
├── edge/                           # Edge deployment for Raspberry Pi 4
│   ├── __init__.py
│   └── pi_infer.py                 # TFLite inference, folder watcher, latency benchmark, GPIO LED signaling
│
├── models/                         # Model weights &amp; validation-selected ensemble configurations
│   ├── README.md
│   ├── ensemble_config.json        # Active ensemble config (Seed 1: glioma_weight=2.5, threshold=0.66)
│   ├── ensemble_config.example.json
│   └── configs/
│       ├── seed1.json              # Seed 1 metrics &amp; config (TF 2.21.0, Val Acc 96.16%)
│       ├── seed2.json              # Seed 2 metrics &amp; config (TF 2.21.0, Val Acc 95.45%)
│       └── seed42.json             # Seed 42 metrics &amp; config (TF 2.20.0, Val Acc 95.62%)
│
├── test_probs_seed1/               # Saved test-set probability arrays (1,600 samples, 400/class)
│   ├── y_true.npy
│   ├── tuned_Ensemble.npy
│   ├── tuned_EfficientNetB0.npy
│   ├── tuned_MobileNetV2.npy
│   ├── tuned_ResNet50V2.npy
│   └── untuned_*.npy
│
├── tools/                          # Verification &amp; seed-switching utilities
│   ├── __init__.py
│   ├── use_seed.py                 # Switch active models/ensemble_config.json between seeds
│   └── verify_models.py            # Verify backend Keras &amp; TFLite outputs against notebook test_probs
│
├── tests/                          # Automated pytest suite
│   ├── conftest.py
│   ├── test_api.py
│   ├── test_configs.py
│   ├── test_decision.py
│   ├── test_edge.py
│   ├── test_pipeline.py
│   ├── test_verify_tool.py
│   └── test_web.py
│
└── web/
    └── index.html                  # Built-in single-page web UI served at /app
</code></pre>

<hr />

<h2>4. Precision, Recall, F1-Score &amp; Accuracy Analysis (Seed 1 Test Set)</h2>
<p>
  Evaluated on <strong>1,600 test MRI scans</strong> (400 per class: <code>glioma</code>, <code>meningioma</code>, <code>notumor</code>, <code>pituitary</code>) from <code>test_probs_seed1/</code>.
</p>

<h3>A. Per-Class Metrics: Weighted Tuned Ensemble (Active, <code>glioma_weight = 2.5</code>) vs. Plain Tuned Ensemble</h3>
<table>
  <thead>
    <tr>
      <th>Class</th>
      <th>Support</th>
      <th>Plain Precision</th>
      <th>Plain Recall</th>
      <th>Plain F1</th>
      <th>Weighted Precision</th>
      <th>Weighted Recall</th>
      <th>Weighted F1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>glioma</code></td>
      <td>400</td>
      <td>0.9808</td>
      <td>0.7675</td>
      <td>0.8612</td>
      <td>0.9503</td>
      <td><strong>0.8125</strong></td>
      <td><strong>0.8760</strong></td>
    </tr>
    <tr>
      <td><code>meningioma</code></td>
      <td>400</td>
      <td>0.8280</td>
      <td>0.9625</td>
      <td>0.8902</td>
      <td><strong>0.8571</strong></td>
      <td>0.9450</td>
      <td><strong>0.8989</strong></td>
    </tr>
    <tr>
      <td><code>notumor</code></td>
      <td>400</td>
      <td>0.9455</td>
      <td>0.9975</td>
      <td>0.9708</td>
      <td><strong>0.9477</strong></td>
      <td>0.9975</td>
      <td><strong>0.9720</strong></td>
    </tr>
    <tr>
      <td><code>pituitary</code></td>
      <td>400</td>
      <td>0.9850</td>
      <td>0.9850</td>
      <td>0.9850</td>
      <td>0.9848</td>
      <td>0.9750</td>
      <td>0.9799</td>
    </tr>
    <tr>
      <td><strong>Macro / Weighted Avg</strong></td>
      <td><strong>1,600</strong></td>
      <td><strong>0.9348</strong></td>
      <td><strong>0.9281</strong></td>
      <td><strong>0.9268</strong></td>
      <td><strong>0.9350</strong></td>
      <td><strong>0.9325</strong></td>
      <td><strong>0.9317</strong></td>
    </tr>
  </tbody>
</table>

<h3>B. Model-by-Model Comparison (Seed 1, 1,600 Test Scans)</h3>
<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Accuracy</th>
      <th>Macro Precision</th>
      <th>Macro Recall</th>
      <th>Macro F1-Score</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Tuned Ensemble (Weighted, gw=2.5)</strong></td>
      <td><strong>93.25%</strong></td>
      <td><strong>0.9350</strong></td>
      <td><strong>0.9325</strong></td>
      <td><strong>0.9317</strong></td>
    </tr>
    <tr>
      <td>Tuned Ensemble (Plain)</td>
      <td>92.81%</td>
      <td>0.9348</td>
      <td>0.9281</td>
      <td>0.9268</td>
    </tr>
    <tr>
      <td>Tuned EfficientNetB0</td>
      <td>93.00%</td>
      <td>0.9351</td>
      <td>0.9300</td>
      <td>0.9284</td>
    </tr>
    <tr>
      <td>Tuned MobileNetV2</td>
      <td>91.31%</td>
      <td>0.9183</td>
      <td>0.9131</td>
      <td>0.9121</td>
    </tr>
    <tr>
      <td>Tuned ResNet50V2</td>
      <td>91.31%</td>
      <td>0.9218</td>
      <td>0.9131</td>
      <td>0.9113</td>
    </tr>
    <tr>
      <td>Untuned Ensemble (Baseline)</td>
      <td>93.19%</td>
      <td>0.9354</td>
      <td>0.9319</td>
      <td>0.9307</td>
    </tr>
  </tbody>
</table>

<h3>C. Multi-Seed Validation &amp; Edge Quantization Summary</h3>
<table>
  <thead>
    <tr>
      <th>Seed</th>
      <th>TF Version</th>
      <th>Val Acc (Tuned)</th>
      <th>Test Acc (Plain / Weighted)</th>
      <th>Glioma Weight / Threshold</th>
      <th>Errors Caught / Unflagged Acc</th>
      <th>ECE (Weighted)</th>
      <th>TFLite Acc (Weighted) / Size</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>1 (Active)</strong></td>
      <td>2.21.0</td>
      <td><strong>96.16%</strong></td>
      <td>92.81% / 93.25%</td>
      <td>2.5 / 0.66</td>
      <td>58.3% / 96.88%</td>
      <td>0.0177</td>
      <td>93.00% / 32.79 MB</td>
    </tr>
    <tr>
      <td>42</td>
      <td>2.20.0</td>
      <td>95.62%</td>
      <td>93.12% / 93.75%</td>
      <td>2.4 / 0.72</td>
      <td>65.0% / 97.52%</td>
      <td>0.0119</td>
      <td>93.63% / 32.49 MB</td>
    </tr>
    <tr>
      <td>2</td>
      <td>2.21.0</td>
      <td>95.45%</td>
      <td>93.06% / <strong>93.94%</strong></td>
      <td>2.3 / 0.74</td>
      <td>61.9% / 97.42%</td>
      <td>0.0140</td>
      <td><strong>93.81%</strong> / 32.53 MB</td>
    </tr>
  </tbody>
</table>

<hr />

<h2>5. Quick Start</h2>
<pre><code># 1. Install dependencies
python -m venv .venv
.venv\Scripts\Activate.ps1      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. Create an admin reviewer account &amp; start server
python manage.py create-admin you@example.com "Reviewer"
python app.py                   # Web UI: http://127.0.0.1:5000/app

# 3. Run automated tests
pytest -q tests
</code></pre>
