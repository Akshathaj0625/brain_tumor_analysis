"""Demo of the whole flow without a frontend:  python demo_client.py scan.jpg [http://127.0.0.1:5000]
Registers a demo user (or logs in), uploads the MRI, waits for LIME, prints the result and downloads the images."""
import sys
import time

import requests

img = sys.argv[1]
base = (sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:5000") + "/api/v1"
s = requests.Session()
cred = {"name": "Demo User", "email": "demo@example.com", "password": "demo-pass-123"}
s.post(f"{base}/auth/register", json=cred)          # 409 if it already exists - fine
s.post(f"{base}/auth/login", json=cred).raise_for_status()

with open(img, "rb") as f:
    r = s.post(f"{base}/predict", files={"image": f})
r.raise_for_status()
p = r.json()
print("Prediction:", p["predicted_class"], f"{p['confidence']:.1%}", "| uncertain:", p["uncertain"], "| indicator:", p.get("indicator"))
for _ in range(300):
    p = s.get(f"{base}/predictions/{p['id']}").json()
    if p["explanations"]["lime_status"] in ("ready", "failed", "skipped"):
        break
    time.sleep(2)
print("LIME:", p["explanations"]["lime_status"])
for kind in ("original", "gradcam_ensemble", "lime"):
    resp = s.get(f"{base}/predictions/{p['id']}/images/{kind}")
    if resp.ok:
        open(f"demo_{kind}.png", "wb").write(resp.content)
        print("saved demo_%s.png" % kind)
