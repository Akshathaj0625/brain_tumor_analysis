"""Brain tumor analysis backend (JSON API) with a small web interface at /app.

Run:  python app.py        (development)
Docs: see README.md
"""
import json
import re
import uuid as uuidlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from functools import wraps

from flask import Flask, Blueprint, Response, jsonify, request, send_from_directory, session
from werkzeug.security import check_password_hash, generate_password_hash

from config import ALLOWED_EXTENSIONS, DISPLAY_NAMES, default_config
from core.inference import EnsembleModel, ModelFilesMissing
from core.preprocessing import decode_image, to_model_ready
from core import xai
from db import Database
import report
from sync import SyncWorker, make_backend, sync_pending

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
IMAGE_KINDS = {"original", "lime", "gradcam_ensemble", "gradcam_mobilenetv2",
               "gradcam_efficientnetb0", "gradcam_resnet50v2"}


def err(status, message, **extra):
    return jsonify({"error": message, **extra}), status


def create_app(overrides=None, model_factory=None):
    cfg = default_config()
    cfg.update(overrides or {})
    for key in ("DATA_DIR", "UPLOAD_DIR", "RESULT_DIR"):
        cfg[key].mkdir(parents=True, exist_ok=True)

    app = Flask(__name__)
    app.config.update(cfg)
    db = Database(cfg["DB_PATH"])

    # ---- models: the API still starts if they are missing, so you can demo login/DB/sync first
    ensemble, model_error = None, None
    try:
        ensemble = (model_factory or (lambda d: EnsembleModel(d, cfg["UNCERTAIN_THRESHOLD"])))(cfg["MODEL_DIR"])
    except ModelFilesMissing as exc:
        model_error = {"message": str(exc), "missing": exc.missing}

    backend = make_backend(cfg["SYNC_BACKEND"], cfg["DATA_DIR"])
    worker = None
    if cfg["SYNC_BACKEND"] != "none" and cfg["SYNC_AUTOSTART"] and not cfg["TESTING"]:
        worker = SyncWorker(db, backend, cfg["SYNC_INTERVAL_SECONDS"])
        worker.start()
    pool = ThreadPoolExecutor(max_workers=1)     # one LIME job at a time
    mail_pool = ThreadPoolExecutor(max_workers=1)  # e-mails are sent in the background

    app.extensions["brain"] = {"db": db, "ensemble": ensemble, "backend": backend, "pool": pool}
    api = Blueprint("api", __name__, url_prefix="/api/v1")

    # ------------------------------------------------------------------ auth helpers
    def current_user():
        uid = session.get("user_id")
        return db.user_by_id(uid) if uid else None

    def login_required(fn):
        @wraps(fn)
        def wrapper(*a, **k):
            user = current_user()
            if not user:
                return err(401, "Login required.")
            request.user = user
            return fn(*a, **k)
        return wrapper

    def admin_required(fn):
        @wraps(fn)
        @login_required
        def wrapper(*a, **k):
            if request.user["role"] != "admin":
                return err(403, "Admin only.")
            return fn(*a, **k)
        return wrapper

    # ------------------------------------------------------------------ serialisation
    def indicator(row):
        if row["uncertain"]:
            return "amber"
        return "green" if row["predicted_class"] == "notumor" else "red"

    def serialize(row):
        pid = row["uuid"]
        base = f"/api/v1/predictions/{pid}/images"
        gradcam = {k: f"{base}/gradcam_{k}" for k in json.loads(row["gradcam_files"])}
        return {
            "id": pid,
            "image_name": row["image_name"],
            "predicted_class": row["predicted_class"],
            "display_name": DISPLAY_NAMES.get(row["predicted_class"], row["predicted_class"]),
            "confidence": round(row["confidence"], 4),
            "probabilities": json.loads(row["probabilities"]),
            "per_model": json.loads(row["per_model"]),
            "agreement": f'{row["agreement"]}/{row["n_models"]}',
            "uncertain": bool(row["uncertain"]),
            "indicator": indicator(row),                     # red | green | amber (for the Pi LEDs / UI badge)
            "review": {"status": row["review_status"], "note": row["review_note"],
                       "reviewed_at": row["reviewed_at"]},
            "explanations": {
                "original": f"{base}/original",
                "gradcam_status": row["gradcam_status"], "gradcam": gradcam,
                "lime_status": row["lime_status"],
                "lime": f"{base}/lime" if row["lime_status"] == "ready" else None,
            },
            "sync": {"synced": bool(row["synced"]), "synced_at": row["synced_at"]},
            "model_version": row["model_version"],
            "created_at": row["created_at"],
            "disclaimer": "Research prototype. Not a medical diagnosis.",
        }

    def visible(row):
        user = request.user
        return row is not None and (user["role"] == "admin" or row["user_id"] == user["id"])

    # ------------------------------------------------------------------ public
    @api.get("/health")
    def health():
        return jsonify({"status": "ok", "models_loaded": ensemble is not None, "model_error": model_error,
                        "sync_backend": backend.name, "sync": db.sync_counts(),
                        "email_auto": bool(cfg["EMAIL_AUTO"] and cfg["SMTP_USER"] and cfg["SMTP_PASSWORD"]),
                        "email_ready": bool(cfg["SMTP_USER"] and cfg["SMTP_PASSWORD"])})

    @api.get("/model-info")
    def model_info():
        if ensemble is None:
            return err(503, "Models not loaded.", model_error=model_error)
        return jsonify(ensemble.info())

    # ------------------------------------------------------------------ auth
    @api.post("/auth/register")
    def register():
        d = request.get_json(silent=True) or {}
        name, email, pw = (d.get("name") or "").strip(), (d.get("email") or "").strip().lower(), d.get("password") or ""
        if not name or not EMAIL_RE.match(email):
            return err(400, "A name and a valid email are required.")
        if len(pw) < 8:
            return err(400, "Password must be at least 8 characters.")
        if db.user_by_email(email):
            return err(409, "Email already registered.")
        db.create_user(name, email, generate_password_hash(pw), "user")
        return jsonify({"message": "Registered. Please log in."}), 201

    @api.post("/auth/login")
    def login():
        d = request.get_json(silent=True) or {}
        user = db.user_by_email((d.get("email") or "").strip().lower())
        if not user or not check_password_hash(user["password_hash"], d.get("password") or ""):
            return err(401, "Invalid email or password.")
        session.clear()
        session["user_id"] = user["id"]
        return jsonify({"id": user["id"], "name": user["name"], "role": user["role"]})

    @api.post("/auth/logout")
    def logout():
        session.clear()
        return jsonify({"message": "Logged out."})

    @api.get("/auth/me")
    @login_required
    def me():
        u = request.user
        return jsonify({"id": u["id"], "name": u["name"], "email": u["email"], "role": u["role"]})

    # ------------------------------------------------------------------ prediction
    def run_lime(pid, rgb, class_index, out_path):
        try:
            xai.lime_explanation(ensemble, rgb, class_index, out_path, num_samples=cfg["LIME_SAMPLES"])
            db.update_prediction(pid, lime_status="ready", lime_file=out_path.name)
        except Exception:
            app.logger.exception("LIME failed for %s", pid)
            db.update_prediction(pid, lime_status="failed")
        mail_pool.submit(auto_email, pid)          # the report is sent once the explanations are finished

    @api.post("/predict")
    @login_required
    def predict():
        if ensemble is None:
            return err(503, "Models not loaded.", model_error=model_error)
        f = request.files.get("image")
        if f is None or not f.filename:
            return err(400, "Send the MRI as multipart field 'image'.")
        ext = f.filename.rsplit(".", 1)[-1].lower() if "." in f.filename else ""
        if ext not in ALLOWED_EXTENSIONS:
            return err(400, "Only PNG and JPG images are allowed.")
        data = f.read()
        try:
            bgr = decode_image(data)
        except ValueError as exc:
            return err(400, str(exc))

        rgb = to_model_ready(bgr)
        result = ensemble.predict(rgb)

        pid = uuidlib.uuid4().hex
        original_file = f"{pid}.{'png' if ext == 'png' else 'jpg'}"
        (cfg["UPLOAD_DIR"] / original_file).write_bytes(data)

        gradcam_files, gradcam_status = {}, "ready"
        try:
            gradcam_files = xai.gradcam_all(ensemble, rgb, result["index"], cfg["RESULT_DIR"], pid)
        except Exception:
            app.logger.exception("Grad-CAM failed for %s", pid)
            gradcam_status = "failed"

        want_lime = request.form.get("lime", "1") not in ("0", "false", "no")
        db.insert_prediction(
            uuid=pid, user_id=request.user["id"], image_name=re.sub(r"[^\w.\- ]", "_", f.filename)[:120],
            predicted_class=result["predicted_class"], confidence=result["confidence"],
            probabilities=result["probabilities"], per_model=result["per_model"],
            agreement=result["agreement"], n_models=result["n_models"], uncertain=int(result["uncertain"]),
            model_version=ensemble.version, original_file=original_file,
            gradcam_status=gradcam_status, gradcam_files=gradcam_files,
            lime_status="pending" if want_lime else "skipped")
        if want_lime:
            pool.submit(run_lime, pid, rgb, result["index"], cfg["RESULT_DIR"] / f"{pid}_lime.png")
        else:
            mail_pool.submit(auto_email, pid)
        return jsonify(serialize(db.get_prediction(pid))), 201

    @api.get("/predictions")
    @login_required
    def list_predictions():
        limit = min(max(request.args.get("limit", 20, type=int), 1), 100)
        offset = max(request.args.get("offset", 0, type=int), 0)
        scope = None if (request.user["role"] == "admin" and request.args.get("all") == "1") else request.user["id"]
        rows = db.list_predictions(scope, limit, offset)
        return jsonify({"total": db.count_predictions(scope), "items": [serialize(r) for r in rows]})

    @api.get("/predictions/<pid>")
    @login_required
    def get_prediction(pid):
        row = db.get_prediction(pid)
        if not visible(row):
            return err(404, "Not found.")
        return jsonify(serialize(row))

    @api.get("/predictions/<pid>/images/<kind>")
    @login_required
    def get_image(pid, kind):
        row = db.get_prediction(pid)
        if not visible(row) or kind not in IMAGE_KINDS:
            return err(404, "Not found.")
        if kind == "original":
            return send_from_directory(cfg["UPLOAD_DIR"], row["original_file"])
        if kind == "lime":
            fn = row["lime_file"] if row["lime_status"] == "ready" else None
        else:
            fn = json.loads(row["gradcam_files"]).get(kind.replace("gradcam_", "", 1))
        if not fn:
            return err(404, "Explanation not available (yet).")
        return send_from_directory(cfg["RESULT_DIR"], fn)

    @api.post("/predictions/<pid>/review")
    @admin_required
    def review(pid):
        d = request.get_json(silent=True) or {}
        if d.get("status") not in ("approved", "rejected"):
            return err(400, "status must be 'approved' or 'rejected'.")
        if not db.get_prediction(pid):
            return err(404, "Not found.")
        from db import now
        db.update_prediction(pid, review_status=d["status"], review_note=(d.get("note") or "")[:500],
                             reviewed_by=request.user["id"], reviewed_at=now())
        return jsonify(serialize(db.get_prediction(pid)))

    # ------------------------------------------------------------------ PDF report + e-mail
    def build_report(row):
        rec = serialize(row)
        files = {"original": cfg["UPLOAD_DIR"] / row["original_file"],
                 "gradcam": {k: cfg["RESULT_DIR"] / fn for k, fn in json.loads(row["gradcam_files"]).items()},
                 "lime": (cfg["RESULT_DIR"] / row["lime_file"]) if row["lime_status"] == "ready" and row["lime_file"] else None}
        owner = db.user_by_id(row["user_id"])
        reviewer = db.user_by_id(row["reviewed_by"]) if row["reviewed_by"] else None
        return rec, report.build_pdf_small(rec, files, owner, reviewer, DISPLAY_NAMES, int(cfg["EMAIL_MAX_MB"] * 1024 * 1024)), owner

    @api.get("/predictions/<pid>/report.pdf")
    @login_required
    def report_pdf(pid):
        row = db.get_prediction(pid)
        if not visible(row):
            return err(404, "Not found.")
        _, pdf, _ = build_report(row)
        return Response(pdf, mimetype="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="report_{pid[:8]}.pdf"'})

    def mail_text(rec, owner, to):
        name = owner["name"] if to == owner["email"] else "Sir/Madam"
        flag = "Yes - please have it reviewed by a specialist." if rec["uncertain"] else "No"
        return (f"Dear {name},\n\n"
                f"Your brain MRI analysis report for {rec['image_name']} is attached as a PDF.\n\n"
                f"Result: {rec['display_name']} ({rec['confidence'] * 100:.1f}% confidence)\n"
                f"Models in agreement: {rec['agreement']}\n"
                f"Marked uncertain: {flag}\n"
                f"Review status: {rec['review']['status']}\n\n"
                f"The report contains the class probabilities, the result of each model and the Grad-CAM and "
                f"LIME explanations.\n\n{report.DISCLAIMER}\n")

    def send_report_for(row, to=None):
        rec, pdf, owner = build_report(row)
        to = (to or owner["email"]).strip().lower()
        if not EMAIL_RE.match(to):
            raise ValueError("Enter a valid e-mail address.")
        report.send_report(cfg, to, "Brain MRI analysis report", mail_text(rec, owner, to), pdf,
                           f"report_{row['uuid'][:8]}.pdf")
        return to

    def auto_email(pid):
        """Background job: e-mail the finished report to the user who uploaded the image."""
        if not cfg["EMAIL_AUTO"] or not (cfg["SMTP_USER"] and cfg["SMTP_PASSWORD"]):
            return
        try:
            row = db.get_prediction(pid)
            to = send_report_for(row)
            app.logger.info("Report for %s e-mailed to %s", pid, to)
        except Exception:
            app.logger.exception("Automatic e-mail failed for %s", pid)

    @api.post("/predictions/<pid>/email-report")
    @login_required
    def email_report(pid):
        row = db.get_prediction(pid)
        if not visible(row):
            return err(404, "Not found.")
        d = request.get_json(silent=True) or {}
        to = (d.get("to") or "").strip().lower()      # the user types the address in the web page
        try:
            to = send_report_for(row, to or None)
        except ValueError as exc:
            return err(400, str(exc))
        except report.MailNotConfigured as exc:
            return err(503, str(exc))
        except Exception as exc:
            app.logger.exception("E-mail failed")
            return err(502, f"Could not send the e-mail: {str(exc)[:200]}")
        return jsonify({"message": f"Report sent to {to}."})

    # ------------------------------------------------------------------ sync
    @api.get("/sync/status")
    @login_required
    def sync_status():
        return jsonify({"backend": backend.name, **db.sync_counts()})

    @api.post("/sync/run")
    @admin_required
    def sync_run():
        if backend.name == "none":
            return err(400, "Sync is disabled. Set SYNC_BACKEND to file, sheets or firebase.")
        return jsonify(sync_pending(db, backend))

    app.register_blueprint(api)

    @app.get("/")
    def root():
        return jsonify({"service": "brain-tumor-analysis", "api": "/api/v1", "health": "/api/v1/health", "ui": "/app"})

    @app.get("/app")
    def web_app():
        """Single-page web interface (web/index.html); it only talks to /api/v1."""
        return send_from_directory(Path(__file__).resolve().parent / "web", "index.html")

    return app


if __name__ == "__main__":
    # threaded=True so a slow LIME job never blocks other requests; reloader off so models load once.
    create_app().run(host="127.0.0.1", port=5000, debug=False, use_reloader=False, threaded=True)
