import io
import time

import cv2
import numpy as np

from tests.test_pipeline import fake_mri, png_bytes


def register_login(client, email="a@x.com", name="A", pw="password123"):
    assert client.post("/api/v1/auth/register", json={"name": name, "email": email, "password": pw}).status_code == 201
    r = client.post("/api/v1/auth/login", json={"email": email, "password": pw})
    assert r.status_code == 200
    return r.get_json()


def upload(client, lime=True, name="scan.png"):
    data = {"image": (io.BytesIO(png_bytes(fake_mri())), name), "lime": "1" if lime else "0"}
    return client.post("/api/v1/predict", data=data, content_type="multipart/form-data")


def wait_lime(client, pid, timeout=120):
    t = time.time()
    while time.time() - t < timeout:
        j = client.get(f"/api/v1/predictions/{pid}").get_json()
        if j["explanations"]["lime_status"] != "pending":
            return j
        time.sleep(0.5)
    raise AssertionError("LIME did not finish")


def make_admin(app, email):
    app.extensions["brain"]["db"].set_role(email, "admin")


def test_health_and_model_info(make_app):
    c = make_app().test_client()
    h = c.get("/api/v1/health").get_json()
    assert h["models_loaded"] is True
    assert c.get("/api/v1/model-info").get_json()["models"] == ["mobilenetv2", "efficientnetb0", "resnet50v2"]


def test_app_starts_without_models_and_reports_it(make_app, tmp_path):
    app = make_app(MODEL_DIR=tmp_path / "empty")
    c = app.test_client()
    h = c.get("/api/v1/health").get_json()
    assert h["models_loaded"] is False and "mobilenetv2_tuned.keras" in h["model_error"]["missing"]
    register_login(c)
    assert upload(c).status_code == 503


def test_auth_rules(make_app):
    c = make_app().test_client()
    assert c.post("/api/v1/predict").status_code == 401
    assert c.post("/api/v1/auth/register", json={"name": "A", "email": "bad", "password": "password123"}).status_code == 400
    assert c.post("/api/v1/auth/register", json={"name": "A", "email": "a@x.com", "password": "short"}).status_code == 400
    register_login(c)
    assert c.post("/api/v1/auth/register", json={"name": "A", "email": "a@x.com", "password": "password123"}).status_code == 409
    assert c.post("/api/v1/auth/login", json={"email": "a@x.com", "password": "wrongpass1"}).status_code == 401
    assert c.get("/api/v1/auth/me").get_json()["role"] == "user"


def test_predict_end_to_end(make_app):
    c = make_app().test_client()
    register_login(c)
    r = upload(c)
    assert r.status_code == 201
    j = r.get_json()
    assert j["predicted_class"] in ["glioma", "meningioma", "notumor", "pituitary"]
    assert j["indicator"] in ("red", "green", "amber") and j["review"]["status"] == "pending"
    assert j["sync"]["synced"] is False and j["explanations"]["gradcam_status"] == "ready"
    for url in [j["explanations"]["original"], *j["explanations"]["gradcam"].values()]:
        img = c.get(url)
        assert img.status_code == 200 and img.data[:4] in (b"\x89PNG", b"\xff\xd8\xff\xe0", b"\xff\xd8\xff\xe1")
    j2 = wait_lime(c, j["id"])
    assert j2["explanations"]["lime_status"] == "ready"
    assert c.get(j2["explanations"]["lime"]).status_code == 200


def test_upload_validation(make_app):
    c = make_app().test_client()
    register_login(c)
    bad = c.post("/api/v1/predict", data={"image": (io.BytesIO(b"hello"), "x.png")}, content_type="multipart/form-data")
    assert bad.status_code == 400
    wrong_ext = c.post("/api/v1/predict", data={"image": (io.BytesIO(png_bytes(fake_mri())), "x.exe")},
                       content_type="multipart/form-data")
    assert wrong_ext.status_code == 400
    assert c.post("/api/v1/predict").status_code == 400


def test_users_cannot_see_each_others_results(make_app):
    app = make_app()
    a, b = app.test_client(), app.test_client()
    register_login(a, "a@x.com")
    register_login(b, "b@x.com")
    pid = upload(a, lime=False).get_json()["id"]
    assert b.get(f"/api/v1/predictions/{pid}").status_code == 404
    assert b.get(f"/api/v1/predictions/{pid}/images/original").status_code == 404
    assert b.get("/api/v1/predictions").get_json()["total"] == 0
    assert a.get("/api/v1/predictions").get_json()["total"] == 1


def test_path_traversal_blocked(make_app):
    c = make_app().test_client()
    register_login(c)
    pid = upload(c, lime=False).get_json()["id"]
    assert c.get(f"/api/v1/predictions/{pid}/images/..%2F..%2Fapp.py").status_code == 404
    assert c.get(f"/api/v1/predictions/{pid}/images/lime").status_code == 404   # skipped LIME


def test_review_is_admin_only_and_resets_sync(make_app, tmp_path):
    app = make_app()
    user, admin = app.test_client(), app.test_client()
    register_login(user, "u@x.com")
    register_login(admin, "admin@x.com")
    make_admin(app, "admin@x.com")
    pid = upload(user, lime=False).get_json()["id"]

    assert user.post(f"/api/v1/predictions/{pid}/review", json={"status": "approved"}).status_code == 403
    assert admin.post(f"/api/v1/predictions/{pid}/review", json={"status": "maybe"}).status_code == 400

    assert admin.post("/api/v1/sync/run").get_json()["synced"] == 1          # first push
    assert user.get(f"/api/v1/predictions/{pid}").get_json()["sync"]["synced"] is True

    r = admin.post(f"/api/v1/predictions/{pid}/review", json={"status": "approved", "note": "ok"})
    assert r.status_code == 200 and r.get_json()["review"]["status"] == "approved"
    assert r.get_json()["sync"]["synced"] is False                             # the update must be re-synced
    assert admin.get("/api/v1/predictions?all=1").get_json()["total"] == 1


def test_sync_offline_then_online(make_app, monkeypatch):
    app = make_app()
    c = app.test_client()
    register_login(c, "admin@x.com")
    make_admin(app, "admin@x.com")
    upload(c, lime=False)
    brain = app.extensions["brain"]

    def boom(records):
        raise ConnectionError("no internet")
    monkeypatch.setattr(brain["backend"], "push", boom)
    r = c.post("/api/v1/sync/run").get_json()
    assert r["failed"] == 1 and "no internet" in r["error"]
    assert c.get("/api/v1/sync/status").get_json()["pending"] == 1             # nothing lost

    monkeypatch.undo()
    assert c.post("/api/v1/sync/run").get_json()["synced"] == 1
    assert c.get("/api/v1/sync/status").get_json() == {"backend": "file", "synced": 1, "pending": 0}
    lines = (app.config["DATA_DIR"] / "sync_out.jsonl").read_text().strip().splitlines()
    assert len(lines) == 1 and '"email"' not in lines[0] and '"password' not in lines[0]
