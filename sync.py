"""Cloud sync for the offline-first design.

Every record is saved locally first (synced=0). A background worker (or POST /api/v1/sync/run)
pushes unsynced records through a backend. If the network or cloud is down, the push raises,
the rows stay unsynced, and the next attempt retries them. Nothing is lost while offline.

Backends:
  none      - sync disabled (records just stay local)
  file      - appends JSON lines to instance/sync_out.jsonl (demo / test of the whole flow without credentials)
  sheets    - Google Sheets via gspread + a service account   (pip install gspread)
  firebase  - Firestore via firebase-admin                    (pip install firebase-admin)

Only de-identified metadata is pushed (user_id, not name/email; no images).
"""
import json
import os
import threading
from abc import ABC, abstractmethod

FIELDS = ["uuid", "user_id", "image_name", "predicted_class", "confidence", "probabilities", "per_model",
          "agreement", "n_models", "uncertain", "model_version", "review_status", "reviewed_by",
          "reviewed_at", "review_note", "lime_status", "created_at", "updated_at"]


def to_payload(row):
    d = {k: row[k] for k in FIELDS}
    for k in ("probabilities", "per_model"):
        d[k] = json.loads(d[k])
    d["uncertain"] = bool(d["uncertain"])
    return d


class SyncBackend(ABC):
    name = "base"

    @abstractmethod
    def push(self, records):
        """Upsert records (list of dict, keyed by 'uuid'). Must raise on any failure."""


class NullBackend(SyncBackend):
    name = "none"

    def push(self, records):
        raise RuntimeError("sync is disabled (SYNC_BACKEND=none)")


class JsonlFileBackend(SyncBackend):
    name = "file"

    def __init__(self, path):
        self.path = str(path)

    def push(self, records):
        with open(self.path, "a", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")


class GoogleSheetsBackend(SyncBackend):
    name = "sheets"

    def __init__(self):
        import gspread
        self.ws = gspread.service_account(filename=os.environ["GOOGLE_SERVICE_ACCOUNT_JSON"]) \
            .open_by_key(os.environ["GOOGLE_SHEET_ID"]).sheet1
        if not self.ws.row_values(1):
            self.ws.append_row(FIELDS)

    def push(self, records):
        existing = {u: i + 1 for i, u in enumerate(self.ws.col_values(1))}
        for r in records:
            row = [json.dumps(r[k]) if isinstance(r[k], (dict, list)) else r[k] for k in FIELDS]
            if r["uuid"] in existing:
                self.ws.update(f"A{existing[r['uuid']]}", [row])
            else:
                self.ws.append_row(row)


class FirebaseBackend(SyncBackend):
    name = "firebase"

    def __init__(self):
        import firebase_admin
        from firebase_admin import credentials, firestore
        if not firebase_admin._apps:
            firebase_admin.initialize_app(credentials.Certificate(os.environ["GOOGLE_SERVICE_ACCOUNT_JSON"]))
        self.col = firestore.client().collection(os.environ.get("FIRESTORE_COLLECTION", "predictions"))

    def push(self, records):
        for r in records:
            self.col.document(r["uuid"]).set(r)


def make_backend(name, data_dir):
    if name == "none":
        return NullBackend()
    if name == "file":
        return JsonlFileBackend(data_dir / "sync_out.jsonl")
    if name == "sheets":
        return GoogleSheetsBackend()
    if name == "firebase":
        return FirebaseBackend()
    raise ValueError(f"Unknown SYNC_BACKEND '{name}'")


_sync_lock = threading.Lock()


def sync_pending(db, backend, batch=20):
    """Push up to `batch` unsynced rows. Safe to call repeatedly. Returns a summary dict."""
    with _sync_lock:
        rows = db.unsynced(batch)
        if not rows:
            return {"attempted": 0, "synced": 0, "failed": 0, "error": None}
        uuids = [r["uuid"] for r in rows]
        stamp = {r["uuid"]: r["updated_at"] for r in rows}
        try:
            backend.push([to_payload(r) for r in rows])
        except Exception as exc:                      # offline, bad credentials, quota ...
            db.mark_sync_failed(uuids, exc)
            return {"attempted": len(rows), "synced": 0, "failed": len(rows), "error": str(exc)[:200]}
        n = db.mark_synced(uuids, stamp)
        return {"attempted": len(rows), "synced": n, "failed": 0, "error": None}


class SyncWorker(threading.Thread):
    """Wakes up every `interval` seconds and tries to push whatever is unsynced."""

    def __init__(self, db, backend, interval=60):
        super().__init__(daemon=True)
        self.db, self.backend, self.interval = db, backend, interval
        self._stop_evt = threading.Event()

    def run(self):
        while not self._stop_evt.wait(self.interval):
            sync_pending(self.db, self.backend)

    def stop(self):
        self._stop_evt.set()
