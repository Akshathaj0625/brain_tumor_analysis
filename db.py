"""SQLite storage. Offline-first: every prediction is stored locally with synced=0 and pushed later."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'user',          -- 'user' or 'admin' (the reviewer)
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    uuid TEXT UNIQUE NOT NULL,                  -- globally unique id (safe to sync from many devices)
    user_id INTEGER NOT NULL REFERENCES users(id),
    image_name TEXT NOT NULL,
    predicted_class TEXT NOT NULL,
    confidence REAL NOT NULL,
    probabilities TEXT NOT NULL,                -- JSON
    per_model TEXT NOT NULL,                    -- JSON
    agreement INTEGER NOT NULL,
    n_models INTEGER NOT NULL,
    uncertain INTEGER NOT NULL,
    model_version TEXT NOT NULL,
    original_file TEXT NOT NULL,
    gradcam_status TEXT NOT NULL DEFAULT 'pending',   -- pending | ready | failed
    gradcam_files TEXT NOT NULL DEFAULT '{}',          -- JSON {kind: filename}
    lime_status TEXT NOT NULL DEFAULT 'pending',       -- pending | ready | failed | skipped
    lime_file TEXT,
    review_status TEXT NOT NULL DEFAULT 'pending',     -- pending | approved | rejected
    reviewed_by INTEGER REFERENCES users(id),
    reviewed_at TEXT,
    review_note TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    synced INTEGER NOT NULL DEFAULT 0,
    synced_at TEXT,
    sync_attempts INTEGER NOT NULL DEFAULT 0,
    sync_error TEXT
);
CREATE INDEX IF NOT EXISTS idx_pred_user ON predictions(user_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_pred_synced ON predictions(synced, id);
"""

JSON_COLS = ("probabilities", "per_model", "gradcam_files")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class Database:
    def __init__(self, path):
        self.path = str(path)
        self.init()

    @contextmanager
    def conn(self):
        c = sqlite3.connect(self.path, timeout=30)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys = ON")
        c.execute("PRAGMA journal_mode = WAL")
        try:
            yield c
            c.commit()
        finally:
            c.close()

    def init(self):
        with self.conn() as c:
            c.executescript(SCHEMA)

    # ------------------------------------------------------------------ users
    def create_user(self, name, email, password_hash, role="user"):
        with self.conn() as c:
            cur = c.execute(
                "INSERT INTO users (name, email, password_hash, role, created_at) VALUES (?,?,?,?,?)",
                (name, email, password_hash, role, now()))
            return cur.lastrowid

    def user_by_email(self, email):
        with self.conn() as c:
            return c.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()

    def user_by_id(self, uid):
        with self.conn() as c:
            return c.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()

    def set_role(self, email, role):
        with self.conn() as c:
            return c.execute("UPDATE users SET role = ? WHERE email = ?", (role, email)).rowcount

    # ------------------------------------------------------------------ predictions
    def insert_prediction(self, **f):
        t = now()
        row = dict(f, created_at=t, updated_at=t)
        for k in JSON_COLS:
            if k in row and not isinstance(row[k], str):
                row[k] = json.dumps(row[k])
        cols = ", ".join(row)
        qs = ", ".join("?" for _ in row)
        with self.conn() as c:
            c.execute(f"INSERT INTO predictions ({cols}) VALUES ({qs})", list(row.values()))

    def update_prediction(self, uuid, **f):
        """Any change to a record marks it unsynced so the update reaches the cloud."""
        f.setdefault("synced", 0)
        f["updated_at"] = now()
        for k in JSON_COLS:
            if k in f and not isinstance(f[k], str):
                f[k] = json.dumps(f[k])
        sets = ", ".join(f"{k} = ?" for k in f)
        with self.conn() as c:
            c.execute(f"UPDATE predictions SET {sets} WHERE uuid = ?", list(f.values()) + [uuid])

    def get_prediction(self, uuid):
        with self.conn() as c:
            return c.execute("SELECT * FROM predictions WHERE uuid = ?", (uuid,)).fetchone()

    def list_predictions(self, user_id=None, limit=50, offset=0):
        q, args = "SELECT * FROM predictions", []
        if user_id is not None:
            q += " WHERE user_id = ?"
            args.append(user_id)
        q += " ORDER BY id DESC LIMIT ? OFFSET ?"
        args += [limit, offset]
        with self.conn() as c:
            return c.execute(q, args).fetchall()

    def count_predictions(self, user_id=None):
        with self.conn() as c:
            if user_id is None:
                return c.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            return c.execute("SELECT COUNT(*) FROM predictions WHERE user_id = ?", (user_id,)).fetchone()[0]

    # ------------------------------------------------------------------ sync bookkeeping
    def unsynced(self, limit=20):
        with self.conn() as c:
            return c.execute("SELECT * FROM predictions WHERE synced = 0 ORDER BY id LIMIT ?", (limit,)).fetchall()

    def mark_synced(self, uuids, updated_at_by_uuid):
        """Only mark rows that were not changed again while we were pushing them."""
        n = 0
        with self.conn() as c:
            for u in uuids:
                n += c.execute(
                    "UPDATE predictions SET synced = 1, synced_at = ?, sync_error = NULL "
                    "WHERE uuid = ? AND updated_at = ?", (now(), u, updated_at_by_uuid[u])).rowcount
        return n

    def mark_sync_failed(self, uuids, error):
        with self.conn() as c:
            for u in uuids:
                c.execute("UPDATE predictions SET sync_attempts = sync_attempts + 1, sync_error = ? WHERE uuid = ?",
                          (str(error)[:300], u))

    def sync_counts(self):
        with self.conn() as c:
            r = c.execute("SELECT SUM(synced = 1), SUM(synced = 0) FROM predictions").fetchone()
            return {"synced": r[0] or 0, "pending": r[1] or 0}
