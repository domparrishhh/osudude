"""SQLite catalog: replays, beatmaps metadata, persistent job queue, event log, provider state."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS replays (
    id INTEGER PRIMARY KEY,
    file_md5 TEXT NOT NULL UNIQUE,
    frames_sha1 TEXT,
    replay_hash TEXT,
    dataset TEXT NOT NULL,            -- personal | external | local_other
    split TEXT,                        -- train | val | test
    status TEXT NOT NULL,              -- ok | unpaired | quarantined | rejected | duplicate
    status_reason TEXT,
    source TEXT NOT NULL,
    source_ref TEXT,
    player TEXT,
    player_id INTEGER,
    beatmap_md5 TEXT,
    mode INTEGER,
    mods INTEGER,
    mods_str TEXT,
    game_version INTEGER,
    played_at TEXT,
    score INTEGER, max_combo INTEGER, perfect INTEGER,
    n300 INTEGER, n100 INTEGER, n50 INTEGER, ngeki INTEGER, nkatu INTEGER, nmiss INTEGER,
    accuracy REAL,
    n_frames INTEGER,
    duration_ms INTEGER,
    online_score_id INTEGER,
    path TEXT,
    size_bytes INTEGER,
    imported_at TEXT NOT NULL,
    analyzed_at TEXT,
    completion REAL,                   -- fraction of the map's objects covered by the replay
    stars REAL,                        -- star rating of the map with the replay's mods
    analysis_json TEXT,
    meta_json TEXT
);
CREATE INDEX IF NOT EXISTS ix_replays_status ON replays(status);
CREATE INDEX IF NOT EXISTS ix_replays_bm ON replays(beatmap_md5);
CREATE INDEX IF NOT EXISTS ix_replays_frames ON replays(frames_sha1);
CREATE INDEX IF NOT EXISTS ix_replays_dataset ON replays(dataset, split, status);
CREATE INDEX IF NOT EXISTS ix_replays_online ON replays(online_score_id);

CREATE TABLE IF NOT EXISTS beatmaps (
    md5 TEXT PRIMARY KEY,
    beatmap_id INTEGER,
    beatmapset_id INTEGER,
    artist TEXT, title TEXT, version TEXT, creator TEXT,
    format_version INTEGER,
    hp REAL, cs REAL, od REAL, ar REAL,
    n_circles INTEGER, n_sliders INTEGER, n_spinners INTEGER,
    length_ms REAL, drain_ms REAL,
    bpm REAL, bpm_min REAL, bpm_max REAL,
    stars REAL, aim REAL, speed REAL,
    features_json TEXT,
    split_group TEXT,
    abnormal INTEGER NOT NULL DEFAULT 0,
    source TEXT,
    size_bytes INTEGER,
    added_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_beatmaps_id ON beatmaps(beatmap_id);
CREATE INDEX IF NOT EXISTS ix_beatmaps_stars ON beatmaps(stars);

CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,
    key TEXT NOT NULL UNIQUE,          -- dedupe key, e.g. 'wayback:puu.sh/63uvS'
    provider TEXT NOT NULL,
    payload TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 100,   -- lower runs first
    state TEXT NOT NULL DEFAULT 'pending',   -- pending | running | done | failed | dead | skipped
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at REAL NOT NULL DEFAULT 0,
    last_error TEXT,
    result TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_jobs_ready ON jobs(state, provider, next_attempt_at, priority);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    level TEXT NOT NULL,
    component TEXT NOT NULL,
    kind TEXT NOT NULL,
    message TEXT NOT NULL,
    data TEXT
);
CREATE INDEX IF NOT EXISTS ix_events_ts ON events(ts);

CREATE TABLE IF NOT EXISTS provider_state (
    provider TEXT PRIMARY KEY,
    state TEXT NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS kv (
    k TEXT PRIMARY KEY,
    v TEXT NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS models (
    version TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    parent TEXT,
    arch TEXT NOT NULL,
    hparams TEXT NOT NULL,
    dataset_hash TEXT,
    data_json TEXT,
    status TEXT NOT NULL,            -- training | evaluating | champion | retired | rejected | failed
    steps INTEGER NOT NULL DEFAULT 0,
    target_steps INTEGER,
    train_loss REAL,
    val_json TEXT,
    eval_json TEXT,
    test_json TEXT,
    path TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS training_metrics (
    id INTEGER PRIMARY KEY,
    version TEXT NOT NULL,
    step INTEGER NOT NULL,
    ts REAL NOT NULL,
    train_loss REAL, train_pos REAL, train_keys REAL,
    val_personal REAL, val_external REAL,
    lr REAL, batch INTEGER, mode TEXT, steps_per_s REAL
);
CREATE INDEX IF NOT EXISTS ix_tm_version ON training_metrics(version, step);

CREATE TABLE IF NOT EXISTS generated (
    id INTEGER PRIMARY KEY,
    model_version TEXT NOT NULL,
    beatmap_md5 TEXT NOT NULL,
    mods INTEGER NOT NULL DEFAULT 0,
    split TEXT,
    seed INTEGER,
    path TEXT NOT NULL,
    analysis_json TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_gen_version ON generated(model_version);

CREATE TABLE IF NOT EXISTS dataset_snapshots (
    id INTEGER PRIMARY KEY,
    created_at REAL NOT NULL,
    manifest_hash TEXT NOT NULL,
    counts_json TEXT NOT NULL
);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    """Thread-safe wrapper: one sqlite connection per thread."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        c = self.connect()
        c.executescript(SCHEMA)
        self._migrate(c)

    def _migrate(self, c):
        cols = {r[1] for r in c.execute("PRAGMA table_info(beatmaps)")}
        if "abnormal" not in cols:
            c.execute("ALTER TABLE beatmaps ADD COLUMN abnormal INTEGER NOT NULL DEFAULT 0")
        if "data_json" not in {r[1] for r in c.execute("PRAGMA table_info(training_metrics)")}:
            c.execute("ALTER TABLE training_metrics ADD COLUMN data_json TEXT")

    def connect(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=60, isolation_level=None,
                                   check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=60000")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn = conn
        return conn

    @contextmanager
    def tx(self):
        c = self.connect()
        c.execute("BEGIN IMMEDIATE")
        try:
            yield c
            c.execute("COMMIT")
        except BaseException:
            c.execute("ROLLBACK")
            raise

    def q(self, sql: str, args=()):
        return self.connect().execute(sql, args).fetchall()

    def q1(self, sql: str, args=()):
        return self.connect().execute(sql, args).fetchone()

    def scalar(self, sql: str, args=()):
        r = self.q1(sql, args)
        return r[0] if r else None

    def ex(self, sql: str, args=()):
        return self.connect().execute(sql, args)

    # ---- events ----------------------------------------------------------------------------
    def event(self, component: str, kind: str, message: str, level: str = "info", **data):
        self.ex("INSERT INTO events(ts, level, component, kind, message, data) VALUES (?,?,?,?,?,?)",
                (time.time(), level, component, kind, message, json.dumps(data, default=str) if data else None))

    # ---- provider state / kv ----------------------------------------------------------------
    def get_state(self, provider: str) -> dict:
        r = self.q1("SELECT state FROM provider_state WHERE provider=?", (provider,))
        return json.loads(r[0]) if r else {}

    def set_state(self, provider: str, state: dict):
        self.ex("INSERT INTO provider_state(provider, state, updated_at) VALUES (?,?,?) "
                "ON CONFLICT(provider) DO UPDATE SET state=excluded.state, updated_at=excluded.updated_at",
                (provider, json.dumps(state, default=str), time.time()))

    def kv_get(self, k: str, default=None):
        r = self.q1("SELECT v FROM kv WHERE k=?", (k,))
        return json.loads(r[0]) if r else default

    def kv_set(self, k: str, v):
        self.ex("INSERT INTO kv(k, v, updated_at) VALUES (?,?,?) "
                "ON CONFLICT(k) DO UPDATE SET v=excluded.v, updated_at=excluded.updated_at",
                (k, json.dumps(v, default=str), time.time()))
