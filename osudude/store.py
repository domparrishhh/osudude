"""Content-addressed storage.

* Beatmaps: one SQLite file, key = MD5 of the exact .osu bytes, value = zlib-compressed bytes.
  Keying on the MD5 the replay header carries is what guarantees a replay is never paired with a
  different version of its beatmap.
* Replays: plain .osr files at replays/<md5[:2]>/<md5>.osr (kept byte-identical for export).
"""
from __future__ import annotations

import hashlib
import shutil
import sqlite3
import threading
import zlib
from pathlib import Path


class BeatmapStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._local = threading.local()
        c = self._conn()
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("CREATE TABLE IF NOT EXISTS blobs (md5 TEXT PRIMARY KEY, data BLOB NOT NULL, raw_size INTEGER NOT NULL)")

    def _conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "c", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=60, isolation_level=None, check_same_thread=False)
            c.execute("PRAGMA busy_timeout=60000")
            c.execute("PRAGMA synchronous=NORMAL")
            self._local.c = c
        return c

    def has(self, md5: str) -> bool:
        return self._conn().execute("SELECT 1 FROM blobs WHERE md5=?", (md5,)).fetchone() is not None

    def get(self, md5: str) -> bytes | None:
        r = self._conn().execute("SELECT data FROM blobs WHERE md5=?", (md5,)).fetchone()
        if not r:
            return None
        data = zlib.decompress(r[0])
        if hashlib.md5(data).hexdigest() != md5:  # integrity check on every read
            raise IOError(f"beatmap blob {md5} failed MD5 verification")
        return data

    def put(self, data: bytes) -> tuple[str, bool]:
        """Store bytes; returns (md5, newly_added)."""
        md5 = hashlib.md5(data).hexdigest()
        cur = self._conn().execute("INSERT OR IGNORE INTO blobs(md5, data, raw_size) VALUES (?,?,?)",
                                   (md5, zlib.compress(data, 6), len(data)))
        return md5, cur.rowcount == 1

    def put_many(self, items: list[bytes]) -> int:
        c = self._conn()
        rows = [(hashlib.md5(d).hexdigest(), zlib.compress(d, 6), len(d)) for d in items]
        c.execute("BEGIN")
        n = 0
        for r in rows:
            n += c.execute("INSERT OR IGNORE INTO blobs(md5, data, raw_size) VALUES (?,?,?)", r).rowcount
        c.execute("COMMIT")
        return n

    def count(self) -> int:
        return self._conn().execute("SELECT COUNT(*) FROM blobs").fetchone()[0]

    def md5s(self) -> set[str]:
        return {r[0] for r in self._conn().execute("SELECT md5 FROM blobs")}


class ReplayStore:
    def __init__(self, root: Path, quarantine: Path):
        self.root = Path(root)
        self.quarantine = Path(quarantine)

    def path_for(self, md5: str) -> Path:
        return self.root / md5[:2] / f"{md5}.osr"

    def put(self, data: bytes, md5: str | None = None) -> Path:
        md5 = md5 or hashlib.md5(data).hexdigest()
        p = self.path_for(md5)
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(p)
        return p

    def quarantine_bytes(self, data: bytes, md5: str, reason: str) -> Path:
        d = self.quarantine / reason
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{md5}.osr"
        if not p.exists():
            tmp = p.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(p)
        return p

    def move_to_quarantine(self, src: Path, reason: str) -> Path:
        d = self.quarantine / reason
        d.mkdir(parents=True, exist_ok=True)
        dst = d / src.name
        if src.exists():
            shutil.move(str(src), dst)
        return dst


def dir_size(p: Path) -> int:
    total = 0
    if not p.exists():
        return 0
    for f in p.rglob("*"):
        try:
            if f.is_file():
                total += f.stat().st_size
        except OSError:
            pass
    return total
