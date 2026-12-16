"""Shared application context."""
from __future__ import annotations

import logging
import logging.handlers
import sys
from dataclasses import dataclass

from .config import Config, load_config
from .db import Database
from .store import BeatmapStore, ReplayStore

log = logging.getLogger("osudude")


def setup_logging(cfg: Config, verbose: bool = False) -> None:
    root = logging.getLogger("osudude")
    if root.handlers:
        return
    root.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    # one file per kind of process: Windows cannot rotate a log another process has open, and from the
    # first 20 MB on messages would have been lost
    kind = next((a for a in sys.argv[1:] if a in ("train", "dashboard", "live")), "tools")
    fh = logging.handlers.RotatingFileHandler(cfg.logs_dir / f"osudude-{kind}.log", maxBytes=20_000_000,
                                              backupCount=3, encoding="utf-8", delay=True)
    fh.setFormatter(fmt)
    fh.setLevel(logging.DEBUG)
    root.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    sh.setLevel(logging.DEBUG if verbose else logging.INFO)
    root.addHandler(sh)


@dataclass
class Ctx:
    cfg: Config
    db: Database
    beatmaps: BeatmapStore
    replays: ReplayStore


def make_ctx(config_path=None, verbose: bool = False) -> Ctx:
    cfg = load_config(config_path)
    cfg.ensure_dirs()
    setup_logging(cfg, verbose)
    return Ctx(cfg=cfg, db=Database(cfg.db_path), beatmaps=BeatmapStore(cfg.beatmap_db_path),
               replays=ReplayStore(cfg.replay_store, cfg.quarantine_dir))
