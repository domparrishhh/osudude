"""Settings for standalone playback."""
import os
import tomllib
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
GAME_MODE_STD = 0


class Config:
    def __init__(self, paths):
        self.data_dir = PROJECT_ROOT / "data"
        local_app_data = Path(os.environ.get("LOCALAPPDATA", Path.home()))
        self.stable_dir = Path(paths.get("osu_stable_dir", local_app_data / "osu!")).expanduser()
        self.db_path = self.data_dir / "catalog.sqlite"
        self.beatmap_db_path = self.data_dir / "beatmaps.sqlite"
        self.replay_store = self.data_dir / "replays"
        self.quarantine_dir = self.data_dir / "quarantine"
        self.logs_dir = self.data_dir / "logs"

    def ensure_dirs(self):
        for directory in (self.data_dir, self.logs_dir, self.replay_store, self.quarantine_dir):
            directory.mkdir(parents=True, exist_ok=True)


def load_config(config_path=None):
    path = Path(config_path) if config_path else PROJECT_ROOT / "config.toml"
    paths = tomllib.loads(path.read_text(encoding="utf-8")).get("paths", {}) if path.is_file() else {}
    return Config(paths)
