"""Generated plays as plain data (no torch), so judging workers can unpickle them without loading
CUDA libraries (each torch import in a worker process commits hundreds of MB; with many workers
that exhausted the Windows paging file)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..formats.osr import Replay
from ..formats.osu import Beatmap
from .features import STEP_MS


def quarter_toward(cursor, neighbor):
    """Position at the half-step centre, a quarter of the way to the next sample."""
    return cursor + np.float32(.25) * (neighbor - cursor)


@dataclass
class Generated:
    """Step-level output (one row per 16 ms step) with keys at 8 ms resolution."""
    t: np.ndarray        # step times (map ms)
    x: np.ndarray        # cursor at each step, osu!px in recorded-replay space (also for HR)
    y: np.ndarray
    keys_a: np.ndarray   # bitfield (K1=5, K2=10) for the first half-step (t-8, t]
    keys_b: np.ndarray   # bitfield for the second half-step (t, t+8]
    mods: int
    t_end: float | None = None   # a failed run ends here: no frame after it (see truncated)
    # how it was generated: per-play seed and the batch it shared the GPU with (GPU arithmetic
    # differs in the last bits with batch shape, which sampling amplifies, so an exact replay needs
    # the same batch: generate.regenerate)
    batch: dict | None = None
    # final replay frames (t, x, y, keys) when a timing layer moved them (ml/timing.py); None: built from the steps
    fr: tuple | None = None

    def truncated(self, t_end: float) -> "Generated":
        """The play cut at t_end (e.g. where the health bar emptied). Frames sit up to 4 ms after
        their step, so the cut is applied to the frames too (frames() drops anything after t_end):
        cutting steps alone left e.g. a frame at 1012 ms in a run that failed at 1009 ms."""
        n = max(int((self.t <= t_end).sum()), 2)
        return Generated(t=self.t[:n], x=self.x[:n], y=self.y[:n], keys_a=self.keys_a[:n],
                         keys_b=self.keys_b[:n], mods=self.mods, t_end=float(t_end), batch=self.batch, fr=self.fr)

    def frames(self):
        """Replay frames at the half-step centres t-4 and t+4 (press error in [-4, 4) ms), thinned to
        one frame per step except where a key changes. Cursor positions are interpolated between
        neighbouring steps. With timing (fr set) the moved frames, cut at t_end the same way."""
        if self.fr is not None:
            t, x, y, k = self.fr
            if self.t_end is not None:
                keep = t <= self.t_end
                keep[0] = True
                t, x, y, k = t[keep], x[keep], y[keep], k[keep]
            return t, x, y, k
        return self.step_frames()

    def step_frames(self):
        """Frames from the steps alone (before any timing layer)."""
        n = len(self.t)
        xp = np.concatenate([self.x[:1], self.x[:-1]])
        yp = np.concatenate([self.y[:1], self.y[:-1]])
        xn = np.concatenate([self.x[1:], self.x[-1:]])
        yn = np.concatenate([self.y[1:], self.y[-1:]])
        t = np.empty(2 * n)
        x = np.empty(2 * n, dtype=np.float32)
        y = np.empty(2 * n, dtype=np.float32)
        k = np.empty(2 * n, dtype=np.int32)
        q = STEP_MS / 4
        t[0::2], t[1::2] = self.t - q, self.t + q
        x[0::2], y[0::2] = quarter_toward(self.x, xp), quarter_toward(self.y, yp)
        x[1::2], y[1::2] = quarter_toward(self.x, xn), quarter_toward(self.y, yn)
        k[0::2], k[1::2] = self.keys_a, self.keys_b
        # Real osu! stable replays carry one frame per ~16.7 ms plus frames where input changes. Our
        # files used to carry a frame every 8 ms, and osu! counted only about half the rotation of the
        # AI's spinners (the user saw 130-160 RPM where the frames say 260-340, and 50s). Keep one
        # frame per 16 ms step (the t+4 one) and the t-4 frame only where a key changes there, so
        # every press/release keeps its 8 ms timing and steady stretches look like a real replay.
        keep = np.ones(2 * n, bool)
        keep[0::2] = False
        keep[0] = True
        if n > 1:
            keep[2::2] = self.keys_a[1:] != self.keys_b[:-1]
        if self.t_end is not None:
            # a step whose t+4 frame falls after the end keeps its t-4 frame instead (the file runs
            # up to the fail, never past it)
            keep[0::2] |= (t[1::2] > self.t_end) & (t[0::2] <= self.t_end)
            keep &= t <= self.t_end
            keep[0] = True
        return t[keep], x[keep], y[keep], k[keep]

    @property
    def keys(self):  # step-level view (either half held)
        return self.keys_a | self.keys_b


def to_replay(gen: Generated, bm: Beatmap, player: str = "osudude") -> Replay:
    """Wrap generated frames as a Replay (model space == recorded-replay space)."""
    t, x, y, k = gen.frames()
    return Replay(mode=0, game_version=20261118, beatmap_md5=bm.md5, player=player, replay_hash="",
                  n300=0, n100=0, n50=0, ngeki=0, nkatu=0, nmiss=0, score=0, max_combo=0, perfect=False,
                  mods=gen.mods, life_bar="", timestamp=None, online_score_id=0, rng_seed=None,
                  t=t.astype(np.float64), x=x, y=y, keys=k)
